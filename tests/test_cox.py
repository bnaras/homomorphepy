"""The Cox elastic net across twenty sites, both backends.

Three layers, cheapest first.

The fit **in the clear** needs no crypto backend: the loop sees only
totals of the sites' replies, so adding them without encryption
exercises all of it. It is compared with the reference fit that ships
with the package, and with R's run of the same loop.

**One encrypted round** per backend checks the channel: the decrypted
total of the sites' replies against the same total formed in the clear.

The **full encrypted fits** take over a thousand rounds across twenty
sites, minutes each, so they are marked slow.
"""

from __future__ import annotations

import numpy as np
import pytest

from homomorphepy import have_backend, set_thread_env

set_thread_env(2)

pytest.importorskip("coxdev", reason="install the 'stats' extra")

from homomorphepy.examples import cox  # noqa: E402

needs_openfhe = [
    pytest.mark.openfhe,
    pytest.mark.skipif(not have_backend(), reason="openfhe not installed"),
]


@pytest.fixture(scope="module")
def reference():
    return cox.reference()


@pytest.fixture(scope="module")
def sites():
    return cox.site_data()


@pytest.fixture(scope="module")
def plain_total(sites):
    def total(query):
        return sum(cox.local_summary(d, query) for d in sites.values())

    return total


@pytest.fixture(scope="module")
def plain_fit(plain_total):
    return cox.enet_fit(plain_total, cox.penalty_weight(), cox.ALPHA)


class TestFitInTheClear:
    def test_stops_at_the_tolerance(self, plain_fit):
        assert plain_fit.residual < cox.TOL
        assert plain_fit.rounds < cox.MAX_ROUNDS

    def test_matches_the_reference_fit(self, plain_fit, reference):
        # Two algorithms and two stopping rules, so a statistical
        # tolerance. Measured 1.9e-5.
        beta_reference = np.asarray(reference["beta_reference"], dtype=float)
        gap = float(np.max(np.abs(plain_fit.beta - beta_reference)))
        assert reference["tolerances"]["beta_vs_reference"].holds(gap)

    def test_selects_the_genes_the_reference_fit_selects(self, plain_fit, reference):
        beta_reference = np.asarray(reference["beta_reference"], dtype=float)
        assert np.array_equal(plain_fit.beta != 0, beta_reference != 0)
        assert plain_fit.n_selected == reference["n_selected"]

    def test_all_records_in_one_place_give_the_same_fit(self, plain_fit):
        pooled = cox.all_records()
        fit = cox.enet_fit(
            lambda query: cox.local_summary(pooled, query),
            cox.penalty_weight(),
            cox.ALPHA,
        )
        assert float(np.max(np.abs(fit.beta - plain_fit.beta))) < 1e-9


class TestAgreesWithR:
    """Cross-language, against R's run of the same loop."""

    def test_coefficients_match_R(self, plain_fit, reference):
        # The same loop in both languages, on the same replies to
        # floating-point accuracy. Measured 9e-14.
        r_beta = np.asarray(reference["fit"]["beta"], dtype=float)
        gap = float(np.max(np.abs(plain_fit.beta - r_beta)))
        assert reference["tolerances"]["beta_vs_python"].holds(gap)

    def test_rounds_and_step_match_R(self, plain_fit, reference):
        assert reference["tolerances"]["rounds"].holds(
            abs(plain_fit.rounds - reference["fit"]["rounds"])
        )
        assert plain_fit.step == reference["fit"]["step"]

    def test_penalty_weights_are_the_reference_ones(self, reference):
        assert reference["alpha"] == cox.ALPHA
        assert reference["tol"] == cox.TOL
        assert cox.penalty_weight() == reference["lambda"]


def make_master(backend, sites):
    from homomorphepy import (
        fhe_context,
        make_ckks_master,
        make_threshold_master,
        make_worker,
    )

    ctx = fhe_context("CKKS", **cox.CKKS_PARAMS)
    workers = [make_worker(n, d, cox.local_summary) for n, d in sites.items()]
    if backend == "ckks":
        master = make_ckks_master("Master", ctx, ctx.KeyGen())
        master.set_workers(workers)
        return master
    return make_threshold_master("Aggregator", ctx, workers)


@pytest.mark.parametrize("backend", ["ckks", "threshold"])
class TestOneEncryptedRound:
    pytestmark = needs_openfhe

    def test_moments_total_matches_the_clear(self, backend, sites, plain_total):
        p = next(iter(sites.values()))["x"].shape[1]
        master = make_master(backend, sites)
        enc = np.asarray(master.aggregate({"kind": "moments"}, length=2 * p + 1))
        clear = plain_total({"kind": "moments"})
        assert np.max(np.abs(enc - clear)) < 1e-9 * np.max(np.abs(clear))

    def test_deviance_total_matches_the_clear(
        self, backend, sites, plain_total, reference
    ):
        p = next(iter(sites.values()))["x"].shape[1]
        query = {"kind": "deviance", "beta": reference["beta_reference"]}
        master = make_master(backend, sites)
        enc = np.asarray(master.aggregate(query, length=p + 1))
        clear = plain_total(query)
        assert np.max(np.abs(enc - clear)) < 1e-9 * np.max(np.abs(clear))


class TestThresholdKeys:
    pytestmark = needs_openfhe

    def test_no_party_holds_the_key(self, sites):
        master = make_master("threshold", sites)
        assert len(master.sites) == 20
        assert not hasattr(master, "_share")
        assert all(s.has_share for s in master.sites)


@pytest.mark.slow
class TestEncryptedFit:
    """The full fit through the encrypted channel. Minutes per backend.

    Measured 2026-12-16 (recorded run): 1,178 rounds on both backends,
    83 s with one key and 178 s with threshold keys.
    """

    pytestmark = needs_openfhe

    # One fit per backend, shared by the tests of the class.
    @pytest.fixture(scope="class", params=["ckks", "threshold"])
    @staticmethod
    def result(request):
        return cox.run(request.param)

    def test_matches_the_fit_in_the_clear(self, result, reference):
        # Same loop, same replies; only the addition is encrypted.
        assert reference["tolerances"]["beta_enc_vs_clear"].holds(
            result.max_abs_vs_plain
        )

    def test_takes_the_same_rounds_as_the_fit_in_the_clear(self, result):
        assert result.fit.rounds == result.fit_plain.rounds
        assert result.fit.step == result.fit_plain.step

    def test_selects_the_genes_the_reference_fit_selects(self, result):
        assert result.same_genes_as_reference

    def test_matches_Rs_encrypted_fit(self, result, reference):
        key = "fit" if result.backend == "ckks" else "fit_threshold"
        r_beta = np.asarray(reference[key]["beta"], dtype=float)
        gap = float(np.max(np.abs(result.fit.beta - r_beta)))
        assert reference["tolerances"]["beta_vs_python"].holds(gap)
