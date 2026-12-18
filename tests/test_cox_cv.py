"""Cross-validation of the Cox elastic net across the sites.

The cross-validation **in the clear** needs no crypto backend: the
procedure sees only totals of the sites' replies. It is compared with
R's run of the same procedure on the same folds, and with the
reference curve that ships with the package.

**One encrypted round** per backend checks the channel on the query
that is new here, the held-out deviance.

The **full encrypted cross-validation** is tens of thousands of rounds
across twenty sites, the better part of an hour, so it is marked slow.
"""

from __future__ import annotations

import numpy as np
import pytest

from homomorphepy import have_backend, load_golden, load_json, set_thread_env

set_thread_env(2)

pytest.importorskip("coxdev", reason="install the 'stats' extra")

from homomorphepy.examples import cox, cox_cv  # noqa: E402

needs_openfhe = [
    pytest.mark.openfhe,
    pytest.mark.skipif(not have_backend(), reason="openfhe not installed"),
]


@pytest.fixture(scope="module")
def golden():
    return load_golden("cox_cv_reference")


@pytest.fixture(scope="module")
def sites():
    return cox_cv.site_data()


@pytest.fixture(scope="module")
def plain_total(sites):
    def total(query):
        return sum(cox_cv.local_summary_cv(d, query) for d in sites.values())

    return total


@pytest.fixture(scope="module")
def lambda_all(plain_total):
    return cox_cv.lambda_sequence(plain_total, cox.ALPHA)


@pytest.fixture(scope="module")
def cv_plain(plain_total, lambda_all):
    return cox_cv.cv_path(plain_total, lambda_all, cox.ALPHA)


class TestFolds:
    def test_one_label_per_patient(self, sites):
        folds = cox_cv.fold_labels()
        assert len(folds) == sum(d["x"].shape[0] for d in sites.values())
        assert set(folds.tolist()) == set(range(1, cox_cv.NFOLDS + 1))

    def test_folds_are_the_ones_R_drew(self, golden):
        f = load_json("otta_folds")
        assert f["nfolds"] == cox_cv.NFOLDS == golden["nfolds"]
        assert golden["folds"] == "otta_folds.json"

    def test_fold_zero_is_all_rows(self, sites, plain_total):
        # Fold labels start at one, so a query for fold 0 leaves no
        # row out and is the query of the fit on all records.
        m = plain_total({"kind": "moments", "fold": 0})
        assert m[0] == sum(d["x"].shape[0] for d in sites.values())

    def test_held_out_counts_add_up_to_everyone(self, sites, plain_total):
        p = next(iter(sites.values()))["x"].shape[1]
        held = [
            plain_total({"kind": "heldout", "beta": np.zeros(p), "fold": k})[2]
            for k in range(1, cox_cv.NFOLDS + 1)
        ]
        assert sum(held) == sum(d["x"].shape[0] for d in sites.values())


class TestCrossValidationInTheClear:
    def test_constants_are_the_ones_R_used(self, golden):
        assert golden["alpha"] == cox.ALPHA
        assert golden["tol"] == cox_cv.CV_TOL
        assert golden["patience"] == cox_cv.PATIENCE

    def test_penalty_weights_match_R(self, lambda_all, golden):
        r_lambda = np.asarray(golden["lambda_all"], dtype=float)
        assert len(lambda_all) == cox_cv.NLAMBDA == len(r_lambda)
        assert np.max(np.abs(lambda_all / r_lambda - 1)) < 1e-10

    def test_visits_the_weights_R_visited(self, cv_plain, golden):
        assert len(cv_plain.lam) == len(golden["federated"]["lambda"])

    def test_curve_matches_Rs(self, cv_plain, golden):
        r_cvm = np.asarray(golden["federated"]["cvm"], dtype=float)
        gap = float(np.max(np.abs(cv_plain.cvm - r_cvm)))
        assert golden["tolerances"]["cvm_vs_python"].holds(gap)

    def test_chooses_the_weight_R_chose(self, cv_plain, golden):
        # R counts from one.
        assert cv_plain.index_min == golden["federated"]["index_min"] - 1
        assert cv_plain.lambda_min == pytest.approx(cox.penalty_weight(), rel=1e-10)

    def test_curve_matches_the_reference_curve(self, cv_plain, golden):
        # The reference is cross-validation on all records by another
        # algorithm at a tight tolerance, on the weights visited.
        ref = golden["reference"]
        gap = float(np.max(np.abs(cv_plain.cvm - np.asarray(ref["cvm"]))))
        assert golden["tolerances"]["cvm_vs_python"].holds(gap)
        assert cv_plain.index_min == ref["index_min"] - 1

    def test_stops_once_the_curve_has_turned(self, cv_plain):
        assert len(cv_plain.lam) - 1 - cv_plain.index_min == cox_cv.PATIENCE
        assert len(cv_plain.lam) < cox_cv.NLAMBDA


def make_master(backend, sites):
    from homomorphepy import (
        fhe_context,
        make_ckks_master,
        make_threshold_master,
        make_worker,
    )

    ctx = fhe_context("CKKS", **cox.CKKS_PARAMS)
    workers = [make_worker(n, d, cox_cv.local_summary_cv) for n, d in sites.items()]
    if backend == "ckks":
        master = make_ckks_master("Master", ctx, ctx.KeyGen())
        master.set_workers(workers)
        return master
    return make_threshold_master("Aggregator", ctx, workers)


@pytest.mark.parametrize("backend", ["ckks", "threshold"])
class TestOneEncryptedRound:
    pytestmark = needs_openfhe

    def test_held_out_total_matches_the_clear(self, backend, sites, plain_total):
        query = {
            "kind": "heldout",
            "beta": cox.reference()["beta_reference"],
            "fold": 1,
        }
        master = make_master(backend, sites)
        enc = np.asarray(master.aggregate(query, length=3))
        clear = plain_total(query)
        assert np.max(np.abs(enc - clear)) < 1e-9 * np.max(np.abs(clear))


@pytest.mark.slow
class TestEncryptedCrossValidation:
    """The whole procedure under threshold keys. About 50 minutes."""

    pytestmark = needs_openfhe

    @pytest.fixture(scope="class")
    @staticmethod
    def result():
        return cox_cv.run("threshold")

    def test_curve_matches_the_clear(self, result, golden):
        assert golden["tolerances"]["cvm_enc_vs_clear"].holds(result.max_abs_vs_plain)

    def test_chooses_the_same_weight(self, result):
        assert result.cv.index_min == result.cv_plain.index_min
        assert len(result.cv.lam) == len(result.cv_plain.lam)

    def test_every_round_went_through_the_channel(self, result):
        # The fits and held-out evaluations, the moments query of the
        # first fit of each fold, and the two rounds of the sequence of
        # weights.
        nfolds = result.cv.rounds.shape[0]
        assert result.rounds == int(result.cv.rounds.sum()) + nfolds + 2
