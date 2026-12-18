"""The Cox elastic net by consensus ADMM, against R's results.

Three layers, cheapest first.

The **local problem** needs no crypto backend. It is written with one
extra variable per death time rather than as the partial likelihood
itself, so it is checked against an independent computation: at its
solution the gradient of the objective, from ``coxdev``, has to vanish.

A **short run** of two ADMM iterations exercises both encrypted
rounds -- the pooled standardization and the consensus average -- in
seconds.

The **full run** is several hundred iterations of twenty conic solves,
twice, so it is marked slow.
"""

from __future__ import annotations

import numpy as np
import pytest

from homomorphepy import have_backend, load_golden, load_json, set_thread_env

set_thread_env(2)

pytest.importorskip("cvxpy", reason="install the 'stats' extra")
pytest.importorskip("coxdev", reason="install the 'stats' extra")

from homomorphepy.examples import cox, cox_enet  # noqa: E402

needs_openfhe = [
    pytest.mark.openfhe,
    pytest.mark.skipif(not have_backend(), reason="openfhe not installed"),
]


@pytest.fixture(scope="module")
def golden():
    return load_golden("cvxr_consensus_golden")


@pytest.fixture(scope="module")
def standardized():
    sites = cox_enet.sites_raw()
    n_total = sum(len(s["time"]) for s in sites)
    pool = cox_enet.pool_plain(sites, n_total)
    return cox_enet.standardize(sites, pool), pool, n_total


class TestStandardization:
    def test_pooled_standard_deviations_match_R(self, standardized):
        _, pool, n_total = standardized
        r = load_json("cox_deviance")
        assert n_total == r["n"]
        assert np.max(np.abs(pool["sigma"] / np.asarray(r["sigma"]) - 1)) < 1e-10

    def test_standardized_columns_have_mean_zero_and_variance_one(self, standardized):
        std, _, n_total = standardized
        x = np.vstack([s["X"] for s in std])
        assert x.shape[0] == n_total
        assert np.max(np.abs(x.mean(axis=0))) < 1e-10
        assert np.max(np.abs(x.std(axis=0) - 1)) < 1e-10


class TestLocalProblem:
    """One site's x-update against the gradient from coxdev."""

    @pytest.mark.parametrize("name", ["GER", "LAX", "USC"])
    def test_gradient_vanishes_at_the_solution(self, standardized, name):
        from coxdev import CoxDeviance

        std, _, n_total = standardized
        s = next(s for s in std if s["name"] == name)
        rng = np.random.default_rng(0)
        p = s["X"].shape[1]
        z = 0.01 * rng.standard_normal(p)
        u = 0.01 * rng.standard_normal(p)
        local = cox_enet.build_local(
            s["X"], s["time"], s["status"], cox_enet.RHO, n_total
        )
        x = cox_enet.solve_local(local, z, u)
        dev = CoxDeviance(event=s["time"], status=s["status"], tie_breaking="breslow")
        # The deviance is minus twice the partial log-likelihood, up to
        # a constant.
        grad = s["X"].T @ dev(s["X"] @ x).gradient / (2 * n_total) + cox_enet.RHO * (
            x - z + u
        )
        # Solver accuracy. Measured 3e-7 to 5e-7.
        assert float(np.max(np.abs(grad))) < 1e-5

    def test_values_change_but_the_problem_is_built_once(self, standardized):
        # z and u are Parameters, so a second solve reuses the
        # canonicalized problem.
        std, _, n_total = standardized
        s = next(s for s in std if s["name"] == "GER")
        p = s["X"].shape[1]
        local = cox_enet.build_local(
            s["X"], s["time"], s["status"], cox_enet.RHO, n_total
        )
        assert local["prob"].is_dcp(dpp=True)
        first = cox_enet.solve_local(local, np.zeros(p), np.zeros(p))
        second = cox_enet.solve_local(local, np.full(p, 0.01), np.zeros(p))
        assert not np.allclose(first, second)


class TestConsensusInTheClear:
    def test_plain_consensus_is_the_average(self):
        xs = [np.array([1.0, 2.0]), np.array([3.0, 6.0])]
        us = [np.array([0.0, 1.0]), np.array([0.0, -1.0])]
        assert np.array_equal(cox_enet.plain_consensus(xs, us), np.array([2.0, 4.0]))


@pytest.fixture(scope="module")
def short():
    """Two ADMM iterations of each run. Seconds."""
    return cox_enet.run(max_iter=2)


class TestShortRun:
    pytestmark = needs_openfhe

    def test_pooled_moments_match_cleartext(self, short):
        # Patient count, column means and SDs pooled across the twenty
        # sites under encryption. Measured 2e-13 and 7e-13.
        assert short.pool_agree_n < 1e-6
        assert short.pool_agree_mu < 1e-10
        assert short.pool_agree_sigma < 1e-10

    def test_both_runs_took_the_iterations_asked_for(self, short):
        assert short.n_iter_ref == short.n_iter_enc == 2
        assert len(short.trajectory) == 2

    def test_encrypted_iterate_matches_the_unencrypted_one(self, short):
        # Same loop, same data; only the average is encrypted. The
        # difference is what the site solver makes of inputs that
        # differ at the CKKS noise level. Measured 7e-7 at three
        # iterations.
        assert short.enc_vs_ref < 1e-5

    def test_reference_is_the_reference_fit_standardized(self, short):
        beta = np.asarray(cox.reference()["beta_reference"], dtype=float)
        assert np.allclose(short.gamma_reference, beta * short.sigma, rtol=1e-12)

    def test_no_party_holds_the_key(self, short):
        assert len(short.master.sites) == 20
        assert not hasattr(short.master, "_share")
        assert all(s.has_share for s in short.master.sites)


class TestGolden:
    """The shipped R results are consistent with the constants here."""

    def test_constants_are_the_ones_R_used(self, golden):
        params = golden["params"]
        assert params["RHO"] == cox_enet.RHO
        assert params["TOL"] == cox_enet.TOL
        assert params["MAX_ITER"] == cox_enet.MAX_ITER
        assert params["ALPHA"] == cox.ALPHA
        assert params["LAMBDA"] == cox.penalty_weight()

    def test_shipped_encrypted_fit_is_within_its_tolerance(self, golden):
        d = float(np.max(np.abs(np.array(golden["z_enc"]) - np.array(golden["z_ref"]))))
        assert golden["tolerances"]["z_enc_vs_z_ref"].holds(d)

    def test_shipped_fit_is_within_its_tolerance_of_the_reference(self, golden):
        d = float(
            np.max(
                np.abs(np.array(golden["z_enc"]) - np.array(golden["gamma_reference"]))
            )
        )
        assert golden["tolerances"]["z_vs_reference"].holds(d)


@pytest.mark.slow
class TestFullRun:
    """Both ADMM runs to convergence. Tens of minutes: `pytest -m slow`."""

    pytestmark = needs_openfhe

    @pytest.fixture(scope="class")
    @staticmethod
    def full():
        return cox_enet.run()

    def test_admm_converges(self, full):
        assert full.n_iter_ref < cox_enet.MAX_ITER
        assert full.n_iter_enc < cox_enet.MAX_ITER

    def test_iteration_count_is_comparable_to_R(self, full, golden):
        # Deliberately NOT an equality. The stopping rule is an
        # absolute residual threshold, so the count is where a
        # continuous quantity first crosses it, and two solver builds
        # do not cross it at the same iteration.
        assert golden["tolerances"]["n_iter"].holds(
            abs(full.n_iter_enc - int(golden["n_iter_enc"]))
        )

    def test_encrypted_matches_unencrypted_admm(self, full, golden):
        assert golden["tolerances"]["z_enc_vs_z_ref"].holds(full.enc_vs_ref)

    def test_unencrypted_admm_matches_Rs(self, full, golden):
        r_z_ref = np.asarray(golden["z_ref"], dtype=float)
        gap = float(np.max(np.abs(full.z_ref - r_z_ref)))
        assert golden["tolerances"]["z_ref_vs_python"].holds(gap)

    def test_matches_the_reference_fit(self, full, golden):
        assert golden["tolerances"]["z_vs_reference"].holds(full.enc_vs_reference)

    def test_selects_a_sparse_model(self, full):
        assert 0 < full.n_selected < len(full.z_enc)
