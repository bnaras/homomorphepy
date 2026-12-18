"""coxdev against glmnet -- the Cox examples' foundation.

The federated fits aggregate each site's Cox deviance and its gradient
at the current coefficients. In R that is ``glmnet::coxnet.deviance``
and ``glmnet::coxgrad``; in Python it is ``coxdev.CoxDeviance``. The
Cox examples agree across languages only if these two compute the same
numbers, site by site, so that is tested here before anything is
layered on top.

Needs no crypto backend: this is the statistical layer, checked
independently of the encryption.
"""

from __future__ import annotations

import numpy as np
import pytest

from homomorphepy import load_json, load_otta, site_order

pytest.importorskip("coxdev", reason="install the 'stats' extra for the Cox examples")

from homomorphepy.examples import cox  # noqa: E402


@pytest.fixture(scope="module")
def reference():
    return load_json("cox_deviance")


@pytest.fixture(scope="module")
def sites():
    return cox.site_data()


def reply(data, beta):
    """A site's deviance reply: the deviance, then its gradient."""
    return cox.local_summary(data, {"kind": "deviance", "beta": beta})


class TestSites:
    def test_site_order_is_the_protocol_order(self, reference, sites):
        assert reference["site_order"] == site_order()
        assert list(sites) == site_order()

    def test_site_sizes_and_deaths_match_R(self, reference, sites):
        df = load_otta()
        deaths = df.groupby("site", observed=True)["status"].sum()
        for s in reference["cases"][0]["by_site"]:
            assert sites[s["site"]]["x"].shape[0] == s["n"]
            assert int(deaths[s["site"]]) == s["events"]

    def test_ties_are_breslow(self, reference):
        # coxdev's default is Efron; glmnet has Breslow only. Leaving
        # the argument out returns a number, just the wrong one.
        assert reference["ties"] == "breslow"


class TestDevianceAndGradientReproduceGlmnet:
    def test_per_site_deviance_matches_R(self, reference, sites):
        tol = reference["tolerance"]["deviance"]["value"]
        worst = 0.0
        for case in reference["cases"]:
            for s in case["by_site"]:
                ours = reply(sites[s["site"]], case["beta"])[0]
                worst = max(worst, abs(ours - s["deviance"]) / abs(s["deviance"]))
        assert worst < tol, f"max relative deviation {worst:.3e} exceeds {tol:.0e}"

    def test_per_site_gradient_norm_matches_R(self, reference, sites):
        tol = reference["tolerance"]["gradient"]["value"]
        worst = 0.0
        for case in reference["cases"]:
            for s in case["by_site"]:
                ours = float(np.linalg.norm(reply(sites[s["site"]], case["beta"])[1:]))
                worst = max(worst, abs(ours - s["gradient_norm"]) / s["gradient_norm"])
        assert worst < tol, f"max relative deviation {worst:.3e} exceeds {tol:.0e}"

    def test_summed_reply_matches_R(self, reference, sites):
        # The quantity the protocol actually aggregates, so the one
        # that has to agree end to end -- not merely the pieces.
        tol_d = reference["tolerance"]["deviance"]["value"]
        tol_g = reference["tolerance"]["gradient"]["value"]
        for case in reference["cases"]:
            total = sum(reply(d, case["beta"]) for d in sites.values())
            assert total[0] == pytest.approx(case["total_deviance"], rel=tol_d)
            r_grad = np.asarray(case["total_gradient"], dtype=float)
            gap = np.max(np.abs(total[1:] - r_grad)) / np.max(np.abs(r_grad))
            assert gap < tol_g, f"{case['name']}: {gap:.3e}"

    def test_all_records_with_strata_is_the_sum_over_sites(self, reference, sites):
        # One CoxDeviance on all records with the site as stratum is
        # the same function as the sum of the per-site ones.
        pooled = cox.all_records()
        for case in reference["cases"]:
            total = sum(reply(d, case["beta"]) for d in sites.values())
            one = reply(pooled, case["beta"])
            assert one[0] == pytest.approx(total[0], rel=1e-12)
            assert np.max(np.abs(one[1:] - total[1:])) < 1e-9 * np.max(
                np.abs(total[1:])
            )


class TestPooledMoments:
    def test_pooled_standard_deviations_match_R(self, reference, sites):
        m = sum(cox.local_summary(d, {"kind": "moments"}) for d in sites.values())
        n, p = m[0], (len(m) - 1) // 2
        assert n == reference["n"]
        mu = m[1 : p + 1] / n
        sigma = np.sqrt(m[p + 1 :] / n - mu**2)
        r_sigma = np.asarray(reference["sigma"], dtype=float)
        assert np.max(np.abs(sigma / r_sigma - 1)) < 1e-10
