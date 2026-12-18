"""Differential privacy layered on the encrypted protocols.

Three kinds of test here, deliberately separated.

The **accounting** is pure arithmetic -- zCDP composition and the
epsilon conversion -- and runs in milliseconds with no crypto at all.

The **fixed-step loop** is checked in the clear: with the step size
and the number of rounds of the fit without noise, and no noise, it
has to land on that fit; with noise added to the totals, its error has
to grow with the noise.

The **encrypted** fits go through threshold keys for over a thousand
rounds each, so they are marked slow. They assert an *ordering*, not
values: the noise is drawn afresh every query, so a value-level
comparison against anything would be meaningless.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from homomorphepy import have_backend, set_thread_env

set_thread_env(2)

pytest.importorskip("coxdev", reason="install the 'stats' extra")
pytest.importorskip("cvxpy", reason="install the 'stats' extra")

from homomorphepy.examples import cox, dp  # noqa: E402


class TestAccounting:
    """zCDP composition. No crypto, no fitting."""

    def test_zcdp_conversion_matches_the_formula(self):
        rho, delta = 0.5, 1e-5
        expected = rho + 2 * math.sqrt(rho * math.log(1 / delta))
        assert dp.zcdp_to_epsilon(rho, delta) == pytest.approx(expected)

    def test_budget_composes_linearly_in_rho(self):
        one = dp.budget(1, sigma=1.0)
        ten = dp.budget(10, sigma=1.0)
        assert ten["rho_total"] == pytest.approx(10 * one["rho_total"])

    def test_smaller_sigma_costs_more_privacy(self):
        # rho = (Delta/sigma)^2 / 2: less noise, weaker guarantee.
        loud = dp.budget(100, sigma=1.0)["epsilon"]
        quiet = dp.budget(100, sigma=0.1)["epsilon"]
        assert quiet > loud

    def test_more_queries_cost_more_privacy(self):
        few = dp.budget(10, sigma=1.0)["epsilon"]
        many = dp.budget(1000, sigma=1.0)["epsilon"]
        assert many > few

    def test_zero_sigma_is_no_privacy(self):
        # sigma = 0 is the protocol without noise: exact release,
        # infinite epsilon. Reported rather than silently dividing by
        # zero.
        assert dp.budget(10, sigma=0.0)["epsilon"] == math.inf

    def test_the_sweep_starts_without_noise(self):
        assert dp.SIGMAS[0] == 0.0
        assert list(dp.SIGMAS) == sorted(dp.SIGMAS)


@pytest.fixture(scope="module")
def plain_total():
    sites = cox.site_data()

    def total(query):
        return sum(cox.local_summary(d, query) for d in sites.values())

    return total


@pytest.fixture(scope="module")
def without_noise():
    return dp.fit_without_noise()


def fixed_fit(total, reference):
    return dp.enet_fit_fixed(
        total, cox.penalty_weight(), cox.ALPHA, reference.step, reference.rounds
    )


def noisy(total, sigma, seed=1):
    """``total`` with N(0, sigma^2) added to each number of a deviance total."""
    rng = np.random.default_rng(seed)

    def noisy_total(query):
        value = total(query)
        if query["kind"] == "deviance":
            value = value + rng.normal(0.0, sigma, size=len(value))
        return value

    return noisy_total


class TestFixedStepLoopInTheClear:
    """The loop the noisy fits use, on totals formed without encryption."""

    def test_without_noise_it_lands_on_the_fit(self, plain_total, without_noise):
        # No backtracking and no stopping rule, so not the same
        # iterates; the same point to the accuracy the rounds allow.
        # Measured 9.2e-9.
        beta = fixed_fit(plain_total, without_noise)
        assert float(np.max(np.abs(beta - without_noise.beta))) < 1e-7
        assert np.array_equal(beta != 0, without_noise.beta != 0)

    def test_error_grows_with_the_noise(self, plain_total, without_noise):
        # Measured 1.2e-7, 1.2e-5 and 1.1e-3 at sigma = 1e-4, 1e-2, 1.
        gaps = [
            float(
                np.max(
                    np.abs(
                        fixed_fit(noisy(plain_total, sigma), without_noise)
                        - without_noise.beta
                    )
                )
            )
            for sigma in (1e-4, 1e-2, 1.0)
        ]
        assert gaps[0] < gaps[1] < gaps[2]
        assert gaps[0] < 1e-5
        assert gaps[2] > 1e-4


@pytest.mark.slow
@pytest.mark.openfhe
@pytest.mark.skipif(not have_backend(), reason="openfhe not installed")
class TestEncryptedFits:
    """Real fits under threshold keys. Minutes each."""

    def test_zero_sigma_reproduces_the_fit_without_noise(self, without_noise):
        f = dp.fit_at_sigma(0.0, reference=without_noise)
        assert f.max_abs_diff < 1e-7
        assert f.genes_differ == 0
        assert f.rounds == without_noise.rounds
        assert f.epsilon == math.inf

    def test_accuracy_degrades_as_noise_grows(self, without_noise):
        quiet = dp.fit_at_sigma(1e-4, reference=without_noise)
        loud = dp.fit_at_sigma(1.0, reference=without_noise)
        assert quiet.max_abs_diff < loud.max_abs_diff
        assert quiet.genes_differ <= loud.genes_differ
        # ... and more noise is a stronger guarantee.
        assert quiet.epsilon > loud.epsilon
