"""Differential privacy layered on the encrypted protocols.

**This is a demonstration of what happens if you add DP, not a
recommendation.** The threshold-FHE protocols without noise are the
main path; what they reveal is the exact aggregate at each query. DP
releases a *deliberately perturbed* aggregate to bound what repeated
queries reveal, and the cost of that is the subject here.

The mechanism
-------------

Gaussian: release ``f(D) + N(0, sigma^2)``. Each of the N sites adds
``N(0, sigma^2/N)`` to its own contribution, so the sum carries
``N(0, sigma^2)`` exactly. Nobody holds the noiseless value at any
point -- an aggregator that is compromised sees encrypted
*already noised* contributions.

Accounting is zCDP (Bun & Steinke 2016): a Gaussian release is
``rho = (Delta/sigma)^2 / 2``-zCDP, T queries compose to ``T*rho``,
and ``epsilon = rho + 2*sqrt(rho*log(1/delta))``. Sensitivity
``Delta = 1`` is a placeholder throughout: deriving a defensible
sensitivity bound for a Cox deviance and its gradient is a separate
problem and is not attempted here.

The sweep
---------

The Cox elastic net of :mod:`~homomorphepy.examples.cox` is fitted
under threshold keys at each sigma, with the noise added to every
number of a site's deviance reply. The loop of that module uses the
deviance to choose its step size and to decide when to stop, and a
noisy deviance can decide neither, so :func:`enet_fit_fixed` takes the
step size and the number of rounds from the fit without noise and uses
the gradient only. The fits are recorded by
``docs/_recorded/record_dp_sweep.py`` and tabulated in ``docs/dp.qmd``.

On randomness
-------------

Two DP runs never agree on values, by construction -- the mechanism is
randomized, so a specific coefficient is not a reproducible quantity
and nothing here should be compared value-for-value against anything.
What is stable, and what the tests assert, is the behavior: sigma = 0
reproduces the fit without noise, and the error grows with sigma.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from homomorphepy.actors import make_threshold_master, make_worker
from homomorphepy.context import Context, fhe_context
from homomorphepy.examples import _consensus
from homomorphepy.examples._consensus import (
    ConsensusSite,
    admm_loop,
    centralized,
    plain_consensus,
)
from homomorphepy.examples.cox import (
    ALPHA,
    CKKS_PARAMS,
    EnetFit,
    enet_fit,
    local_summary,
    penalty_weight,
    soft,
)
from homomorphepy.examples.cox import site_data as _cox_sites

__all__ = [
    "CONSENSUS_DGP",
    "DEFAULT_DELTA",
    "SENSITIVITY",
    "SIGMAS",
    "ConsensusSite",
    "DPFit",
    "DPConsensusFit",
    "DPConsensusResult",
    "RhoChoice",
    "admm_loop",
    "budget",
    "centralized",
    "choose_rho_and_T",
    "consensus_at_sigma",
    "consensus_sweep",
    "enet_fit_fixed",
    "fit_at_sigma",
    "fit_without_noise",
    "plain_consensus",
    "simulate_cohort",
    "sweep",
    "zcdp_to_epsilon",
]

DEFAULT_DELTA = 1e-5
SENSITIVITY = 1.0  # placeholder; see the module docstring

# Zero noise, then five orders of magnitude of it.
SIGMAS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def zcdp_to_epsilon(rho: float, delta: float = DEFAULT_DELTA) -> float:
    """Convert accumulated zCDP ``rho`` to an ``(epsilon, delta)`` pair."""
    return float(rho + 2 * math.sqrt(rho * math.log(1 / delta)))


def budget(
    n_queries: int,
    sigma: float,
    delta: float = DEFAULT_DELTA,
    sensitivity: float = SENSITIVITY,
) -> dict[str, float]:
    """zCDP composition for ``n_queries`` Gaussian releases."""
    if sigma <= 0:
        return {
            "n_queries": n_queries,
            "sigma": sigma,
            "rho_per_query": math.inf,
            "rho_total": math.inf,
            "epsilon": math.inf,
        }
    rho_q = (sensitivity / sigma) ** 2 / 2
    rho_total = n_queries * rho_q
    return {
        "n_queries": n_queries,
        "sigma": sigma,
        "rho_per_query": rho_q,
        "rho_total": rho_total,
        "epsilon": zcdp_to_epsilon(rho_total, delta),
    }


def enet_fit_fixed(total, lam: float, alpha: float, step: float, rounds: int):
    """The loop of :func:`~homomorphepy.examples.cox.enet_fit` at a fixed step.

    ``rounds`` gradient steps of size ``step``, with the same
    acceleration and restart, and no use of the deviance. Returns the
    coefficients on the scale of the data.
    """
    m = np.asarray(total({"kind": "moments"}), dtype=float)
    p = (len(m) - 1) // 2
    n = m[0]
    sigma = np.sqrt(m[p + 1 :] / n - (m[1 : p + 1] / n) ** 2)

    def gradient(gamma):
        tot = np.asarray(
            total({"kind": "deviance", "beta": gamma / sigma}), dtype=float
        )
        return tot[1:] / (2 * n * sigma)

    x = np.zeros(p)
    v = x
    theta = 1.0
    for _ in range(rounds):
        x_new = soft(v - step * gradient(v), step, lam, alpha)
        if (v - x_new) @ (x_new - x) > 0:  # restart
            theta = 1.0
            v = x_new
        else:  # accelerate
            theta_new = (1 + math.sqrt(1 + 4 * theta**2)) / 2
            v = x_new + ((theta - 1) / theta_new) * (x_new - x)
            theta = theta_new
        x = x_new
    return x / sigma


def fit_without_noise() -> EnetFit:
    """The fit the noisy fits are compared with.

    :func:`~homomorphepy.examples.cox.enet_fit` on the sums of the
    sites' replies in the clear. Its step size and its number of rounds
    are the ones the fixed-step loop is given.
    """
    sites = _cox_sites()

    def plain_total(query):
        return sum(local_summary(d, query) for d in sites.values())

    return enet_fit(plain_total, penalty_weight(), ALPHA)


@dataclass
class DPFit:
    """One fixed-step fit under threshold keys at noise scale ``sigma``.

    ``genes_differ`` counts the genes selected by this fit or by the
    fit without noise but not by both.
    """

    sigma: float
    beta: np.ndarray = field(repr=False)
    rounds: int
    n_selected: int
    genes_differ: int
    max_abs_diff: float
    epsilon: float
    context: Context = field(repr=False)


def fit_at_sigma(
    sigma: float,
    reference: EnetFit | None = None,
    seed: int = 1,
    delta: float = DEFAULT_DELTA,
) -> DPFit:
    """Fit the Cox elastic net under threshold keys with per-site noise.

    Each site adds an independent ``N(0, sigma^2/N)`` draw to each
    number of its deviance reply before encryption, so each number of
    the decrypted sum carries ``N(0, sigma^2)``. ``reference`` is the
    fit without noise; it is computed if not given.
    """
    if reference is None:
        reference = fit_without_noise()
    sites = _cox_sites()
    names = list(sites)
    n_sites = len(names)
    p = next(iter(sites.values()))["x"].shape[1]
    rng = np.random.default_rng(seed)
    scale = sigma / math.sqrt(n_sites)

    def noisy_summary(data, query):
        value = local_summary(data, query)
        if query["kind"] == "deviance" and sigma > 0:
            value = value + rng.normal(0.0, scale, size=len(value))
        return value

    ctx = fhe_context("CKKS", **CKKS_PARAMS)
    workers = [make_worker(n, sites[n], noisy_summary) for n in names]
    master = make_threshold_master("Aggregator", ctx, workers)

    # Every round is one decrypted release of p + 1 numbers.
    def total(query):
        return master.aggregate(
            query, length=2 * p + 1 if query["kind"] == "moments" else p + 1
        )

    beta = enet_fit_fixed(
        total, penalty_weight(), ALPHA, step=reference.step, rounds=reference.rounds
    )
    return DPFit(
        sigma=sigma,
        beta=beta,
        rounds=reference.rounds,
        n_selected=int(np.count_nonzero(beta)),
        genes_differ=int(np.sum((beta != 0) != (reference.beta != 0))),
        max_abs_diff=float(np.max(np.abs(beta - reference.beta))),
        epsilon=budget(reference.rounds, sigma, delta)["epsilon"],
        context=ctx,
    )


def sweep(sigmas=SIGMAS, seed: int = 1) -> list[DPFit]:
    """Fit at zero noise and across five orders of magnitude of noise."""
    reference = fit_without_noise()
    return [fit_at_sigma(s, reference=reference, seed=seed) for s in sigmas]


# ---------------------------------------------------------------------
# The same mechanism on consensus ADMM
# ---------------------------------------------------------------------


# L2-regularized logistic regression across three sites. The cohort
# and the surrogate share the design -- site sizes and covariate
# schema -- and differ in the effect sizes: the cohort's are the truth,
# the surrogate's are nominal values fixed in advance.
CONSENSUS_DGP = dict(
    covariates=("intercept", "age", "bmi", "sex"),
    beta_true=(-0.5, 0.4, -0.3, 0.6),
    beta_nominal=(0.0, 0.5, 0.5, 0.5),
    n_per=(500, 1000, 1500),
    lam=1.0,
    tol=1e-3,
    max_iter=60,
    rho_grid=(10.0, 20.0, 50.0, 100.0, 500.0),
    sigmas=(0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    seed=20260412,
    surrogate_seed=20260413,
)


def simulate_cohort(beta: Sequence[float], seed: int):
    """Three sites of ``(X, y)``: an intercept, two normal covariates, a
    Bernoulli(0.5) covariate, and a logistic outcome."""
    rng = np.random.default_rng(seed)
    beta = np.asarray(beta, dtype=float)
    cohort = []
    for n in CONSENSUS_DGP["n_per"]:
        X = np.column_stack(
            [
                np.ones(n),
                rng.normal(size=n),
                rng.normal(size=n),
                rng.binomial(1, 0.5, size=n),
            ]
        ).astype(float)
        prob = 1.0 / (1.0 + np.exp(-(X @ beta)))
        cohort.append((X, (rng.uniform(size=n) < prob).astype(float)))
    return cohort


def _build(cohort, rho: float) -> list[ConsensusSite]:
    lam, N = CONSENSUS_DGP["lam"], len(cohort)
    return [
        ConsensusSite(f"Site {i + 1}", X, y, rho, lam, N)
        for i, (X, y) in enumerate(cohort)
    ]


@dataclass
class RhoChoice:
    rho: float
    T: int
    sweep: list[dict]


def choose_rho_and_T(surrogate) -> RhoChoice:
    """Pick ``rho`` and the iteration count ``T`` on the surrogate.

    Runs noiseless ADMM in the clear at each ``rho`` in the grid and
    keeps the one that converges in the fewest iterations; ``T`` is that
    count. The surrogate carries no record from any site, so the choice
    is not a release, and it needs no encryption.
    """
    p = surrogate[0][0].shape[1]
    tol, max_iter = CONSENSUS_DGP["tol"], CONSENSUS_DGP["max_iter"]
    rows = []
    for rho in CONSENSUS_DGP["rho_grid"]:
        _, k, _, ok = admm_loop(
            _build(surrogate, rho), p, rho, max_iter, tol, plain_consensus
        )
        rows.append({"rho": float(rho), "iters": k, "converged": ok})
    converged = [r for r in rows if r["converged"]]
    if not converged:
        raise RuntimeError("no rho in the grid converged within max_iter")
    # First minimum in grid order, as a tie would be broken by hand.
    best = min(converged, key=lambda r: r["iters"])
    return RhoChoice(rho=best["rho"], T=best["iters"], sweep=rows)


@dataclass
class DPConsensusFit:
    sigma: float
    beta: np.ndarray
    max_dev: float
    trajectory: list[np.ndarray] = field(repr=False)


def consensus_at_sigma(
    sigma: float,
    cohort,
    rho: float,
    T: int,
    beta_centralized: np.ndarray,
    seed: int | None = None,
) -> DPConsensusFit:
    """Run ``T`` iterations of consensus ADMM with output-DP noise.

    Each site adds ``N(0, sigma^2 * N)`` to its ``x + u`` vector and
    encrypts the result, all before anything leaves the site. The
    encrypted draws sum under the joint key and the ``1/N`` scaling
    contracts the variance back to ``sigma^2`` per coordinate, so the
    released consensus carries ``N(0, sigma^2)`` and no party other than
    the site ever holds its noiseless vector.

    The loop runs exactly ``T`` iterations (``tol = 0``): residuals
    cannot shrink below the noise floor, and a data-dependent stopping
    time would be a release the budget does not count.
    """
    sites = _build(cohort, rho)
    N, p = len(sites), cohort[0][0].shape[1]
    ctx = fhe_context("CKKS", **_consensus.CKKS_PARAMS)
    master = make_threshold_master("Aggregator", ctx, sites)
    # One generator per site: each site draws its own noise.
    rngs = [np.random.default_rng([seed or 0, i]) for i in range(N)]

    def site_contribution_dp(site, rng):
        noise = rng.normal(0.0, sigma * math.sqrt(N), size=p) if sigma > 0 else 0.0
        return site.encrypt(site.x_curr + site.u_curr + noise)

    def encrypted_consensus_dp(sites):
        cts = [site_contribution_dp(s, r) for s, r in zip(sites, rngs, strict=True)]
        ct_avg = sum(cts) * (1.0 / N)
        return np.asarray(master.decrypt(ct_avg, length=p), dtype=float)

    z, _, trajectory, _ = admm_loop(sites, p, rho, T, 0.0, encrypted_consensus_dp)
    return DPConsensusFit(
        sigma=float(sigma),
        beta=z,
        max_dev=float(np.max(np.abs(z - beta_centralized))),
        trajectory=trajectory,
    )


@dataclass
class DPConsensusResult:
    choice: RhoChoice
    beta_centralized: np.ndarray
    fits: list[DPConsensusFit]
    clean_dev: float
    tol: float


def consensus_sweep(
    sigmas: Sequence[float] | None = None,
    cohort=None,
    surrogate=None,
) -> DPConsensusResult:
    """The whole example: choose ``rho`` and ``T``, then sweep ``sigma``.

    Simulates the cohort and the surrogate unless they are passed in as
    sequences of ``(X, y)`` pairs, one per site. Raises if the
    ``sigma = 0`` run is not within ``10 * tol`` of the centralized
    fit: with the noise off, the fixed-``T`` protocol must reach it, or
    the other rows say nothing about privacy.
    """
    d = CONSENSUS_DGP
    sigmas = tuple(d["sigmas"] if sigmas is None else sigmas)
    if cohort is None:
        cohort = simulate_cohort(d["beta_true"], d["seed"])
    if surrogate is None:
        surrogate = simulate_cohort(d["beta_nominal"], d["surrogate_seed"])

    choice = choose_rho_and_T(surrogate)
    beta_central = centralized(cohort, d["lam"])
    fits = [
        consensus_at_sigma(s, cohort, choice.rho, choice.T, beta_central, seed=100 + j)
        for j, s in enumerate(sigmas, start=1)
    ]
    clean = [f for f in fits if f.sigma == 0.0]
    clean_dev = clean[0].max_dev if clean else math.nan
    if clean and clean_dev > 10 * d["tol"]:
        raise RuntimeError(
            f"at sigma = 0 the protocol is {clean_dev:.2e} from the "
            f"centralized fit, more than 10 * tol = {10 * d['tol']:g}"
        )
    return DPConsensusResult(
        choice=choice,
        beta_centralized=beta_central,
        fits=fits,
        clean_dev=clean_dev,
        tol=d["tol"],
    )


if __name__ == "__main__":  # pragma: no cover
    print("sigma sweep under threshold keys, against the fit without noise")
    print(
        f"{'sigma':>8}{'rounds':>8}{'genes':>7}{'differ':>8}"
        f"{'max|diff|':>12}{'epsilon':>14}"
    )
    for f in sweep():
        print(
            f"{f.sigma:>8g}{f.rounds:>8}{f.n_selected:>7}{f.genes_differ:>8}"
            f"{f.max_abs_diff:>12.2e}{f.epsilon:>14.3g}"
        )
