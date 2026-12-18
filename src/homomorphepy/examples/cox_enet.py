"""The Cox elastic net by consensus ADMM, federated under threshold FHE.

:mod:`~homomorphepy.examples.cox` gives the aggregator an optimizer
that asks the sites for sums. That does not work for cvxpy, which does
not call a function we supply: it converts a symbolic problem once to
a standard form and passes that to a solver. Here the global problem
is instead split into per-site subproblems, each solved by cvxpy in
the clear at its site, and only the cross-site consensus average is
encrypted.

The data are the ovarian cancer cohort of
:mod:`~homomorphepy.examples.cox`, each contributing study a site, and
the model, the mixing weight and the penalty weight are the ones of
that module. Two things cross a site boundary:

1. **Standardization.** Each site's number of patients and its
   per-gene sums and sums of squares are pooled under encryption.
2. **Consensus.** At every ADMM iteration the average of the sites'
   ``x_k + u_k`` is formed under encryption.

The same loop, :func:`run_admm`, runs twice: with an unencrypted
average and with the encrypted one.

**The local problem.** With one ``log_sum_exp`` per death time, a
patient enters as many exponentials as there are risk sets that
contain her. :func:`build_local` instead gives each death time one
more variable, standing for the log of the sum over its risk set, and
each patient then enters one exponential.

Expensive: each ADMM iteration is one conic solve per site, and a run
takes several hundred iterations. The sites' solves within an
iteration do not depend on one another, and :func:`run_admm` runs them
on several threads.
"""

from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from homomorphepy.actors import ThresholdMaster, make_threshold_master, make_worker
from homomorphepy.context import Context, fhe_context
from homomorphepy.examples._consensus import SOLVER
from homomorphepy.examples.cox import (
    ALPHA,
    CKKS_PARAMS,
    penalty_weight,
    reference,
    soft,
)
from homomorphepy.fixtures import load_otta, load_otta_gex, site_order

__all__ = [
    "CORES",
    "MAX_ITER",
    "RHO",
    "TOL",
    "CoxEnetResult",
    "build_local",
    "plain_consensus",
    "pool_plain",
    "run",
    "run_admm",
    "sites_raw",
    "solve_local",
    "standardize",
]

RHO = 0.1
MAX_ITER = 1000
TOL = 1e-4

# How many of the sites' solves run at a time.
CORES = os.cpu_count() or 1


@dataclass
class CoxEnetResult:
    """Both ADMM runs of :func:`run`, on the standardized scale."""

    sigma: np.ndarray
    # Encrypted pooled moments against the same moments in the clear.
    pool_agree_n: float
    pool_agree_mu: float
    pool_agree_sigma: float
    # The reference fit shipped with the package, on the standardized scale.
    gamma_reference: np.ndarray
    # The ADMM run with an ordinary unencrypted average, and the same
    # run with the encrypted one.
    z_ref: np.ndarray
    n_iter_ref: int
    seconds_ref: float
    z_enc: np.ndarray
    n_iter_enc: int
    seconds_enc: float
    # The encrypted consensus iterate after every ADMM iteration.
    trajectory: list[np.ndarray] = field(repr=False)
    context: Context = field(repr=False)
    master: ThresholdMaster = field(repr=False)

    @property
    def n_selected(self) -> int:
        return int(np.count_nonzero(self.z_enc))

    @property
    def n_selected_reference(self) -> int:
        return int(np.count_nonzero(self.gamma_reference))

    @property
    def n_selected_by_both(self) -> int:
        return int(np.sum((self.z_enc != 0) & (self.gamma_reference != 0)))

    @property
    def enc_vs_ref(self) -> float:
        """Max abs difference: encrypted ADMM against unencrypted ADMM."""
        return float(np.max(np.abs(self.z_enc - self.z_ref)))

    @property
    def ref_vs_reference(self) -> float:
        """Max abs difference: unencrypted ADMM against the reference fit."""
        return float(np.max(np.abs(self.z_ref - self.gamma_reference)))

    @property
    def enc_vs_reference(self) -> float:
        """Max abs difference: encrypted ADMM against the reference fit."""
        return float(np.max(np.abs(self.z_enc - self.gamma_reference)))


def sites_raw() -> list[dict]:
    """Per-site (X, time, status) on the raw expression scale."""
    df = load_otta()
    gex, _, _ = load_otta_gex()
    out = []
    for name in site_order():
        m = (df["site"] == name).to_numpy()
        out.append(
            {
                "name": name,
                "X": gex[m],
                "time": df["time"].to_numpy(dtype=float)[m],
                "status": df["status"].to_numpy(dtype=int)[m],
            }
        )
    return out


def pool_plain(sites: list[dict], n_total: int) -> dict:
    """Pooled means and standard deviations, from sums formed in the clear."""
    s = sum(site["X"].sum(axis=0) for site in sites)
    q = sum((site["X"] ** 2).sum(axis=0) for site in sites)
    mu = s / n_total
    sigma2 = np.maximum(q / n_total - mu**2, np.finfo(float).eps)
    return {"n_total": n_total, "mu": mu, "sigma": np.sqrt(sigma2)}


def standardize(sites: list[dict], pool: dict) -> list[dict]:
    """Each site standardizes its own rows with the pooled moments."""
    return [{**s, "X": (s["X"] - pool["mu"]) / pool["sigma"]} for s in sites]


def build_local(X, time, status, rho: float, n_total: int) -> dict:
    """One site's ADMM subproblem, built once.

    ``z`` and ``u`` are cvxpy Parameters, so the problem canonicalizes
    once and every iteration only changes their values.

    With ``tau_1 < ... < tau_G`` the site's distinct death times, the
    variable ``s[b]`` stands for the log of the sum of ``exp(eta)``
    over the risk set at ``tau_b``. That risk set is the block of
    patients with time in ``[tau_b, tau_{b+1})`` together with the next
    risk set, which the constraints express.
    """
    order = np.argsort(time, kind="stable")
    t_o, stat_o = time[order], status[order]
    tau = np.unique(t_o[stat_o == 1])  # the distinct death times
    block = np.searchsorted(tau, t_o, side="right")  # 0: before the first death
    keep = block > 0  # the rows in some risk set
    X_o = X[order][keep]
    block = block[keep] - 1
    dead = stat_o[keep] == 1
    G = len(tau)
    nr, p = X_o.shape
    d = np.bincount(block[dead], minlength=G)  # deaths at each death time

    x = cp.Variable(p)
    s = cp.Variable(G)
    zp = cp.Parameter(p, value=np.zeros(p))
    up = cp.Parameter(p, value=np.zeros(p))
    B = sp.csr_matrix((np.ones(nr), (np.arange(nr), block)), shape=(nr, G))
    in_block = B.T @ cp.exp(X_o @ x - B @ s)
    if G > 1:
        rows = np.arange(G - 1)
        D = sp.csr_matrix(  # s[b + 1] - s[b]
            (
                np.concatenate([np.ones(G - 1), -np.ones(G - 1)]),
                (np.concatenate([rows, rows]), np.concatenate([rows + 1, rows])),
            ),
            shape=(G - 1, G),
        )
        cons = [in_block[: G - 1] + cp.exp(D @ s) <= 1, in_block[G - 1] <= 1]
    else:
        cons = [in_block <= 1]
    nll = d @ s - X_o[dead].sum(axis=0) @ x
    aug = (rho / 2) * cp.sum_squares(x - zp + up)
    return {
        "prob": cp.Problem(cp.Minimize(nll / n_total + aug), cons),
        "x": x,
        "zp": zp,
        "up": up,
    }


def solve_local(local: dict, z: np.ndarray, u: np.ndarray) -> np.ndarray:
    """One site's x-update at the current ``z`` and its own ``u``."""
    local["zp"].value = z
    local["up"].value = u
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        local["prob"].solve(solver=SOLVER, verbose=False)
    return np.asarray(local["x"].value, dtype=float).ravel()


def run_admm(
    locals_: list[dict],
    consensus,
    lam: float,
    alpha: float = ALPHA,
    rho: float = RHO,
    max_iter: int = MAX_ITER,
    tol: float = TOL,
    cores: int = CORES,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The consensus-ADMM driver.

    ``consensus(site_x, site_u)`` returns the average of the per-site
    ``x_k + u_k`` vectors. Called once with an unencrypted average and
    once, unchanged, with an encrypted one. Returns ``(z, trajectory)``.

    The sites' solves within an iteration run on ``cores`` threads; the
    solver releases the interpreter lock while it works.
    """
    n_sites = len(locals_)
    p = locals_[0]["x"].shape[0]
    site_u = [np.zeros(p) for _ in locals_]
    z_curr = np.zeros(p)
    trajectory: list[np.ndarray] = []
    with ThreadPoolExecutor(cores) as threads:
        for _ in range(max_iter):
            site_x = list(
                threads.map(
                    lambda lp, u, z=z_curr: solve_local(lp, z, u), locals_, site_u
                )
            )
            w_avg = consensus(site_x, site_u)
            z_new = soft(w_avg, 1 / (n_sites * rho), lam, alpha)
            site_u = [u + (x - z_new) for u, x in zip(site_u, site_x, strict=True)]
            primal = float(np.sqrt(sum(np.sum((x - z_new) ** 2) for x in site_x)))
            dual = float(rho * np.sqrt(n_sites) * np.linalg.norm(z_new - z_curr))
            z_curr = z_new
            trajectory.append(z_curr.copy())
            if primal < tol and dual < tol:
                break
    return z_curr, trajectory


def plain_consensus(site_x, site_u) -> np.ndarray:
    """The consensus average, computed in the clear."""
    total = np.asarray(sum(x + u for x, u in zip(site_x, site_u, strict=True)))
    return total / len(site_x)


def run(max_iter: int = MAX_ITER, cores: int = CORES) -> CoxEnetResult:
    """Run both ADMM fits: with a plain average, then an encrypted one.

    The two runs take several hundred iterations each. ``max_iter``
    caps them, for a short run.
    """
    sites = sites_raw()
    n_total = sum(len(s["time"]) for s in sites)
    p = sites[0]["X"].shape[1]
    lam = penalty_weight()

    # -- the fit in the clear ---------------------------------------
    pool = pool_plain(sites, n_total)
    sites_std = standardize(sites, pool)
    gamma_reference = (
        np.asarray(reference()["beta_reference"], dtype=float) * pool["sigma"]
    )
    locals_ = [
        build_local(s["X"], s["time"], s["status"], RHO, n_total) for s in sites_std
    ]
    started = time.perf_counter()
    z_ref, traj_ref = run_admm(
        locals_, plain_consensus, lam, max_iter=max_iter, cores=cores
    )
    seconds_ref = time.perf_counter() - started

    # -- the same fit under threshold keys --------------------------
    ctx = fhe_context("CKKS", **CKKS_PARAMS)
    key_sites = [make_worker(s["name"], None, lambda d, t: None) for s in sites]
    master = make_threshold_master("Aggregator", ctx, key_sites)

    # Each site forms its own moments and encrypts them where they were
    # computed; the aggregator adds the encrypted values and only the
    # pooled moments are decrypted.
    parts = [
        h.encrypt(
            np.concatenate(
                ([s["X"].shape[0]], s["X"].sum(axis=0), (s["X"] ** 2).sum(axis=0))
            )
        )
        for h, s in zip(key_sites, sites, strict=True)
    ]
    m = np.asarray(master.decrypt(sum(parts[1:], parts[0]), length=2 * p + 1))
    mu = m[1 : p + 1] / m[0]
    sigma2 = np.maximum(m[p + 1 :] / m[0] - mu**2, np.finfo(float).eps)
    fhe_pool = {"n_total": m[0], "mu": mu, "sigma": np.sqrt(sigma2)}

    # The decrypted moments go back to the sites, which standardize
    # their own rows with them.
    sites_std_fhe = standardize(sites, fhe_pool)
    locals_fhe = [
        build_local(s["X"], s["time"], s["status"], RHO, round(fhe_pool["n_total"]))
        for s in sites_std_fhe
    ]

    def encrypted_consensus(site_x, site_u):
        # Each site encrypts its own x_k + u_k; the aggregator receives
        # only the encrypted terms, adds them, scales by 1/N, and
        # decrypts the average.
        cts = [
            h.encrypt(x + u) for h, x, u in zip(key_sites, site_x, site_u, strict=True)
        ]
        total = sum(cts[1:], cts[0])
        return np.asarray(
            master.decrypt(total * (1.0 / len(cts)), length=p), dtype=float
        )

    started = time.perf_counter()
    z_enc, trajectory = run_admm(
        locals_fhe, encrypted_consensus, lam, max_iter=max_iter, cores=cores
    )
    seconds_enc = time.perf_counter() - started

    return CoxEnetResult(
        sigma=pool["sigma"],
        pool_agree_n=float(abs(fhe_pool["n_total"] - n_total)),
        pool_agree_mu=float(np.max(np.abs(fhe_pool["mu"] - pool["mu"]))),
        pool_agree_sigma=float(np.max(np.abs(fhe_pool["sigma"] - pool["sigma"]))),
        gamma_reference=gamma_reference,
        z_ref=z_ref,
        n_iter_ref=len(traj_ref),
        seconds_ref=seconds_ref,
        z_enc=z_enc,
        n_iter_enc=len(trajectory),
        seconds_enc=seconds_enc,
        trajectory=trajectory,
        context=ctx,
        master=master,
    )


if __name__ == "__main__":  # pragma: no cover
    import sys

    r = run(max_iter=3 if "--short" in sys.argv else MAX_ITER)
    print(f"encrypted pooling error  mu  : {r.pool_agree_mu:.2e}")
    print(f"                        sigma: {r.pool_agree_sigma:.2e}")
    print(f"ADMM iterations (plain, enc) : {r.n_iter_ref}, {r.n_iter_enc}")
    print(f"seconds          (plain, enc): {r.seconds_ref:.0f}, {r.seconds_enc:.0f}")
    print(f"genes selected               : {r.n_selected}")
    print(f"encrypted vs plain ADMM      : {r.enc_vs_ref:.3e}")
    print(f"plain ADMM vs reference      : {r.ref_vs_reference:.3e}")
