"""A stratified Cox elastic net across sites, through an encrypted channel.

The setting is the ovarian cancer cohort of Millstein et al. (2020):
women with high-grade serous ovarian cancer from the contributing
studies of a consortium, with overall survival and the expression of
513 genes. Each contributing study is a site. The model is a Cox model
with one baseline hazard per site and the elastic net penalty on the
genes.

The partial likelihood deviance of that model is a sum over the sites,
and so is its gradient. A site answers two kinds of query on its own
rows and never shares them:

``moments``
    its number of patients and, per gene, the sum and the sum of
    squares. The totals give the pooled standard deviations, on which
    the penalty is defined.
``deviance``
    its deviance at a coefficient vector, followed by the gradient.
    Both come from :class:`coxdev.CoxDeviance`, with Breslow's treatment
    of ties.

The aggregator runs an accelerated proximal gradient loop,
:func:`enet_fit`, on the totals. The loop takes the function that forms
a total as its argument, so the same loop runs on all records in one
place, on the sites' replies added in the clear, and on the sites'
replies added under encryption.

Both trust models live here because the loop and the site function are
identical between them: only the master changes, from a single key
holder to n-of-n threshold keys. :func:`run` takes ``backend``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from coxdev import CoxDeviance

from homomorphepy.actors import (
    Master,
    make_ckks_master,
    make_threshold_master,
    make_worker,
)
from homomorphepy.context import Context, fhe_context
from homomorphepy.fixtures import load_golden, load_otta, load_otta_gex, site_order

__all__ = [
    "ALPHA",
    "CKKS_PARAMS",
    "MAX_ROUNDS",
    "TOL",
    "CoxResult",
    "EnetFit",
    "all_records",
    "enet_fit",
    "local_summary",
    "penalty_weight",
    "reference",
    "run",
    "site_data",
    "soft",
]

# The mixing weight of the elastic net: half lasso, half ridge.
ALPHA = 0.5

# The loop stops when the optimality residual falls below TOL.
TOL = 1e-9
MAX_ROUNDS = 20000

# One level of multiplicative depth suffices: the encrypted replies are
# only added. scaling_mod_size is raised from 50 to 59 for precision,
# and first_mod_size = 60, the library default, is set explicitly. A
# moments reply has 2p + 1 = 1027 numbers, so the batch size is 2048.
CKKS_PARAMS: dict[str, Any] = dict(
    multiplicative_depth=1, scaling_mod_size=59, first_mod_size=60, batch_size=2048
)

Total = Callable[[dict[str, Any]], Any]


def reference() -> dict[str, Any]:
    """The reference fit shipped with the package.

    A fit of the same model on all records by coordinate descent, run
    to a tight tolerance, with the penalty weight it was fitted at.
    """
    return load_golden("cox_enet_reference")


def penalty_weight() -> float:
    """The penalty weight of the fits, chosen by cross-validation.

    :mod:`~homomorphepy.examples.cox_cv` chooses it across the sites.
    """
    return float(reference()["lambda"])


def site_data() -> dict[str, dict[str, Any]]:
    """Each site's rows, in the protocol's site order.

    A site holds its expression matrix ``x`` and a
    :class:`coxdev.CoxDeviance` built from its own survival times.
    """
    df = load_otta()
    gex, rows, _ = load_otta_gex()
    if list(df["ID"]) != rows:
        raise ValueError("clinical rows and expression rows are not aligned")
    out = {}
    for name in site_order():
        m = (df["site"] == name).to_numpy()
        out[name] = {
            "x": gex[m],
            "cox": CoxDeviance(
                event=df["time"].to_numpy(dtype=float)[m],
                status=df["status"].to_numpy(dtype=int)[m],
                tie_breaking="breslow",
            ),
        }
    return out


def all_records() -> dict[str, Any]:
    """All records in one place, with the site as the stratum.

    The same shape as one site's data, so :func:`local_summary` applies
    to it unchanged.
    """
    df = load_otta()
    gex, _, _ = load_otta_gex()
    return {
        "x": gex,
        "cox": CoxDeviance(
            event=df["time"].to_numpy(dtype=float),
            status=df["status"].to_numpy(dtype=int),
            strata=df["site"].cat.codes.to_numpy(),
            tie_breaking="breslow",
        ),
    }


def local_summary(data: dict[str, Any], query: dict[str, Any]) -> np.ndarray:
    """One site's reply to a query, computed on its own rows."""
    x = data["x"]
    if query["kind"] == "moments":
        return np.concatenate(([x.shape[0]], x.sum(axis=0), (x**2).sum(axis=0)))
    if query["kind"] == "deviance":
        at = data["cox"](x @ np.asarray(query["beta"], dtype=float))
        return np.concatenate(([at.deviance], x.T @ at.gradient))
    raise ValueError(f"unknown query kind {query['kind']!r}")


def soft(u: np.ndarray, t: float, lam: float, alpha: float) -> np.ndarray:
    """The proximal map of ``t`` times the elastic net penalty."""
    return (
        np.sign(u)
        * np.maximum(np.abs(u) - t * lam * alpha, 0.0)
        / (1.0 + t * lam * (1.0 - alpha))
    )


@dataclass
class EnetFit:
    """What :func:`enet_fit` returns.

    ``beta`` is on the scale of the data and ``gamma`` on the
    standardized scale. ``rounds`` counts the totals of deviance
    replies. ``gamma``, ``step`` and ``moments`` let a later call start
    from this fit.
    """

    beta: np.ndarray
    rounds: int
    residual: float
    gamma: np.ndarray
    step: float
    moments: np.ndarray

    @property
    def n_selected(self) -> int:
        return int(np.count_nonzero(self.beta))


def enet_fit(
    total: Total,
    lam: float,
    alpha: float,
    start: EnetFit | None = None,
    tol: float = TOL,
    max_rounds: int = MAX_ROUNDS,
) -> EnetFit:
    """Fit the elastic net by accelerated proximal gradient.

    ``total`` takes a query and returns the total of the sites' replies
    to it. Nothing else about the data reaches this function.

    The objective is ``deviance / (2 n)`` plus ``lam`` times the
    elastic net penalty, on genes scaled by their pooled standard
    deviations. The step size is found by backtracking, the momentum is
    restarted whenever it points uphill, and the loop stops when the
    optimality residual is below ``tol``.
    """
    if start is None:
        m = np.asarray(total({"kind": "moments"}), dtype=float)
    else:
        m = start.moments
    p = (len(m) - 1) // 2
    n = m[0]
    sigma = np.sqrt(m[p + 1 :] / n - (m[1 : p + 1] / n) ** 2)
    rounds = 0

    def evaluate(gamma: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal rounds
        rounds += 1
        tot = np.asarray(
            total({"kind": "deviance", "beta": gamma / sigma}), dtype=float
        )
        return tot[0] / (2 * n), tot[1:] / (2 * n * sigma)

    x = np.zeros(p) if start is None else start.gamma.copy()
    t = 1.0 if start is None else start.step
    v = x.copy()
    f_v, g_v = evaluate(v)
    theta = 1.0
    residual = np.inf
    while rounds < max_rounds:
        while True:  # backtracking on the step size
            x_new = soft(v - t * g_v, t, lam, alpha)
            f_new, g_new = evaluate(x_new)
            d = x_new - v
            if f_new <= f_v + g_v @ d + d @ d / (2 * t) + 1e-14 * abs(f_v):
                break
            t /= 2
        residual = float(np.max(np.abs(x_new - soft(x_new - g_new, 1.0, lam, alpha))))
        if residual < tol:
            x = x_new
            break
        if (v - x_new) @ (x_new - x) > 0:  # restart
            theta = 1.0
            x = x_new
            v = x_new
            f_v, g_v = f_new, g_new
        else:  # accelerate
            theta_new = (1 + np.sqrt(1 + 4 * theta**2)) / 2
            v = x_new + ((theta - 1) / theta_new) * (x_new - x)
            x = x_new
            theta = theta_new
            f_v, g_v = evaluate(v)
    return EnetFit(
        beta=x / sigma, rounds=rounds, residual=residual, gamma=x, step=t, moments=m
    )


@dataclass
class CoxResult:
    """The fits of :func:`run`, with what each is compared against."""

    backend: str
    alpha: float
    lam: float
    genes: list[str]
    fit: EnetFit  # on sums formed under encryption
    fit_plain: EnetFit  # on sums of the sites' replies in the clear
    fit_pooled: EnetFit  # on all records in one place
    beta_reference: np.ndarray  # the reference fit shipped with the package
    seconds: float
    keygen_seconds: float
    site_sizes: dict[str, int]
    site_events: dict[str, int]
    master: Master = field(repr=False)
    context: Context = field(repr=False)

    def _gap(self, other: np.ndarray) -> float:
        return float(np.max(np.abs(self.fit.beta - other)))

    @property
    def max_abs_vs_plain(self) -> float:
        return self._gap(self.fit_plain.beta)

    @property
    def max_abs_vs_pooled(self) -> float:
        return self._gap(self.fit_pooled.beta)

    @property
    def max_abs_vs_reference(self) -> float:
        return self._gap(self.beta_reference)

    @property
    def same_genes_as_reference(self) -> bool:
        return bool(np.array_equal(self.fit.beta != 0, self.beta_reference != 0))

    def table(self) -> list[dict[str, Any]]:
        """One row per fit: rounds, genes selected, distance from the others."""
        rows = []
        for label, f in [
            ("all records in one place", self.fit_pooled),
            ("sites' replies added in the clear", self.fit_plain),
            (f"sites' replies added under encryption ({self.backend})", self.fit),
        ]:
            rows.append(
                {
                    "sums formed": label,
                    "rounds": f.rounds,
                    "genes": f.n_selected,
                    "same genes as reference": bool(
                        np.array_equal(f.beta != 0, self.beta_reference != 0)
                    ),
                    "vs all records": float(
                        np.max(np.abs(f.beta - self.fit_pooled.beta))
                    ),
                    "vs reference": float(np.max(np.abs(f.beta - self.beta_reference))),
                }
            )
        return rows


def run(backend: Literal["ckks", "threshold"] = "threshold") -> CoxResult:
    """Fit the Cox elastic net across the sites through encryption.

    ``backend='ckks'`` uses a master that holds the one key;
    ``'threshold'`` uses n-of-n threshold keys, where each site holds a
    share and no party can decrypt alone. Everything after the master
    is constructed is identical between the two.
    """
    sites = site_data()
    names = list(sites)
    lam = penalty_weight()
    p = next(iter(sites.values()))["x"].shape[1]

    ctx = fhe_context("CKKS", **CKKS_PARAMS)
    workers = [make_worker(n, sites[n], local_summary) for n in names]
    started = time.perf_counter()
    if backend == "ckks":
        master: Master = make_ckks_master("Master", ctx, ctx.KeyGen())
        master.set_workers(workers)
    elif backend == "threshold":
        master = make_threshold_master("Aggregator", ctx, workers)
    else:
        raise ValueError(f"unknown backend {backend!r}; use 'ckks' or 'threshold'")
    keygen_seconds = time.perf_counter() - started

    def encrypted_total(query):
        length = 2 * p + 1 if query["kind"] == "moments" else p + 1
        return master.aggregate(query, length=length)

    started = time.perf_counter()
    fit = enet_fit(encrypted_total, lam, ALPHA)
    seconds = time.perf_counter() - started

    # The same loop with the encrypted sum replaced by an ordinary one,
    # and then on all records in one place.
    def plain_total(query):
        return sum(local_summary(sites[n], query) for n in names)

    pooled = all_records()

    def pooled_total(query):
        return local_summary(pooled, query)

    df = load_otta()
    _, _, genes = load_otta_gex()
    return CoxResult(
        backend=backend,
        alpha=ALPHA,
        lam=lam,
        genes=genes,
        fit=fit,
        fit_plain=enet_fit(plain_total, lam, ALPHA),
        fit_pooled=enet_fit(pooled_total, lam, ALPHA),
        beta_reference=np.asarray(reference()["beta_reference"], dtype=float),
        seconds=seconds,
        keygen_seconds=keygen_seconds,
        site_sizes={n: int((df["site"] == n).sum()) for n in names},
        site_events={n: int(df.loc[df["site"] == n, "status"].sum()) for n in names},
        master=master,
        context=ctx,
    )


if __name__ == "__main__":  # pragma: no cover
    for backend in ("ckks", "threshold"):
        r = run(backend)
        print(f"=== {backend} ===")
        print(f"sites: {len(r.site_sizes)}, patients: {sum(r.site_sizes.values())}")
        for row in r.table():
            print(
                f"{row['sums formed']:<52} rounds {row['rounds']:>5} "
                f"genes {row['genes']:>4} vs all records "
                f"{row['vs all records']:.2e} vs reference {row['vs reference']:.2e}"
            )
        print(
            f"encrypted fit: {r.seconds:.0f} s, "
            f"{r.seconds / r.fit.rounds:.3f} s per round\n"
        )
