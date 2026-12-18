"""Cross-validation of the Cox elastic net across sites.

:mod:`~homomorphepy.examples.cox` fits the study-stratified Cox elastic
net at a given penalty weight. This module chooses that weight by
K-fold cross-validation, across the sites.

Each site assigns its own patients to the folds and tells no one. A
query now names a fold, and the site answers on its patients outside
that fold; fold 0 stands for no fold, that is, all of its patients.
For each fold the model is fitted along a decreasing sequence of
penalty weights by :func:`~homomorphepy.examples.cox.enet_fit`, each
fit starting from the one before, and one more round scores the fit on
the patients in the fold: the difference between its deviance on all
patients and its deviance on the patients outside the fold, per
patient in the fold.

Everything the aggregator uses is a sum over the sites: the deviances,
the gradients, and the number of patients in each fold.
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
from homomorphepy.examples.cox import (
    ALPHA,
    CKKS_PARAMS,
    EnetFit,
    enet_fit,
    local_summary,
)
from homomorphepy.fixtures import load_json, load_otta, load_otta_gex, site_order

__all__ = [
    "CV_TOL",
    "NFOLDS",
    "NLAMBDA",
    "PATIENCE",
    "RATIO",
    "CvPath",
    "CvResult",
    "cv_path",
    "fold_labels",
    "lambda_sequence",
    "local_summary_cv",
    "run",
    "site_data",
]

NFOLDS = 5

# The sequence of penalty weights: NLAMBDA values, the last RATIO times
# the first, equally spaced on the log scale.
NLAMBDA = 60
RATIO = 1e-4

# The fits inside the cross-validation stop at a looser tolerance than
# the final fit, and the path stops once the minimum of the curve lies
# PATIENCE values back.
CV_TOL = 1e-5
PATIENCE = 5

Total = Callable[[dict[str, Any]], Any]


def fold_labels() -> np.ndarray:
    """The fold of each patient, in the row order of the clinical table.

    Drawn within site and survival status, so each fold has its share
    of every site's deaths. The assignment ships with the package so
    that every run uses the same folds.
    """
    return np.asarray(load_json("otta_folds")["foldid"], dtype=int)


def site_data() -> dict[str, dict[str, Any]]:
    """Each site's rows with their fold labels, in the protocol's site order.

    ``cox[k]`` is the site's :class:`coxdev.CoxDeviance` on its
    patients outside fold ``k``, and ``cox[0]`` the one on all of them.
    """
    df = load_otta()
    gex, rows, _ = load_otta_gex()
    if list(df["ID"]) != rows:
        raise ValueError("clinical rows and expression rows are not aligned")
    folds = fold_labels()
    event = df["time"].to_numpy(dtype=float)
    status = df["status"].to_numpy(dtype=int)
    out = {}
    for name in site_order():
        m = (df["site"] == name).to_numpy()
        fold = folds[m]
        out[name] = {
            "x": gex[m],
            "fold": fold,
            "cox": {
                k: CoxDeviance(
                    event=event[m][fold != k],
                    status=status[m][fold != k],
                    tie_breaking="breslow",
                )
                for k in range(NFOLDS + 1)
            },
        }
    return out


def local_summary_cv(data: dict[str, Any], query: dict[str, Any]) -> np.ndarray:
    """One site's reply to a query that names a fold."""
    outside = data["fold"] != query["fold"]
    rows = {"x": data["x"][outside], "cox": data["cox"][query["fold"]]}
    if query["kind"] in ("moments", "deviance"):
        return local_summary(rows, query)
    if query["kind"] == "heldout":
        everyone = {"x": data["x"], "cox": data["cox"][0]}
        at = {"kind": "deviance", "beta": query["beta"]}
        return np.array(
            [
                local_summary(everyone, at)[0],
                local_summary(rows, at)[0],
                np.count_nonzero(~outside),
            ]
        )
    raise ValueError(f"unknown query kind {query['kind']!r}")


def lambda_sequence(
    total: Total, alpha: float, nlambda: int = NLAMBDA, ratio: float = RATIO
) -> np.ndarray:
    """The decreasing sequence of penalty weights, from two rounds.

    The largest weight is the smallest at which no gene enters the
    fit on all records, which the gradient at zero gives.
    """
    m = np.asarray(total({"kind": "moments", "fold": 0}), dtype=float)
    p = (len(m) - 1) // 2
    n = m[0]
    sigma = np.sqrt(m[p + 1 :] / n - (m[1 : p + 1] / n) ** 2)
    at_zero = np.asarray(
        total({"kind": "deviance", "beta": np.zeros(p), "fold": 0}), dtype=float
    )
    lambda_max = np.max(np.abs(at_zero[1:] / (2 * n * sigma))) / alpha
    return lambda_max * ratio ** (np.arange(nlambda) / (nlambda - 1))


@dataclass
class CvPath:
    """A cross-validation curve over the penalty weights visited.

    ``index_min`` counts from zero. ``rounds`` has one row per fold and
    one column per weight.
    """

    lam: np.ndarray
    cvm: np.ndarray
    cvsd: np.ndarray
    rounds: np.ndarray
    index_min: int

    @property
    def lambda_min(self) -> float:
        return float(self.lam[self.index_min])


def cv_path(
    total: Total,
    lam: np.ndarray,
    alpha: float,
    nfolds: int = NFOLDS,
    tol: float = CV_TOL,
    patience: int = PATIENCE,
) -> CvPath:
    """Cross-validate along ``lam``, stopping once the curve has turned."""

    def in_fold(k: int) -> Total:
        return lambda query: total({**query, "fold": k})

    fits: list[EnetFit | None] = [None] * nfolds  # the latest fit of each fold
    cvraw = np.full((nfolds, len(lam)), np.nan)
    rounds = np.zeros((nfolds, len(lam)), dtype=int)
    n_k = np.zeros(nfolds)
    cvm = np.full(len(lam), np.nan)
    cvsd = np.full(len(lam), np.nan)
    done = 0
    for j in range(len(lam)):
        for k in range(nfolds):
            fit = enet_fit(in_fold(k + 1), lam[j], alpha, start=fits[k], tol=tol)
            fits[k] = fit
            h = np.asarray(
                in_fold(k + 1)({"kind": "heldout", "beta": fit.beta}), dtype=float
            )
            cvraw[k, j] = (h[0] - h[1]) / h[2]
            n_k[k] = h[2]
            rounds[k, j] = fit.rounds + 1
        cvm[j] = np.average(cvraw[:, j], weights=n_k)
        cvsd[j] = np.sqrt(
            np.average((cvraw[:, j] - cvm[j]) ** 2, weights=n_k) / (nfolds - 1)
        )
        done = j + 1
        if j - int(np.argmin(cvm[:done])) >= patience:
            break
    return CvPath(
        lam=lam[:done],
        cvm=cvm[:done],
        cvsd=cvsd[:done],
        rounds=rounds[:, :done],
        index_min=int(np.argmin(cvm[:done])),
    )


@dataclass
class CvResult:
    """The cross-validation of :func:`run`, in the clear and encrypted."""

    backend: str
    alpha: float
    lambda_all: np.ndarray  # the sequence derived under encryption
    cv: CvPath  # on sums formed under encryption
    cv_plain: CvPath  # on sums of the sites' replies in the clear
    rounds: int  # every encrypted sum, the two of the sequence included
    seconds: float
    seconds_plain: float
    master: Master = field(repr=False)
    context: Context = field(repr=False)

    @property
    def max_abs_vs_plain(self) -> float:
        return float(np.max(np.abs(self.cv.cvm - self.cv_plain.cvm)))


def run(backend: Literal["ckks", "threshold"] = "threshold") -> CvResult:
    """Cross-validate the Cox elastic net across the sites through encryption."""
    sites = site_data()
    names = list(sites)
    p = next(iter(sites.values()))["x"].shape[1]

    def plain_total(query):
        return sum(local_summary_cv(sites[n], query) for n in names)

    started = time.perf_counter()
    cv_plain = cv_path(plain_total, lambda_sequence(plain_total, ALPHA), ALPHA)
    seconds_plain = time.perf_counter() - started

    ctx = fhe_context("CKKS", **CKKS_PARAMS)
    workers = [make_worker(n, sites[n], local_summary_cv) for n in names]
    if backend == "ckks":
        master: Master = make_ckks_master("Master", ctx, ctx.KeyGen())
        master.set_workers(workers)
    elif backend == "threshold":
        master = make_threshold_master("Aggregator", ctx, workers)
    else:
        raise ValueError(f"unknown backend {backend!r}; use 'ckks' or 'threshold'")

    lengths = {"moments": 2 * p + 1, "deviance": p + 1, "heldout": 3}
    rounds = 0

    def encrypted_total(query):
        nonlocal rounds
        rounds += 1
        return master.aggregate(query, length=lengths[query["kind"]])

    started = time.perf_counter()
    lambda_all = lambda_sequence(encrypted_total, ALPHA)
    cv = cv_path(encrypted_total, lambda_all, ALPHA)
    seconds = time.perf_counter() - started

    return CvResult(
        backend=backend,
        alpha=ALPHA,
        lambda_all=lambda_all,
        cv=cv,
        cv_plain=cv_plain,
        rounds=rounds,
        seconds=seconds,
        seconds_plain=seconds_plain,
        master=master,
        context=ctx,
    )


if __name__ == "__main__":  # pragma: no cover
    r = run()
    print(f"weights visited: {len(r.cv.lam)}; minimum at index {r.cv.index_min}")
    print(f"lambda at the minimum: {r.cv.lambda_min:.6g}")
    print(f"largest |encrypted - clear| over the curve: {r.max_abs_vs_plain:.2e}")
    print(
        f"{r.rounds} rounds in {r.seconds / 60:.1f} min; "
        f"in the clear {r.seconds_plain:.1f} s"
    )
