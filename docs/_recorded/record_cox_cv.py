"""Record the encrypted cross-validation for the documentation.

The cross-validation under threshold keys fits the model along the
sequence of penalty weights once per fold, tens of thousands of
encrypted rounds across twenty sites, which is too long to run on
every documentation render. This script runs it once and writes the
results to ``cox_cv_run.json``; ``docs/cox-cv.qmd`` reads that file and
never hard-codes a value.

Run from the repository root::

    OMP_NUM_THREADS=2 uv run python docs/_recorded/record_cox_cv.py

Nothing here is hidden: the numbers in the rendered page come from
this script, and re-running it regenerates them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from homomorphepy.examples import cox_cv

OUT = Path(__file__).with_name("cox_cv_run.json")


def main() -> None:
    r = cox_cv.run("threshold")
    payload = {
        "provenance": f"docs/_recorded/record_cox_cv.py, {date.today().isoformat()}",
        "backend": r.backend,
        "alpha": r.alpha,
        "nfolds": cox_cv.NFOLDS,
        "tol": cox_cv.CV_TOL,
        "patience": cox_cv.PATIENCE,
        "rounds": int(r.rounds),
        "seconds": round(r.seconds, 1),
        "seconds_plain": round(r.seconds_plain, 1),
        "max_abs_vs_plain": float(r.max_abs_vs_plain),
        "lambda_all": np.asarray(r.lambda_all, dtype=float).tolist(),
        # The curve under encryption; index_min counts from zero.
        "lam": np.asarray(r.cv.lam, dtype=float).tolist(),
        "cvm": np.asarray(r.cv.cvm, dtype=float).tolist(),
        "cvsd": np.asarray(r.cv.cvsd, dtype=float).tolist(),
        "index_min": int(r.cv.index_min),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"wrote {OUT}: {payload['rounds']} rounds in "
        f"{payload['seconds'] / 60:.1f} min, minimum at index {payload['index_min']}"
    )


if __name__ == "__main__":
    main()
