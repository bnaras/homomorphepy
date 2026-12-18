"""Record the encrypted Cox elastic net fits for the documentation.

Each fit is over a thousand encrypted rounds across twenty sites, a
few minutes under either key arrangement, which is too long to run on
every documentation render. This script runs both once and writes the
results to ``cox_fits.json``; ``docs/cox.qmd`` and
``docs/cox-threshold.qmd`` read that file and never hard-code a value.

Run from the repository root::

    OMP_NUM_THREADS=2 uv run python docs/_recorded/record_cox.py

Nothing here is hidden: the numbers in the rendered pages come from
this script, and re-running it regenerates them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from homomorphepy.examples import cox

OUT = Path(__file__).with_name("cox_fits.json")


def record(backend: str) -> dict:
    r = cox.run(backend)  # type: ignore[arg-type]
    out = {
        "rounds": int(r.fit.rounds),
        "step": float(r.fit.step),
        "residual": float(r.fit.residual),
        "n_selected": int(r.fit.n_selected),
        "seconds": round(r.seconds, 1),
        "keygen_seconds": round(r.keygen_seconds, 3),
        "max_abs_vs_plain": float(r.max_abs_vs_plain),
        "beta": np.asarray(r.fit.beta, dtype=float).tolist(),
    }
    if backend == "threshold":
        # Who holds key material after the key generation chain.
        out["master_holds_shares"] = hasattr(r.master, "_share")
        out["sites_hold_own_shares"] = all(w.has_share for w in r.master.workers)
    return out


def main() -> None:
    payload = {
        "provenance": f"docs/_recorded/record_cox.py, {date.today().isoformat()}",
        "alpha": cox.ALPHA,
        "lambda": cox.penalty_weight(),
        "tol": cox.TOL,
        "ckks": record("ckks"),
        "threshold": record("threshold"),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT}")
    for b in ("ckks", "threshold"):
        print(
            f"{b}: {payload[b]['rounds']} rounds, {payload[b]['seconds']} s, "
            f"{payload[b]['n_selected']} genes"
        )


if __name__ == "__main__":
    main()
