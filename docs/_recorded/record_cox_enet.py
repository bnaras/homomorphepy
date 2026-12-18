"""Record the two consensus-ADMM runs for the documentation.

Each ADMM iteration is one conic solve per site, twenty in all, and the
example runs several hundred iterations twice -- with an unencrypted
average and with the encrypted one -- which is too long to run on every
documentation render. This script runs it once and writes the results
to ``cox_enet_run.json``; ``docs/cox-enet.qmd`` reads that file and
never hard-codes a value.

Run from the repository root::

    OMP_NUM_THREADS=2 uv run python docs/_recorded/record_cox_enet.py

Nothing here is hidden: the numbers in the rendered page come from
this script, and re-running it regenerates them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from homomorphepy.examples import cox_enet

OUT = Path(__file__).with_name("cox_enet_run.json")

# The sites' solves run on this many threads.
CORES = 8


def main() -> None:
    r = cox_enet.run(cores=CORES)
    top8 = np.argsort(-np.abs(r.z_enc), kind="stable")[:8]
    payload = {
        "provenance": (
            f"docs/_recorded/record_cox_enet.py, {date.today().isoformat()}"
        ),
        "cores": CORES,
        "n_iter_ref": int(r.n_iter_ref),
        "n_iter_enc": int(r.n_iter_enc),
        "seconds_ref": round(r.seconds_ref, 1),
        "seconds_enc": round(r.seconds_enc, 1),
        "pool_agree_n": float(r.pool_agree_n),
        "pool_agree_mu": float(r.pool_agree_mu),
        "pool_agree_sigma": float(r.pool_agree_sigma),
        "sigma": np.asarray(r.sigma, dtype=float).tolist(),
        "z_ref": np.asarray(r.z_ref, dtype=float).tolist(),
        "z_enc": np.asarray(r.z_enc, dtype=float).tolist(),
        # The eight genes with the largest coefficients at convergence
        # (column positions, counted from zero), and the encrypted
        # consensus iterate of those genes after every iteration: one
        # row per iteration. The page plots these against the reference
        # fit.
        "top8": top8.tolist(),
        "trajectory_top": np.asarray(r.trajectory, dtype=float)[:, top8].tolist(),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"wrote {OUT}: iterations {r.n_iter_ref} and {r.n_iter_enc}, "
        f"{(r.seconds_ref + r.seconds_enc) / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
