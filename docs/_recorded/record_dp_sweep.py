"""Record the DP noise sweep for the documentation.

Each fit of the sweep is over a thousand encrypted rounds across twenty
sites under threshold keys, a few minutes, and the sweep has seven of
them. That is too slow for every documentation render, so this script
runs the sweep once and writes ``dp_sweep.json``; ``docs/dp.qmd`` reads
that file rather than carrying hand-typed numbers.

Run from the repository root::

    OMP_NUM_THREADS=2 uv run python docs/_recorded/record_dp_sweep.py

Nothing here is hidden: the tables in the rendered page come from this
script, and re-running it regenerates them.
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

from homomorphepy.examples import dp

OUT = Path(__file__).with_name("dp_sweep.json")


def main() -> None:
    started = time.monotonic()
    reference = dp.fit_without_noise()
    rows = []
    for sigma in dp.SIGMAS:
        fit = dp.fit_at_sigma(sigma, reference=reference, seed=1)
        rows.append(
            {
                "sigma": sigma,
                "rounds": fit.rounds,
                "genes": fit.n_selected,
                "genes_differ": fit.genes_differ,
                "max_abs_diff": fit.max_abs_diff,
            }
        )
        print(
            f"sigma={sigma:<7g} genes={fit.n_selected} "
            f"differ={fit.genes_differ} diff={fit.max_abs_diff:.3g}"
        )

    minutes = (time.monotonic() - started) / 60.0
    OUT.write_text(
        json.dumps(
            {
                "provenance": (
                    f"docs/_recorded/record_dp_sweep.py, {date.today().isoformat()}"
                ),
                "wall_clock_minutes": round(minutes, 1),
                "reference": {
                    "rounds": reference.rounds,
                    "step": reference.step,
                    "genes": reference.n_selected,
                },
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {OUT} after {minutes:.1f} min")


if __name__ == "__main__":
    main()
