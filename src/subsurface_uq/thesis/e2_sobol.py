"""E2: Sobol indices from saved PCE results (thesis 8.5, 11.2).

Reads one or more ``.npz`` files written by ``save_pce_proof_of_concept_result``
(for example from ``subsurface-uq-release25-gaussian-pce``), computes first-order
and total Sobol indices of the KL coordinates from the PCE coefficients and
writes ``sobol.json``, ``sobol.csv`` and a bar chart per file. No model runs.

    python -m subsurface_uq.thesis.e2_sobol run_output/pce/*.npz --out run_output/thesis/e2_sobol
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..pce.sobol import sobol_from_coefficients


def analyze(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        indices = sobol_from_coefficients(data["multi_indices"], data["coefficients"])
    return {"source": str(path), **indices.to_dict()}


def plot(result: dict, destination: Path, top: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.asarray(result["ranking_by_total"])[:top]
    x = np.arange(order.size)
    fig, ax = plt.subplots(figsize=(max(4.0, 0.35 * order.size + 2), 3.2))
    ax.bar(x - 0.2, np.asarray(result["first_order"])[order], 0.4, label="first order $S_i$")
    ax.bar(x + 0.2, np.asarray(result["total"])[order], 0.4, label="total $S_{T,i}$")
    ax.set_xticks(x, [f"ξ{i + 1}" for i in order])
    ax.set(ylabel="share of output variance", ylim=(0, 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pce_results", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("run_output/thesis/e2_sobol"))
    p.add_argument("--top", type=int, default=15, help="Inputs shown in the bar chart")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    results = [analyze(path) for path in args.pce_results]
    (args.out / "sobol.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    with (args.out / "sobol.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "input", "first_order", "total"])
        for r in results:
            for i, (s1, st) in enumerate(zip(r["first_order"], r["total"], strict=True)):
                w.writerow([r["source"], f"xi{i + 1}", s1, st])
    for r, path in zip(results, args.pce_results, strict=True):
        plot(r, args.out / f"{path.stem}_sobol.png", args.top)
        print(
            f"{path.name}: variance {r['variance']:.4g}, interactions {r['interaction_share']:.1%}, "
            f"top inputs {[i + 1 for i in r['ranking_by_total'][:3]]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
