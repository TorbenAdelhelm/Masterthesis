"""Replay 5080 or use cached paired pump windows, then fit, audit and plot."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Path to dataset_giant_100hp_varyK")
    source.add_argument("--reuse-pairs", action="store_true", help="Read verified pairs under --out")
    parser.add_argument("--out", type=Path, default=ROOT / "run_output/paired_pce_5080")
    parser.add_argument("--budget", type=int, default=20, help="Number of paired RUN_1 regions")
    parser.add_argument("--dimension", type=int, default=5, help="Number of Gaussian coordinates")
    args = parser.parse_args()
    out = args.out.resolve()
    pairs, results = out / "pairs", out / "results"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))

    def run(*cmd):
        subprocess.run([sys.executable, "-X", "utf8", *cmd], check=True, cwd=ROOT, env=env)

    if args.dataset:
        run("-m", "subsurface_uq.experiments.legacy.paired_5080",
            "--dataset", args.dataset.resolve(), "--out", pairs)
    elif not (pairs / "pairs.json").is_file():
        parser.error(f"No pairs.json in {pairs}. Use --dataset for the first run.")
    run("-m", "subsurface_uq.experiments.legacy.paired_pce_5080", "--pairs", pairs, "--out", results,
        "--budget", str(args.budget), "--dimension", str(args.dimension))
    run("-m", "subsurface_uq.experiments.legacy.paired_pce_audit", "--pairs", pairs, "--results", results)
    run(Path(__file__).with_name("report.py").resolve(), "--folder", out)


if __name__ == "__main__":
    main()
