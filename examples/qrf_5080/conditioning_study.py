"""Is the borehole effect general, or specific to one hidden field and one borehole?

    python examples/qrf_5080/conditioning_study.py --asset-root run_output/gaussian-assets \
      --baseline run_output/qrf_5080_uncond --out run_output/conditioning_study

For every hidden field (``--truth-seeds``, default 1 to 10) two conditional ensembles are run
with ``workflow.py``. Both use the prior of ``--prior`` (default: the default prior of ``workflow.py``)
and four boreholes:

* ``near``: the positions of the default ensemble. The first borehole lies 22 m from the upstream pump.
* ``moved``: the same positions, but the first borehole is moved to the cell ``--moved-cell``,
  260 m beside that pump, more than one correlation length from both pumps.

Both layouts of a hidden field use the same random numbers, so their difference is caused by the
position. Different hidden fields use different random numbers. Hidden field 1 with ``near`` repeats
the first runs of the default ensemble. The evaluation is ``subsurface_uq.thesis.conditioning_effect``.

An interrupted study continues with the same command. ``--stage report`` only evaluates.
Upload the ZIP that the last line names. The fields stay in ``--out`` (about 1.5 MB per run).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import workflow  # noqa: E402

NEAR = ((282, 274), (339, 362), (194, 200), (237, 234))  # default design of workflow.py
MOVED = (282, 324)


def case_folder(out, layout, seed):
    return out / f"{layout}_truth{seed:02d}"


def case_arguments(args, layout, seed):
    cells = NEAR if layout == "near" else (tuple(args.moved_cell), *NEAR[1:])
    argv = ["--stage", "ensemble", "--n", str(args.n), "--truth-seed", str(seed),
            "--seed-offset", str(1000 + 10000 * (seed - 1)), "--borehole-cells", *(str(v) for c in cells for v in c),
            "--asset-root", str(args.asset_root), "--device", args.device, "--threads", str(args.threads),
            "--out", str(case_folder(args.out, layout, seed))]
    if args.prior is not None:
        argv += ["--prior", str(args.prior)]
    for name in ("release25_repo", "cnn1_dir", "cnn2_dir"):
        if getattr(args, name) is not None:
            argv += ["--" + name.replace("_", "-"), getattr(args, name)]
    return argv


def check_baseline(folder, prior_file=None):
    """The baseline must be an unconditional ensemble of the same prior."""
    from subsurface_uq.sampling.prior import PermeabilityPrior
    path = folder / "ensemble" / "meta.json"
    if not path.is_file():
        raise SystemExit(f"--baseline {folder} holds no ensemble/meta.json")
    meta = json.loads(path.read_text(encoding="utf-8"))
    prior = PermeabilityPrior() if prior_file is None else PermeabilityPrior.from_yaml(prior_file)
    if meta.get("boreholes") or PermeabilityPrior.from_meta(meta) != prior:
        raise SystemExit(f"--baseline {folder} is not an unconditional ensemble of the "
                         f"{'default prior' if prior_file is None else f'prior {prior_file}'}")
    if meta.get("step3_grid") != workflow.STEP3_GRID:
        raise SystemExit(f"--baseline {folder} was computed before the plume offset fix; rerun it with workflow.py")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", type=Path, default=Path("run_output/qrf_5080_uncond"),
                   help="Output folder of the unconditional ensemble")
    p.add_argument("--out", type=Path, default=Path("run_output/conditioning_study"))
    p.add_argument("--prior", type=Path, default=None, help="Prior YAML file as in workflow.py; the baseline must use it too")
    p.add_argument("--truth-seeds", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--n", type=int, default=200, help="Runs per case")
    p.add_argument("--moved-cell", type=int, nargs=2, default=list(MOVED), metavar=("ROW", "COL"))
    p.add_argument("--stage", choices=["all", "report"], default="all")
    p.add_argument("--note", default="", help="Remark printed in red on the first page")
    p.add_argument("--asset-root", type=Path, default=Path("."), help="As in workflow.py")
    p.add_argument("--release25-repo", default=None, help="As in workflow.py")
    p.add_argument("--cnn1-dir", default=None, help="As in workflow.py")
    p.add_argument("--cnn2-dir", default=None, help="As in workflow.py")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    seeds = sorted(set(args.truth_seeds))
    if len(seeds) < 3 or seeds[0] < 1 or args.n < 2:
        p.error("choose at least three positive --truth-seeds and --n of at least 2")
    args.out = args.out.resolve()
    check_baseline(args.baseline, args.prior)
    layouts = ("near", "moved")
    if args.stage == "all":
        for i, (seed, layout) in enumerate([(s, name) for s in seeds for name in layouts], 1):
            print(f"\n=== case {i}/{2 * len(seeds)}: hidden field {seed}, borehole layout '{layout}' ===", flush=True)
            workflow.main(case_arguments(args, layout, seed))
    from subsurface_uq.thesis.conditioning_effect import write_report
    archive = write_report(
        args.out / "conditioning_effect", {name: {s: case_folder(args.out, name, s) for s in seeds} for name in layouts},
        args.baseline, max_runs=args.n, note=args.note,
        descriptions=dict(near="first borehole 22 m from the upstream pump",
                          moved="first borehole moved away from both pumps"))
    print("Archive for upload:", archive, flush=True)


if __name__ == "__main__":
    main()
