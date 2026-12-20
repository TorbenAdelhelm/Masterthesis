"""``subsurface-uq-thesis``: list the thesis experiments or run one of them."""

from __future__ import annotations

import argparse
import importlib
import sys

from . import EXPERIMENTS


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="subsurface-uq-thesis", description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="Show experiments, chapters and commands")
    run = sub.add_parser("run", help="Run an experiment; further arguments go to it", add_help=False)
    run.add_argument("key", choices=sorted(EXPERIMENTS))
    args, rest = p.parse_known_args(argv)
    if args.action == "list":
        for e in EXPERIMENTS.values():
            print(
                f"{e.key}  {e.title}\n    chapters {e.chapters}, {e.research_question}\n"
                f"    command: {e.command}\n    needs: {e.needs}\n"
            )
        return 0
    experiment = EXPERIMENTS[args.key]
    if experiment.module is None:
        print(f"{experiment.key} runs outside the package:\n  {experiment.command}")
        return 0
    return int(importlib.import_module(experiment.module).main(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
