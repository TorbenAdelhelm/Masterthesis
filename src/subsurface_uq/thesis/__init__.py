"""Thesis layer: one entry point per experiment of the thesis outline (Chapter 10.5).

The methods live in the library packages (``sampling``, ``propagation``, ``pce``,
``statistics``, ``surrogates``, ``visualization``). This package only maps the
experiments E1-E5 to the commands that produce their results, so that every
figure in Chapter 11 can be traced to one command.

    subsurface-uq-thesis list
    subsurface-uq-thesis run E4 --ensemble run_output/qrf_5080 --out run_output/thesis/e4
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    key: str
    title: str
    chapters: str
    research_question: str
    module: str | None
    command: str
    needs: str


EXPERIMENTS: dict[str, Experiment] = {
    e.key: e
    for e in (
        Experiment(
            "E1",
            "Baseline: released 5080 data set fields as realizations",
            "10.5, 11.2",
            "RQ1",
            "subsurface_uq.experiments.release25_empirical",
            "subsurface-uq-release25 --help",
            "release25 code, 5080 weights, prepared fields",
        ),
        Experiment(
            "E2",
            "Input UQ: MC vs LHS vs RQMC convergence, PCE and Sobol indices",
            "8.3-8.5, 11.2",
            "RQ1",
            "subsurface_uq.thesis.e2_sobol",
            "subsurface-uq-release25-rq1 --config configs/rq1.thesis.yaml  "
            "(sampling.comparison_methods: [MC, RQMC, LHS]); "
            "subsurface-uq-release25-gaussian-pce --config configs/rq1.thesis.yaml --qoi roi --n-modes 24 "
            "--degree 2 --n-train 300 --n-validation 50 --output run_output/thesis/e2_pce/pce; "
            "subsurface-uq-thesis run E2 run_output/thesis/e2_pce/pce.npz; "
            "variants (correlation length, boreholes): python -m subsurface_uq.thesis.e2_variants "
            "(see docs/thesis_map.md)",
            "LGCNN assets for propagation; Sobol step needs only the saved PCE .npz",
        ),
        Experiment(
            "E3",
            "Surrogate validity: LGCNN 5080 vs PFLOTRAN",
            "11.3",
            "RQ4",
            None,
            "python examples/qrf_5080/pflotran_check.py run|report|pairs --out run_output/qrf_5080",
            "PFLOTRAN on the compute machine (pairs: existing domain-study runs)",
        ),
        Experiment(
            "E4",
            "Pixel-wise QRF on dT vs per-pixel empirical quantiles",
            "9.4-9.6, 11.4",
            "RQ2",
            "subsurface_uq.thesis.e4_pixel_qrf",
            "python examples/qrf_5080/workflow.py --stage ensemble --n 1200 --out run_output/qrf_5080; "
            "subsurface-uq-thesis run E4 --ensemble run_output/qrf_5080",
            "LGCNN ensemble folder; the QRF step needs no LGCNN run",
        ),
        Experiment(
            "E5",
            "Risk products: QRF vs MC exceedance maps, plume length",
            "8.6-8.7, 11.5",
            "RQ3",
            "subsurface_uq.thesis.e4_pixel_qrf",
            "part of E4 (exceedance maps; plume length: scalar QRF vs empirical, plume_length_metrics.csv)",
            "same as E4",
        ),
    )
}

__all__ = ["EXPERIMENTS", "Experiment"]
