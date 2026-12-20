"""Hermite response PCE under a Gaussian-coordinate input law.

Two ways to set up the input law and the model:

* ``--config <rq1.yaml>`` (thesis E2): input law, borehole conditioning, scenario
  (prescribed pumps and pressure, or prepared RUN inputs) and QoI cells are read
  from an RQ1 configuration such as ``configs/rq1.thesis.yaml``. ``--qoi`` selects
  ``roi`` (mean warming over its ``mean_anomaly_roi``, default), ``receptor:I``
  (warming at its I-th receptor) or ``field``. ``--n-modes`` keeps only the leading
  KL modes. Exact conditioning on b boreholes leaves ``m = modes - b`` independent
  posterior coordinates, and a degree-2 PCE needs at least ``(m+1)(m+2)/2`` runs
  (70 modes and 4 boreholes: 2 278 runs; 24 modes: 231 runs).
* the original serialized input model (``--input-model``) with prepared RUN inputs
  and the whole-field mean warming as QoI.
"""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path

import numpy as np

from ..sampling.input_model import load_conditional_kl_input_model
from ..pce import (
    CoordinateQoIEvaluator,
    MeanTemperatureAnomaly,
    ReceptorTemperatureAnomaly,
    RegionMeanTemperatureAnomaly,
    run_gaussian_pce,
    save_pce_proof_of_concept_result,
)
from ..surrogates import Release25Surrogate
from ..surrogates.release25_runtime import Release25Runtime
from ..surrogates.bounded_streamlines import configure_release25_streamlines
from ..io import runtime_versions, sha256_file


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="RQ1 configuration (thesis E2: configs/rq1.thesis.yaml); "
                        "replaces the input-model, asset and run options")
    parser.add_argument("--qoi", default=None, help="With --config: roi (default), receptor:I or field")
    parser.add_argument("--n-modes", type=int, default=None, help="With --config: number of leading KL modes")
    for name in ("input-model", "release25-repo", "cnn1-dir", "cnn2-dir", "prepared-pki-dir", "fixed-run-id"):
        parser.add_argument(f"--{name}", help="Required without --config")
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--n-train", type=int, required=True)
    parser.add_argument("--n-validation", type=int, required=True)
    parser.add_argument("--background-temperature", type=float, default=None,
                        help="Required without --config; overrides the config value")
    parser.add_argument("--cell-size-m", type=float, default=5.)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--train-seed", type=int, default=4901)
    parser.add_argument("--validation-seed", type=int, default=4902)
    parser.add_argument("--random-k", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--streamline-mode", choices=("release25", "bounded"), default="release25")
    parser.add_argument("--streamline-method", choices=("RK45", "RK23", "Radau"), default="RK45")
    parser.add_argument("--streamline-max-nfev", type=int, default=100000)
    parser.add_argument("--output", required=True)
    return parser


def _functional(choice, config, background):
    choice = choice or "roi"
    if choice == "field":
        return MeanTemperatureAnomaly(background)
    if choice == "roi":
        if config.mean_anomaly_roi is None:
            raise ValueError("the configuration has no qoi.mean_anomaly_roi")
        return RegionMeanTemperatureAnomaly(config.mean_anomaly_roi, background)
    if choice.startswith("receptor:"):
        index = int(choice.split(":", 1)[1])
        if not 0 <= index < len(config.receptors):
            raise ValueError(f"receptor index {index} outside 0..{len(config.receptors) - 1}")
        return ReceptorTemperatureAnomaly(config.receptors[index], background)
    raise ValueError("--qoi must be roi, receptor:I or field")


def main_from_config(args, parser):
    """E2 path: input law, scenario and QoI cells from an RQ1 configuration."""
    from dataclasses import replace

    from ..rq1.config import load_rq1_config
    from ..rq1.workflow import _build_grf_maps, _build_release25

    config = load_rq1_config(args.config)
    if args.n_modes is not None:
        if args.n_modes <= 0:
            parser.error("--n-modes must be positive")
        if config.input_model is not None:
            parser.error("--n-modes needs a manual grf block, not grf.input_model")
        if config.observation_std_log10_k == 0.0 and args.n_modes < len(config.observations):
            parser.error(f"exact conditioning on {len(config.observations)} boreholes needs at least as many KL modes")
        config = replace(config, n_modes=args.n_modes)
    background = config.background_temperature if args.background_temperature is None else args.background_temperature
    try:
        functional = _functional(args.qoi, config, background)
    except ValueError as error:
        parser.error(str(error))
    adapter, fixed, shape = _build_release25(config)
    _, conditional, _ = _build_grf_maps(config, shape)
    term_count = comb(conditional.dimension + args.degree, args.degree)
    if args.n_train < term_count or args.n_validation < 2:
        parser.error(f"need n_train >= {term_count} basis terms and n_validation >= 2 "
                     f"({conditional.dimension} KL modes; lower --n-modes or --degree)")
    configure_release25_streamlines(adapter, mode=config.streamline_mode, max_nfev=config.streamline_max_nfev,
                                    diagnostics=False, slow_streamline_seconds=config.streamline_slow_seconds)
    surrogate = Release25Surrogate(adapter, fixed, device=config.device)
    result = run_gaussian_pce(
        CoordinateQoIEvaluator(conditional, surrogate, functional, batch_size=args.batch_size),
        degree=args.degree, n_train=args.n_train, n_validation=args.n_validation,
        train_seed=args.train_seed, validation_seed=args.validation_seed,
    )
    paths = save_pce_proof_of_concept_result(result, args.output, metadata={
        "uq_mode": "release25_gaussian_hermite_pce", "field_map": conditional.metadata,
        "config": str(Path(args.config).resolve()), "config_sha256": sha256_file(Path(args.config)),
        "scenario": None if config.scenario is None else config.to_dict()["scenario"],
        "fixed_run_id": config.fixed_run_id, "random_k": config.random_k, "kl_modes": int(conditional.dimension),
        "qoi": {"name": functional.name, "background_temperature_c": background},
        "train_seed": args.train_seed, "validation_seed": args.validation_seed,
        "runtime_versions": runtime_versions(),
    })
    print(f"Saved Hermite PCE ({term_count} terms, {functional.name}) and validation to {paths[0]}")
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config is not None:
        return main_from_config(args, parser)
    missing = [name for name in ("input_model", "release25_repo", "cnn1_dir", "cnn2_dir", "prepared_pki_dir",
                                 "fixed_run_id", "background_temperature") if getattr(args, name) is None]
    if missing:
        parser.error("without --config these options are required: "
                     + ", ".join("--" + m.replace("_", "-") for m in missing))
    loaded = load_conditional_kl_input_model(args.input_model)
    if args.degree < 0:
        parser.error("degree must be non-negative")
    term_count = comb(loaded.conditional.dimension + args.degree, args.degree)
    if args.n_train < term_count or args.n_validation < 2:
        parser.error(f"need n_train >= {term_count} basis terms and n_validation >= 2")
    runtime = Release25Runtime.from_paths(
        release25_repo=args.release25_repo, cnn1_dir=args.cnn1_dir, cnn2_dir=args.cnn2_dir,
        prepared_pki_dir=args.prepared_pki_dir, run_id=args.fixed_run_id, device=args.device,
        random_k=args.random_k, streamline_method=args.streamline_method,
    )
    expected_domain = np.asarray(runtime.scenario.shape) * args.cell_size_m
    if (tuple(runtime.scenario.shape) != loaded.conditional.field_shape
            or not np.allclose(expected_domain, loaded.prior.domain_size_m, rtol=0, atol=1e-8)):
        parser.error("input law must match the fixed LGCNN scenario's shape and physical cell size")
    configure_release25_streamlines(runtime.adapter, mode=args.streamline_mode,
                                    max_nfev=args.streamline_max_nfev, diagnostics=False, slow_streamline_seconds=2.)
    surrogate = Release25Surrogate(runtime.adapter, runtime.scenario.fixed, device=args.device)
    functional = MeanTemperatureAnomaly(args.background_temperature)
    result = run_gaussian_pce(
        CoordinateQoIEvaluator(loaded.conditional, surrogate, functional, batch_size=args.batch_size),
        degree=args.degree, n_train=args.n_train, n_validation=args.n_validation,
        train_seed=args.train_seed, validation_seed=args.validation_seed,
    )
    paths = save_pce_proof_of_concept_result(result, args.output, metadata={
        "uq_mode": "release25_gaussian_hermite_pce", "field_map": loaded.conditional.metadata,
        "input_model": str(loaded.source_path), "input_model_sha256": sha256_file(loaded.source_path),
        "fixed_run_id": args.fixed_run_id, "random_k": args.random_k,
        "qoi": {"name": functional.name, "background_temperature_c": args.background_temperature},
        "train_seed": args.train_seed, "validation_seed": args.validation_seed,
        "runtime_versions": runtime_versions(),
    })
    print(f"Saved Hermite PCE ({term_count} terms) and independent Gaussian validation to {paths[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
