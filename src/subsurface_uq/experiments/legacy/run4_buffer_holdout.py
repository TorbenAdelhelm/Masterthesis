"""Compare RUN_4 borehole predictions with and without a 1 km exterior conditioning band."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from .borehole_comparison import exact_law
from .workbook_sites import write_table
from ...io import sha256_file
from ...sampling.borehole_residual import fit_residual_law
from ...sampling.munich_measurements import (
    hydraulic_conductivity_to_intrinsic_permeability,
    load_munich_hydraulic_conductivity_measurements,
)
from ...sampling.workbook_prior import fit_wells
from ...validation.measurement_model import balanced_block_folds, block_coordinates, buffered_training_mask


BLOCK_M = 2000.
HALO_M = 1000.
GUARDS_M = (0, 500)
FOLDS = 3
SEED = 20261202
Z90 = NormalDist().inv_cdf(.95)


@dataclass
class Wells:
    row: np.ndarray
    xy: np.ndarray
    local_m: np.ndarray
    logs: np.ndarray
    inside: np.ndarray
    edge_m: np.ndarray


def geometry(xy, registration, affine, shape):
    """Continuous native coordinates and projected distance to the finite RUN polygon."""
    a, b, east, d, e, north = affine
    pixel_to_xy = np.array([[b, a], [e, d]])
    matrix = pixel_to_xy @ np.array(registration["native_rc_to_parent_rc"])
    origin = np.array([east, north]) + pixel_to_xy @ (np.array(registration["parent_rc_offset"]) + .5)
    native = np.linalg.solve(matrix, (xy - origin).T).T
    inside = ((native >= -.5) & (native < np.array(shape) - .5)).all(axis=1)
    h, w = shape
    corners = (np.array([[0, 0], [h, 0], [h, w], [0, w]]) - .5) @ matrix.T + origin
    distance = np.full(len(xy), np.inf)
    for start, stop in zip(corners, np.roll(corners, -1, axis=0)):
        v = stop - start
        t = np.clip((xy - start) @ v / (v @ v), 0., 1.)
        distance = np.minimum(distance, np.linalg.norm(xy - start - t[:, None] * v, axis=1))
    return native, inside, distance


def load_wells(workbook, mapping):
    with ZipFile(mapping) as archive:
        metadata = json.loads(archive.read("summary.json"))
        registration = json.loads(archive.read("RUN_4/registration.json"))
        table = list(csv.DictReader(io.StringIO(archive.read("RUN_4/workbook_matches.csv").decode("utf-8-sig"))))
    if not registration["accepted"] or sha256_file(workbook) != metadata["workbook_sha256"]:
        raise ValueError("An accepted registration and its original workbook are required")
    shape = next(r["shape"] for r in metadata["runs"] if r["run"] == "RUN_4")
    data, _ = load_munich_hydraulic_conductivity_measurements(workbook)
    xy = data.coordinates_xy_m
    native, inside, distance = geometry(xy, registration, metadata["parent_affine"], shape)
    logs = np.log10(hydraulic_conductivity_to_intrinsic_permeability(
        data.hydraulic_conductivity_m_s, permeability_convention="historical-training"))
    expected = {int(r["excel_row"]): r for r in table if r["eligible_positive_q_unconfined"].lower() == "true"}
    if set(data.excel_row[inside]) != expected.keys():
        raise ValueError("Interior workbook rows differ from the historical registration")
    for row, rc, value in zip(data.excel_row[inside], native[inside], logs[inside]):
        ref = expected[row]
        np.testing.assert_allclose(rc, [float(ref["fractional_row"]), float(ref["fractional_column"])], atol=1e-6, rtol=0)
        np.testing.assert_allclose(value, float(ref["workbook_log10_permeability_m2"]), atol=1e-10, rtol=0)
    keep = inside | (distance <= HALO_M)
    if inside.sum() != 55 or keep.sum() != 68 or len(np.unique(xy[keep], axis=0)) != 68:
        raise ValueError("Expected 55 unique interior sites and 13 distinct sites in the exterior band")
    return Wells(data.excel_row[keep], xy[keep], native[keep] * metadata["native_cell_m"],
                 logs[keep], inside[keep], distance[keep])


def splits(wells):
    """Choose folds using only interior coordinates; apply the same exclusions to both pools."""
    fold_ids = np.full(len(wells.row), -1)
    fold_ids[wells.inside] = balanced_block_folds(wells.local_m[wells.inside], size=BLOCK_M, folds=FOLDS, seed=SEED)
    for guard in GUARDS_M:
        for fold in range(FOLDS):
            test = fold_ids == fold
            allowed = buffered_training_mask(wells.local_m, ~test, test, block_size_m=BLOCK_M, buffer_m=guard)
            yield guard, fold + 1, test, allowed


def predict_fold(wells, train, test):
    pos, y = wells.local_m[train], wells.logs[train]
    fit = fit_wells(pos, y, kernel="gaussian", require_spatial=True)
    exact = exact_law(fit.mean, fit.sd, asdict(fit.covariance))
    residual, selection = fit_residual_law(pos, y, exact, fit.diagnostics)
    laws = {"exact": exact, "residual": residual}
    predictions = {}
    for model, law in laws.items():
        mu, var = law.predict_readings(wells.local_m[test], pos, y)
        if not (np.isfinite(mu).all() and np.isfinite(var).all()):
            raise ValueError("Nonfinite prediction at a held-out borehole")
        predictions[model] = (mu, np.sqrt(var))
    diagnostics = dict(laws={model: law.metadata() for model, law in laws.items()},
                       exact_selection=fit.diagnostics, residual_selection=selection)
    return predictions, diagnostics


def score(rows):
    y = np.array([r["observed_log10_m2"] for r in rows])
    mu = np.array([r["predicted_log10_m2"] for r in rows])
    sd = np.array([r["reading_sd_log10"] for r in rows])
    error = mu - y
    half_range = Z90 * sd
    baseline = np.array([r["training_mean_log10_m2"] for r in rows])
    return dict(n=len(y), rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
                mean_error=float(error.mean()), covered90=int(np.sum(abs(error) <= half_range)),
                mean_width90=float(2 * half_range.mean()), training_mean_rmse=float(np.sqrt(np.mean((baseline-y)**2))))


def summarize(rows):
    output = []
    for guard in GUARDS_M:
        for model in ("exact", "residual"):
            for pool in ("interior", "plus_exterior"):
                subset = [r for r in rows if (r["guard_m"], r["model"], r["pool"]) == (guard, model, pool)]
                groups = {"all": subset, "within_1km_of_edge": [r for r in subset if r["edge_m"] <= HALO_M],
                          "farther_from_edge": [r for r in subset if r["edge_m"] > HALO_M]}
                for fold in range(1, FOLDS+1):
                    groups[f"fold_{fold}"] = [r for r in subset if r["fold"] == fold]
                for group, group_rows in groups.items():
                    if group_rows:
                        output.append(dict(guard_m=guard, model=model, pool=pool, group=group, **score(group_rows)))
    return output


def evaluate(wells):
    rows, fits = [], []
    block = block_coordinates(wells.local_m, BLOCK_M)
    for guard, fold, test, allowed in splits(wells):
        for pool in ("interior", "plus_exterior"):
            train = allowed & wells.inside if pool == "interior" else allowed
            predictions, metadata = predict_fold(wells, train, test)
            fits.append(dict(guard_m=guard, fold=fold, pool=pool,
                             train_excel_rows=wells.row[train].tolist(), test_excel_rows=wells.row[test].tolist(),
                             **metadata))
            for model, (mu, sd) in predictions.items():
                for j, i in enumerate(np.flatnonzero(test)):
                    rows.append(dict(guard_m=guard, fold=fold, pool=pool, model=model,
                                     excel_row=int(wells.row[i]), block_row=int(block[i, 0]), block_col=int(block[i, 1]),
                                     edge_m=wells.edge_m[i], n_train_interior=int(np.sum(train & wells.inside)),
                                     n_train_exterior=int(np.sum(train & ~wells.inside)),
                                     observed_log10_m2=wells.logs[i], predicted_log10_m2=mu[j], reading_sd_log10=sd[j],
                                     training_mean_log10_m2=metadata["laws"][model]["mean"]))
            print(f"Guard {guard} m, fold {fold}, {pool}: {train.sum()} training, {test.sum()} held out", flush=True)
    return rows, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=Path("run_output/workbook_boreholes/all_runs/workbook_mapping.zip"))
    parser.add_argument("--out", type=Path, default=Path("run_output/run4_buffer_holdout"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory for this comparison")
    wells = load_wells(args.workbook, args.mapping)
    with threadpool_limits(limits=1, user_api="blas"):
        rows, fits = evaluate(wells)
    scores = summarize(rows)
    locations = [dict(excel_row=int(wells.row[i]), easting_m=wells.xy[i, 0], northing_m=wells.xy[i, 1],
                      local_row_m=wells.local_m[i, 0], local_col_m=wells.local_m[i, 1],
                      interior=bool(wells.inside[i]), edge_m=wells.edge_m[i], observed_log10_m2=wells.logs[i])
                 for i in range(len(wells.row))]
    settings = dict(run="RUN_4", workbook_sha256=sha256_file(args.workbook), mapping_sha256=sha256_file(args.mapping),
                    seed=SEED, n_folds=FOLDS, block_m=BLOCK_M, exterior_band_m=HALO_M, guard_m=list(GUARDS_M),
                    kernel="gaussian", prediction_at="continuous workbook positions in registered native axes",
                    score_target="held-out workbook log10 intrinsic permeability in m2",
                    coverage_target="Gaussian 90% interval for a new borehole reading, including fitted residual",
                    fits=fits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for filename, records in (("predictions.csv", rows), ("scores.csv", scores), ("wells.csv", locations)):
            write_table(stage/filename, list(records[0]), records)
        (stage/"fits.json").write_text(json.dumps(settings, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(args.out)


if __name__ == "__main__":
    main()
