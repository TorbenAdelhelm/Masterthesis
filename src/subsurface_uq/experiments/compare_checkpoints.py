"""Compare the 5082 and 5080 LGCNNs on one permeability field and operating grid."""
import argparse
import csv
import json
from pathlib import Path, PureWindowsPath
import tempfile

import numpy as np

from ..io import sha256_file
from ..surrogates.frozen_temperature import load_frozen_temperature_model
from ..surrogates.release25_runtime import PreparedLGCNNScenario
from ..validation.temperature import (compare_temperature_fields, load_prepared_temperature_label,
                                      prepared_run_tensor_path)
from .reference_selection import reference_name


CONFIGS = {"realK": "frozen_temperature.by_reference.auto.example.yaml",
           "randomK": "frozen_temperature.random_k.by_reference.yaml"}
RELEASES = {"realK": "5082", "randomK": "5080"}


def field_stack(path):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.ndim == 2:
        return data[None]
    if data.ndim != 3 or len(data) == 0:
        raise ValueError(f"{path} must have shape [H,W] or [N,H,W]")
    return data


def crop_origin(outer, inner):
    if len(outer) != 2 or len(inner) != 2 or any(b > a for a, b in zip(outer, inner)):
        raise ValueError(f"Invalid native-grid crop from {outer} to {inner}")
    return tuple((a - b) // 2 for a, b in zip(outer, inner))


def paired_scores(predictions, origins, native_shape, label=None):
    arrays = dict(predictions)
    starts = dict(origins)
    if label is not None:
        arrays["label"] = label
        starts["label"] = crop_origin(native_shape, label.shape)
    top = tuple(max(s[i] for s in starts.values()) for i in (0, 1))
    end = tuple(min(starts[k][i] + a.shape[i] for k, a in arrays.items()) for i in (0, 1))
    if any(a >= b for a, b in zip(top, end)):
        raise ValueError("The temperature footprints do not intersect")
    fields = {}
    for k, a in arrays.items():
        slices = tuple(slice(t - s, e - s) for t, e, s in zip(top, end, starts[k]))
        fields[k] = a[slices]
    # Keep the original LGCNN pair as the primary distance in three-model runs.
    other = "randomK" if "randomK" in predictions else "ddunet5081"
    difference = compare_temperature_fields(fields[other], fields["realK"], alignment="strict")
    result = {"row_start": top[0], "column_start": top[1], "rows": end[0] - top[0],
              "columns": end[1] - top[1], "between_models_rms_C": difference.rmse}
    if "ddunet5081" in predictions and "randomK" in predictions:
        for key in ("realK", "randomK"):
            result[key + "_vs_ddunet5081_rms_C"] = compare_temperature_fields(
                fields[key], fields["ddunet5081"], alignment="strict").rmse
    for key in predictions:
        result[key + "_min_C"] = float(fields[key].min())
        result[key + "_max_C"] = float(fields[key].max())
    if label is not None:
        target = fields.pop("label")
        for key, pred in fields.items():
            score = compare_temperature_fields(pred, target, alignment="strict")
            result[key + "_rmse_C"] = score.rmse
            result[key + "_mae_C"] = score.mae
    return result


def permeability_support(field, bounds):
    result = {"permeability_min_m2": float(field.min()), "permeability_max_m2": float(field.max())}
    for key, (low, high) in bounds.items():
        result[key + "_fraction_k_below_stage1_min"] = float(np.mean(field < low))
        result[key + "_fraction_k_above_stage1_max"] = float(np.mean(field > high))
    return result


def compare(args, stage):
    root, run = args.root.resolve(), reference_name(args.run)
    prepared = {"synthetic": root / "data/synthetic_release/prepared_temperature",
                "5064": root / "data/ddunet5081" / run / "prepared_pki",
                "historical": root / "data/reference_cases" / run / "prepared_pki"}[args.scenario]
    label = None
    provenance = {}
    if args.fields:
        fields = field_stack(args.fields)
        provenance["fields_sha256"] = sha256_file(args.fields)
        if args.labels:
            label = field_stack(args.labels)
            if len(label) != len(fields):
                raise ValueError("Supply one matching temperature label for each generated field")
            provenance["labels_sha256"] = sha256_file(args.labels)
    elif args.labels:
        raise ValueError("--labels must be paired with --fields")
    elif args.scenario != "historical":
        scenario = PreparedLGCNNScenario.from_prepared_pki(prepared, run)
        fields = scenario.original_permeability.numpy()[None]
        label = load_prepared_temperature_label(prepared, run)[None]
        provenance["labels_sha256"] = sha256_file(prepared_run_tensor_path(prepared, "Labels", run))
        provenance["fields_sha256"] = sha256_file(prepared_run_tensor_path(prepared, "Inputs", run))
    else:
        k = root / "data/reference_cases" / run / f"{run}.reference.npy"
        baseline = root / "run_output/run_recovery" / run / "baseline"
        metadata = json.loads((baseline / "manifest.json").read_text())
        target = baseline / "label_C.npy"
        provenance = {"fields_sha256": sha256_file(k), "labels_sha256": sha256_file(target)}
        if (provenance["fields_sha256"] != metadata["reference_sha256"] or
                provenance["labels_sha256"] != metadata["outputs_sha256"]["label_C.npy"]):
            raise ValueError("Historical permeability or PFLOTRAN target differs from the verified baseline")
        hashes = {PureWindowsPath(p).name: v for p, v in metadata["model"]["files_sha256"].items()
                  if PureWindowsPath(p).parent.name in {"prepared_pki", "Inputs"}}
        for path in (prepared / "info.yaml", prepared_run_tensor_path(prepared, "Inputs", run)):
            if sha256_file(path) != hashes.get(path.name):
                raise ValueError("Historical operating conditions differ from the verified baseline")
        fields, label = field_stack(k), field_stack(target)

    indices = args.indices if args.indices is not None else range(len(fields))
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(fields) for i in indices):
        raise ValueError("Field indices must be distinct and within the supplied stack")
    manifest = {"scenario": args.scenario, "run": run, "fields": str(args.fields or "published input"),
                "labels": str(args.labels or ("published PFLOTRAN" if label is not None else "unavailable")),
                "indices": list(indices), "models": {}, **provenance}
    # Step 1 predicts in its training data's component convention. Both input
    # grids have the same row direction, represented by X in 5082 and Y in 5080.
    origins, bounds = {}, {}
    manifest["darus_releases"] = RELEASES
    manifest["primary_pair"] = "-".join(RELEASES.values())
    for key, config in CONFIGS.items():
        model = load_frozen_temperature_model(root / "configs" / config, asset_root=root,
                                              reference_id=run, prepared_pki_dir=prepared,
                                              torch_threads=args.threads)
        manifest["models"][key] = model.metadata
        use_y_for_rows = model.metadata["release25"]["random_k"]
        if use_y_for_rows != (key == "randomK"):
            raise ValueError(f"Step 1 velocity axes do not match DaRUS-{RELEASES[key]}")
        manifest["models"][key]["velocity_order_row_column"] = ["Y", "X"] if use_y_for_rows else ["X", "Y"]
        bounds[key] = model.normalization_bounds["cnn1"]
        manifest["models"][key]["stage1_permeability_bounds_m2"] = bounds[key]
        for i in indices:
            print(f"{run} DaRUS-{RELEASES[key]} {key} field {i}", flush=True)
            temperature = model.predict_temperature(fields[i])
            velocity_shape = model.surrogate.adapter.last_velocity_shape
            first = crop_origin(model.input_shape, velocity_shape)
            second = crop_origin(velocity_shape, temperature.shape)
            origins[key] = tuple(a + b for a, b in zip(first, second))
            np.save(stage / f"{key}_{i}_C.npy", temperature)
        manifest["models"][key]["temperature_origin_rc"] = origins[key]
        del model
    rows = []
    for i in indices:
        outputs = {key: np.load(stage / f"{key}_{i}_C.npy") for key in CONFIGS}
        row = paired_scores(outputs, origins, fields.shape[1:], None if label is None else label[i])
        row["primary_pair"] = manifest["primary_pair"]
        rows.append({"field_index": i, **row, **permeability_support(fields[i], bounds)})
    with (stage / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--scenario", choices=["historical", "synthetic", "5064"], required=True)
    parser.add_argument("--pair", choices=["5082-5080"], default="5082-5080",
                        help="LGCNN comparison of the real and synthetic permeability checkpoints")
    parser.add_argument("--run", required=True)
    parser.add_argument("--fields", type=Path, help="Positive native permeability in m², [H,W] or [N,H,W]")
    parser.add_argument("--labels", type=Path, help="Matching physical temperatures in °C, same index order")
    parser.add_argument("--indices", nargs="+", type=int, help="Subset of zero-based field indices")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="New directory for maps, scores and provenance")
    args = parser.parse_args()
    destination = args.out.resolve()
    if destination.exists():
        parser.error(f"{destination} already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "comparison"
        stage.mkdir()
        compare(args, stage)
        stage.rename(destination)


if __name__ == "__main__":
    main()
