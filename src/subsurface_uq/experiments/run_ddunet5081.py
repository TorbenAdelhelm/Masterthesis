"""Export the two network-ready DDU-Net tensors and predict temperature for each permeability field."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .compare_checkpoints import field_stack
from .reference_selection import reference_name
from ..io import sha256_file
from ..surrogates.ddunet5081 import K, I, STAGE3
from ..surrogates.frozen_temperature import load_frozen_temperature_model
from ..surrogates.release25_runtime import PreparedLGCNNScenario
from ..validation.temperature import (compare_temperature_fields, load_prepared_temperature_label,
                                      prepared_run_tensor_path)


def export_field(model, field, folder, label=None):
    adapter = model.surrogate.adapter.adapter
    def save_input(stage):
        def hook(network, inputs):
            tensor = inputs[0][0].detach().cpu().contiguous()
            torch.save(tensor, folder / f"{stage}_input.pt")
        return hook
    first = adapter.cnn1.model.register_forward_pre_hook(save_input("step1"))
    third = adapter.cnn2.model.register_forward_pre_hook(save_input("step3"))
    try:
        with torch.inference_mode():
            temperature = model.predict_temperature(field)
    finally:
        first.remove()
        third.remove()
    np.save(folder / "temperature_C.npy", temperature)
    np.save(folder / "permeability_m2.npy", field)
    summary = {"shape": list(temperature.shape), "min_C": float(temperature.min()),
               "max_C": float(temperature.max()), "mean_C": float(temperature.mean()),
               "input_ranges": model.normalization_diagnostics(field)}
    if label is not None:
        score = compare_temperature_fields(temperature, label, alignment="strict")
        summary.update(rmse_C=score.rmse, mae_C=score.mae)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/frozen_temperature.ddunet5081.yaml"))
    parser.add_argument("--run", default="RUN_112")
    parser.add_argument("--fields", type=Path, help="Positive native permeability in m², [H,W] or [N,H,W]")
    parser.add_argument("--indices", type=int, nargs="+", help="Zero-based indices in the permeability stack")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    root, run = args.root.resolve(), reference_name(args.run)
    out = args.out.resolve()
    if out.exists():
        parser.error(f"{out} already exists")
    model = load_frozen_temperature_model(root / args.config, asset_root=root, reference_id=run,
                                          torch_threads=args.threads)
    if model.metadata["kind"] != "darus_5081_ddunet_stages_1_3":
        parser.error("Choose a 5081 DDU-Net configuration")
    source = Path(model.metadata["paths"]["prepared_pki_dir"])
    if args.fields:
        fields = field_stack(args.fields)
        label = None
    else:
        scenario = PreparedLGCNNScenario.from_prepared_pki(source, run)
        fields = scenario.original_permeability.numpy()[None]
        label = load_prepared_temperature_label(source, run)
    indices = args.indices if args.indices is not None else list(range(len(fields)))
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(fields) for i in indices):
        parser.error("Supply distinct, valid field indices")
    manifest = {"model": model.metadata, "run": run, "fields": str(args.fields or "original RUN input"),
                "input_sha256": sha256_file(args.fields or prepared_run_tensor_path(source, "Inputs", run)),
                "channel_order": {"step1": [K, I], "step3": list(STAGE3)},
                "labels": "matched PFLOTRAN" if label is not None else "unavailable for substituted fields",
                "cases": {}}
    if label is not None:
        manifest["labels_sha256"] = sha256_file(prepared_run_tensor_path(source, "Labels", run))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        for idx in indices:
            folder = stage / f"field_{idx}"
            folder.mkdir()
            print(f"Predicting {run}, field {idx}", flush=True)
            manifest["cases"][str(idx)] = export_field(model, fields[idx], folder, label)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(out)


if __name__ == "__main__":
    main()
