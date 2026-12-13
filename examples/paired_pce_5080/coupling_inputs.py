"""Read the cached conditional 5080 design without solver files or model dependencies."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .error_model import weights_for

DIM = 10
ROI = (80, 64)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axis_design(modes, step):
    """First the center, then positive and negative offsets in each selected direction."""
    eye = np.eye(DIM)[np.array(modes)-1]*step
    return np.vstack([np.zeros(DIM), np.stack([eye, -eye], axis=1).reshape(-1, DIM)])


def load_samples(root):
    """Validate the schema and split before using any ensemble weights."""
    p = json.loads((root/"coupling.json").read_text(encoding="utf-8"))
    if (p["schema"] != 1 or p["roi_rc"] != list(ROI) or p["shape_rc"] != [576, 544]
            or p["pumps_rc"] != [[278, 272], [298, 272]] or p["cell_m"] != 5
            or p["years"] != 27.5):
        raise ValueError("Incompatible package or two-pump geometry")
    path = root/"samples.npz"
    if sha(path) != p["samples_sha256"]:
        raise ValueError("Changed samples.npz")
    with np.load(path, allow_pickle=False) as data:
        samples = {k: v for k, v in data.items()}
    modes = p["modes"]
    if not all(type(v) is int for v in [p["draws"], p["validation"], p["seed"], *modes]):
        raise ValueError("Invalid sample counts, seed or KL modes")
    x = samples["coordinates"]
    nfit = 1+2*len(modes)
    npair = nfit+p["validation"]
    n = npair+p["draws"]
    if (p["validation"] < 2 or p["draws"] < 2 or len(p["tasks"]) != npair
            or not modes or not 0 < p["step"] < np.inf or len(set(modes)) != len(modes)
            or not set(modes) <= set(range(1, DIM+1)) or x.shape != (n, DIM)
            or not np.array_equal(x[:nfit], axis_design(modes, p["step"]))
            or len(np.unique(x, axis=0)) != n or not all(np.isfinite(v).all() for v in samples.values())
            or samples["lgcnn_C"].shape != (n, *ROI)
            or samples["permeability_m2"].shape != (n, *ROI) or samples["permeability_m2"].min() <= 0):
        raise ValueError("Invalid or overlapping coupling design")
    weights_for(samples["validation_weights"], p["validation"])
    weights_for(samples["ensemble_weights"], p["draws"])
    seen = set()
    for i, t in enumerate(p["tasks"]):
        if (t["field"] != f"fields/{i}.npy" or "reuse" in t or t["scenario"] != "coupling"
                or t["draw"] != i or t["role"] != ("fit" if i < nfit else "validation")
                or t["sha256"] in seen):
            raise ValueError(f"Incorrect task identity or repeated input at {i}")
        seen.add(t["sha256"])
    return p, samples
