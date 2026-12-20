"""Render the validated borehole scores and native temperature variance of an orientation experiment."""

from __future__ import annotations

import argparse
import json
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .study_dashboard import digest


def render(folder):
    folder = Path(folder)
    ledger = json.loads((folder / "result.json").read_text(encoding="utf8"))
    for name, expected in ledger["sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Result product differs from the run ledger: {name}")
    plan = json.loads((folder / "plan.json").read_text(encoding="utf8"))
    scores = json.loads((folder / "validation.json").read_text(encoding="utf8"))
    names = ["isotropic", "aligned", "transverse"]
    maps, metrics = {}, {}
    for name in names:
        meta = json.loads((folder / name / "metrics.json").read_text(encoding="utf8"))
        field = folder / name / "temperature.npz"
        if digest(field) != meta["files"]["temperature.npz"]:
            raise ValueError(f"Temperature map differs from the run ledger: {name}")
        with np.load(field, allow_pickle=False) as arrays:
            maps[name] = arrays["variance_C2"]
        metrics[name] = meta["metrics"]

    fig = Figure(figsize=(10.5, 3.7), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    limit = max(max(float(m.max()) for m in maps.values()), 1e-15)
    for ax, name in zip(axes, names, strict=False):
        im = ax.imshow(maps[name], cmap="magma", vmin=0.0, vmax=limit, interpolation="nearest")
        r0, r1, c0, c1 = metrics[name]["roi"]
        ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, edgecolor="#56dcca", linestyle="--"))
        ax.set(title=name.capitalize(), xlabel="Output column")
    axes[0].set_ylabel("Output row")
    fig.colorbar(im, ax=list(axes), label="Cellwise variance (°C²)", shrink=0.77)
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=135)
    png = b64encode(stream.getvalue()).decode("ascii")
    table = []
    for name in names:
        w, t = scores[name], metrics[name]
        table.append(
            f"<tr><th>{name.capitalize()}</th><td>{w['rmse_log10']:.4g}</td>"
            f"<td>{w['reliability']['0.95']:.1%}</td><td>{w['mean_crps_log10']:.4g}</td>"
            f"<td>{t['crop_mean_cell_variance_C2']:.5g}</td>"
            f"<td>{t['roi_mean_cell_variance_C2']:.5g}</td><td>{t['variance_of_roi_mean_C2']:.5g}</td></tr>"
        )
    n = scores["aligned"]["n_points"]
    draws = metrics["aligned"]["draws"]
    aligned = plan["scenarios"]["aligned"]
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Permeability covariance orientation</title><style>
body{{max-width:68rem;margin:auto;padding:2rem;font:1rem/1.5 system-ui;color:#19323d}}
h1,h2{{line-height:1.2}}img{{width:100%;height:auto}}th,td{{text-align:right;padding:.5rem;border-bottom:1px solid #d3dce0}}
th:first-child{{text-align:left}}table{{border-collapse:collapse}}section{{overflow-x:auto}}</style><main>
<h1>How does the assumed permeability orientation affect prediction?</h1>
<p>{escape(plan["reference_id"])} · {escape(plan["case"])} · {n} exact point readings ({escape(plan["readings_source"])}).</p>
<p>The long axis follows an assumed angle of {plan["flow_axis_deg"]:g}° from increasing columns toward increasing rows.
The anisotropic correlation lengths are {aligned["ell_col_m"]:.1f} and {aligned["ell_row_m"]:.1f} m. The isotropic length is
{plan["scenarios"]["isotropic"]["ell_col_m"]:.1f} m. All scenarios share the same pointwise prior log mean and variance.</p>
<h2>Spatial holdout and temperature results</h2><section><table><thead><tr><th>Scenario</th><th>Well RMSE (log10)</th>
<th>95% interval coverage</th><th>Well CRPS (log10)</th><th>Crop mean cell variance (°C²)</th>
<th>Region mean cell variance (°C²)</th><th>Variance of region mean (°C²)</th></tr></thead><tbody>
{"".join(table)}</tbody></table></section>
<p>Each well was withheld once using {len(plan["folds"])} spatial folds of {plan["block_size_m"]:g} m blocks with a
{plan["buffer_m"]:g} m training buffer. Lower RMSE and CRPS are better. Coverage is the fraction inside the predicted interval.</p>
<h2>Temperature uncertainty</h2><img alt="Three native output variance maps with a common scale and selected region" src="data:image/png;base64,{png}">
<p>The maps use {draws} paired conditional draws per scenario after conditioning on all {n} readings.
The dashed outline marks the selected output region. Variance at each cell and variance of the regional average use the sample variance across draws.
The results are conditional on the specified flow axis, input law and frozen LGCNN.</p></main></html>"""
    target = folder / "orientation_report.html"
    with NamedTemporaryFile(dir=folder, mode="w", encoding="utf8", delete=False, suffix=".tmp") as stream:
        temporary = Path(stream.name)
        stream.write(page)
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    print(render(parser.parse_args(argv).result_dir))


if __name__ == "__main__":
    main()
