"""Scientific figures and portable report for output-law and tail benchmarks."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
from scipy.stats import norm


def render_report(folder, result, benchmark):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    figures = folder / "figures"
    arrays = np.load(folder / "numerical_results.npz")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#454C53",
            "axes.labelcolor": "#52616B",
            "axes.titlecolor": "#454C53",
            "savefig.dpi": 190,
        }
    )
    r0, r1, c0, c1 = result["region"]
    s = result["cell_size_m"] / 1000
    extent = [c0 * s, c1 * s, r0 * s, r1 * s]

    def save(fig, name):
        fig.savefig(figures / f"{name}.png", bbox_inches="tight", facecolor="white")
        fig.savefig(figures / f"{name}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(9, 5.3), layout="constrained")
    maps = [arrays["native_example_C"], arrays["projected_example_C"], *arrays["gaussian_examples_C"][:2]]
    lo = min(float(a.min()) for a in maps)
    hi = max(float(a.max()) for a in maps)
    for ax, a, title in zip(
        axes,
        maps,
        ["Held-out LGCNN field", f"Projection ({result['rank']} modes)", "Gaussian draw 1", "Gaussian draw 2"],
        strict=False,
    ):
        im = ax.imshow(a, origin="lower", extent=extent, cmap="coolwarm", vmin=lo, vmax=hi, aspect="equal")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Output x [km]")
    axes[0].set_ylabel("Output y [km]")
    fig.colorbar(im, ax=axes, shrink=0.78, label="Temperature [°C]")
    save(fig, "compact_fields")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, key, title, label in zip(
        axes,
        ["mean_temperature_C", "maximum_temperature_C", "affected_area_km2"],
        ["Regional mean", "Regional maximum", "Thermally affected area"],
        ["Temperature [°C]", "Temperature [°C]", "Area [km²]"],
        strict=False,
    ):
        a, b = arrays["test_" + key], arrays["gaussian_" + key]
        lo = min(a.min(), b.min())
        hi = max(a.max(), b.max())
        bins = np.linspace(lo, hi, 24)
        ax.hist(b, bins=bins, density=True, color="#D95F59", alpha=0.45, label=f"Gaussian ({len(b):,} draws)")
        ax.hist(
            a,
            bins=bins,
            density=True,
            histtype="step",
            color="#00519E",
            linewidth=1.8,
            label=f"LGCNN test ({len(a)} fields)",
        )
        if key == "maximum_temperature_C":
            ax.hist(
                arrays["projected_" + key],
                bins=bins,
                density=True,
                histtype="step",
                color="#68747D",
                linewidth=1.1,
                linestyle="--",
                label="Projected LGCNN test",
            )
            ax.legend(frameon=False, fontsize=9.0)
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=9.0)
    axes[2].text(0.97, 0.95, f"T > {result['threshold_C']:g} °C", ha="right", va="top", transform=axes[2].transAxes)
    save(fig, "regional_distributions")

    fig = plt.figure(figsize=(10, 3.8), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[0.7, 0.7, 1.5])
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    for ax, key, title in zip(
        axes[:2],
        ["test_exceedance_probability", "gaussian_exceedance_probability"],
        ["Held-out LGCNN", "Gaussian model"],
        strict=False,
    ):
        a = arrays[key]
        im = ax.imshow(a, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=1, aspect="equal")
        if (
            arrays["gaussian_exceedance_probability"].max() >= 0.95
            and arrays["gaussian_exceedance_probability"].min() < 0.95
        ):
            ax.contour(
                arrays["gaussian_exceedance_probability"],
                levels=[0.95],
                origin="lower",
                extent=extent,
                colors="white",
                linewidths=0.7,
            )
        ax.set_title(title)
        ax.set_xlabel("Output x [km]")
    axes[0].set_ylabel("Output y [km]")
    fig.colorbar(im, ax=axes[:2], shrink=0.75, label=f"P(T > {result['threshold_C']:g} °C)")
    events = [v for v in result["excursion_sets"] if not v["empty_set"]]
    events = sorted(events, key=lambda v: v["area_km2"])
    if events:
        x = np.asarray([v["area_km2"] for v in events])
        y = np.asarray([v["test_probability"] for v in events])
        ci = np.asarray([v["test_ci95"] for v in events])
        axes[2].errorbar(
            x,
            y,
            yerr=np.maximum(0, np.vstack([y - ci[:, 0], ci[:, 1] - y])),
            fmt="o-",
            color="#00519E",
            capsize=2,
            label="Held-out fields + 95% interval",
            markersize=3,
        )
        axes[2].plot(
            x, [v["gaussian_probability"] for v in events], "s--", color="#D56824", label="Gaussian model", markersize=3
        )
        axes[2].set_xscale("log")
    else:
        axes[2].text(0.5, 0.5, "No nonempty candidate regions", ha="center", transform=axes[2].transAxes)
    axes[2].axhline(0.95, color="#8C9298", linestyle=":", linewidth=1)
    axes[2].set(
        xlabel="Area of the candidate region [km²]",
        ylabel="P(every cell exceeds threshold)",
        ylim=(-0.03, 1.04),
        title="Joint spatial probability",
    )
    axes[2].legend(frameon=False, fontsize=8.1, loc="lower left")
    save(fig, "spatial_probability")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    row = next(v for v in benchmark["rows"] if v["target_probability"] == 0.001 and v["budget"] == 1024)
    mu = benchmark["temperature_interpretation"]["mean_C"]
    sd = benchmark["temperature_interpretation"]["sd_C"]
    limit = row["standardized_threshold"]
    z = np.linspace(-3.5, limit + 3.5, 500)
    temp = mu + sd * z
    base = norm.pdf(z) / sd
    proposal = (0.1 * norm.pdf(z) + 0.9 * norm.pdf(z - limit)) / sd
    axes[0].plot(temp, base, color="#00519E", label="Original Gaussian law")
    axes[0].plot(temp, proposal, color="#D56824", label="Defensive shifted proposal")
    axes[0].fill_between(temp, 0, proposal, where=z > limit, color="#D56824", alpha=0.22)
    axes[0].axvline(mu + sd * limit, color="#454C53", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Regional mean temperature [°C]", ylabel="Density", title="More samples reach the event")
    axes[0].legend(frameon=False, fontsize=8.4)
    a = np.asarray(row["direct_estimates"]) / 0.001
    b = np.asarray(row["importance_estimates"]) / 0.001
    violin = axes[1].violinplot([a, b], positions=[0, 1], showmedians=True, showextrema=False)
    for body, color in zip(violin["bodies"], ["#00519E", "#D56824"], strict=False):
        body.set_facecolor(color)
        body.set_alpha(0.28)
    jitter = np.random.default_rng(13)
    for j, values, color in [(0, a, "#00519E"), (1, b, "#D56824")]:
        axes[1].scatter(j + jitter.uniform(-0.14, 0.14, len(values)), values, s=6, alpha=0.45, color=color)
    axes[1].axhline(1, color="#454C53", linestyle="--", linewidth=1)
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["Direct MC", "Importance sampling"],
        ylabel="Estimate / exact probability",
        title="200 independent repetitions",
    )
    axes[1].text(
        0.03,
        0.96,
        f"{row['direct_zero_fraction']:.0%} of direct estimates are zero\n1,024 evaluations per repetition",
        transform=axes[1].transAxes,
        va="top",
        fontsize=9,
    )
    save(fig, "rare_event_sampling")

    fig, ax = plt.subplots(figsize=(6.6, 3.9), layout="constrained")
    ax.plot(
        [v["rank"] for v in result["reconstruction_checks"]],
        [v["mean_temperature_C_relative_rmse"] for v in result["reconstruction_checks"]],
        "o-",
        label="Regional mean",
    )
    ax.plot(
        [v["rank"] for v in result["reconstruction_checks"]],
        [v["affected_area_km2_relative_rmse"] for v in result["reconstruction_checks"]],
        "s-",
        label="Affected area",
    )
    ax.axhline(0.1, color="#454C53", linestyle="--", linewidth=1, label="Selection tolerance")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Retained output modes",
        ylabel="Validation RMSE / native QoI SD",
        title="Rank selected before final testing",
    )
    ax.legend(frameon=False)
    save(fig, "rank_selection")

    text = [
        f"<h1>Compact output fields and rare-event sampling</h1><p>{html.escape(str(result['reference_id']))}, {html.escape(result['case'])}. Native region {result['region']}. "
        f"Threshold {result['threshold_C']} °C. Split: {len(result['fit_ids'])} fit / {len(result['validation_ids'])} validation / {len(result['test_ids'])} test. "
        f"Rank {result['rank']}; retained training variance {result['retained_training_variance']:.2%}. Zero LGCNN evaluations.</p>",
        "<p><strong>Scope:</strong> The Gaussian law is an evaluated approximation. Its synthetic draws are not new independent LGCNN fields. "
        "The rare-event figure has an exact Gaussian reference and does not establish LGCNN tail accuracy.</p>",
    ]
    for name, caption in [
        (
            "compact_fields",
            "Raw temperature, shared blue–red scale. Projection uses the same held-out field. Gaussian draws are independent new approximate fields.",
        ),
        (
            "regional_distributions",
            "Held-out distributions compared with the fitted Gaussian-field law. Both field-reconstruction error and Gaussian distribution error matter.",
        ),
        (
            "spatial_probability",
            "Candidate regions are defined from training data. A white boundary is drawn only if a nonempty fitted pointwise ≥95% region exists. Right: joint probabilities for nested fitted-probability regions, with a logarithmic area axis. Intervals are individual Wilson intervals across independent held-out fields.",
        ),
        (
            "rare_event_sampling",
            "Exact fitted-Gaussian regional-mean event with probability 0.001. Importance weights retain the target probability despite the changed sampling law. Neither curve validates unobserved LGCNN tails.",
        ),
        (
            "rank_selection",
            "Validation reconstruction tolerance: RMSE ≤10% of native validation QoI SD for both mean temperature and affected area. This does not certify a Gaussian coefficient law.",
        ),
    ]:
        text.append(f'<figure><img src="figures/{name}.png"><figcaption>{caption}</figcaption></figure>')
    text.append(
        '<h2>Numerical results</h2><ul><li><a href="results.json">Definitions, metrics and held-out split</a></li><li><a href="qoi_metrics.csv">QoI comparison</a></li><li><a href="rare_event_benchmark.json">Independent tail-estimator repetitions</a></li><li><a href="gaussian_output_model.npz">Compact fitted field model</a></li><li><a href="numerical_results.npz">Numerical figure data</a></li></ul>'
    )
    text.append(
        "<h2>Limitations</h2><ul>" + "".join("<li>" + html.escape(v) + "</li>" for v in result["limitations"]) + "</ul>"
    )
    text.append(
        f"<p>Fraction below the declared background: held-out fields {result['test_below_background_fraction']:.3%}, Gaussian model {result['gaussian_below_background_fraction']:.3%}. No clipping.</p>"
    )
    text.append(
        '<p>Methods: <a href="https://arxiv.org/abs/1612.04101">Bolin &amp; Lindgren, excursion sets</a>; <a href="https://artowen.su.domains/mc/Ch-var-is.pdf">Owen, importance sampling</a>; <a href="https://doi.org/10.1080/00401706.1995.10484303">Hesterberg, defensive mixtures</a>. Gaussian directional weights follow the exact Gaussian likelihood ratio; the defensive component retains full support.</p>'
    )
    (folder / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Output-law benchmark</title><style>body{font:16px Arial;color:#454c53;max-width:1100px;margin:36px auto;padding:0 24px;line-height:1.5}img{max-width:100%}figure{margin:40px 0}figcaption{color:#52616b}a{color:#00519e}</style>'
        + "".join(text),
        encoding="utf8",
    )
