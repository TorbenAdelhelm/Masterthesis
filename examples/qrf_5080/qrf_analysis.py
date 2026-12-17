"""QRF on the LGCNN-5080 ensemble: scalar QoIs (realization CV) and cell-wise maps (realization holdout)."""
import csv, json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from subsurface_uq.statistics.quantile_forest import QuantileRegressionForest, score_quantiles, g_statistic

ORIGIN, (PR, PC) = 166, (278, 272)       # output origin; first pump in input cells
LEVELS = np.linspace(0, 1, 101); BG = 10.6; THR = BG + 1.0
RADII = (2, 7, 22)


SENS_TAUS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def _scores(forest, x, y):
    """Pinball loss over SENS_TAUS, squared error of the mean and 90 % width per row."""
    q = forest.predict_quantiles(x, np.concatenate([SENS_TAUS, [0.05, 0.95]]))
    qq, width = q[:, :len(SENS_TAUS)], q[:, -1] - q[:, -2]
    r = y[:, None] - qq
    pinball = np.mean(r * (SENS_TAUS - (r < 0)), axis=1)
    return pinball, (forest.predict_mean(x) - y) ** 2, width


def sensitivity_maps(P, qoi, folds, threads, rng, repeats=3, n_estimators=300):
    """Held-out permutation importance of each patch (8 x 8) and of 2 x 2 patch blocks (4 x 4).

    A forest on the 64 patch means alone is refitted per fold, so local features cannot
    absorb the effect of a patch. Permuting a column breaks its link to the target while
    keeping its marginal. Reported per patch: increase of the pinball loss (whole predictive
    distribution), increase of the squared error of the mean, and the mean change of the
    90 % interval width (positive: without this region the intervals widen, i.e. it is informative).
    """
    g = 8
    blocks = [[(2*a+i)*g + 2*b+j for i in range(2) for j in range(2)] for a in range(g//2) for b in range(g//2)]
    out = {}
    for name, y in qoi.items():
        acc = {k: np.zeros(g*g) for k in ("pinball", "mse", "width")}
        acc_b = {k: np.zeros(len(blocks)) for k in ("pinball", "mse", "width")}
        base_tot = dict(pinball=0.0, mse=0.0, width=0.0)
        n_te = 0
        for f in range(5):
            tr, te = folds != f, folds == f
            forest = QuantileRegressionForest(n_estimators=n_estimators, random_state=100+f, n_jobs=threads).fit(P[tr], y[tr])
            x, yt = P[te], y[te]
            b_pin, b_mse, b_w = _scores(forest, x, yt)
            base_tot["pinball"] += b_pin.sum(); base_tot["mse"] += b_mse.sum(); base_tot["width"] += b_w.sum(); n_te += len(yt)
            for groups, store in (([[j] for j in range(g*g)], acc), (blocks, acc_b)):
                # All permuted copies of all groups in one prediction call.
                stacked = []
                for cols in groups:
                    for _ in range(repeats):
                        xp = x.copy()
                        xp[:, cols] = x[rng.permutation(len(yt))][:, cols]
                        stacked.append(xp)
                pin, mse, w = _scores(forest, np.concatenate(stacked), np.tile(yt, len(groups)*repeats))
                shape = (len(groups), repeats, len(yt))
                store["pinball"] += (pin.reshape(shape) - b_pin).sum((1, 2)) / repeats
                store["mse"] += (mse.reshape(shape) - b_mse).sum((1, 2)) / repeats
                store["width"] += (w.reshape(shape) - b_w).sum((1, 2)) / repeats
        out[name] = dict(
            patch_grid=[g, g], block_grid=[g//2, g//2],
            baseline=dict((k, v / n_te) for k, v in base_tot.items()),
            pinball_increase=(acc["pinball"] / n_te).reshape(g, g).tolist(),
            mse_increase=(acc["mse"] / n_te).reshape(g, g).tolist(),
            width_change=(acc["width"] / n_te).reshape(g, g).tolist(),
            block_pinball_increase=(acc_b["pinball"] / n_te).reshape(g//2, g//2).tolist(),
            block_width_change=(acc_b["width"] / n_te).reshape(g//2, g//2).tolist())
        top = np.argsort(acc["pinball"])[::-1][:3]
        print(f"sensitivity {name}: top patches (row, col) {[(int(t//g), int(t%g)) for t in top]}", flush=True)
    return out


def analyze(out, threads=4, cells_per_train=150, n_estimators_cell=300):
    out = Path(out); ENS, OUT = out/"ensemble", out/"results"; OUT.mkdir(exist_ok=True)
    files = sorted(f for f in ENS.glob("[0-9]*.npz") if not f.name.endswith(".tmp.npz")); N = len(files)
    if N < 50:
        raise ValueError("at least 50 realizations are required")
    logk = np.stack([np.load(f)["log10k"] for f in files]); T = np.stack([np.load(f)["T"] for f in files])
    win = T[:, PR-8-ORIGIN:PR+72-ORIGIN, PC-32-ORIGIN:PC+32-ORIGIN]          # [N,80,64] physical cells
    print("N", N, "window", win.shape, flush=True)
    np.savez_compressed(OUT/"ensemble_summary.npz", win=win, logk_window=logk[:, PR-8:PR+72, PC-32:PC+32])

    # ---------- scalar QoIs ----------
    qoi = {"mean_T_C": win.mean((1, 2)), "max_T_C": win.max((1, 2)),
           "area_dT1K_m2": (win > THR).sum((1, 2)) * 25.0}
    def scalar_features(lk):
        g = 8; h, w = lk.shape[1] // g, lk.shape[2] // g
        patches = lk[:, :g*h, :g*w].reshape(len(lk), g, h, g, w).mean((2, 4)).reshape(len(lk), -1)
        local = [lk[:, PR, PC], lk[:, PR+20, PC], lk[:, PR-20:PR+40, PC-10:PC+10].mean((1, 2)),
                 lk[:, PR:PR+80, PC-3:PC+4].mean((1, 2)), lk[:, PR-80:PR, PC-3:PC+4].mean((1, 2))]
        names = [f"patch_{i//g}_{i%g}" for i in range(g*g)] + ["k_pump1", "k_pump2", "k_pump_area_300x100m",
                 "k_downstream_path_400m", "k_upstream_path_400m"]
        return np.column_stack([patches, *local]), names
    X, xnames = scalar_features(logk)
    folds = np.arange(N) % 5; rng = np.random.default_rng(5080); folds = folds[rng.permutation(N)]
    scalar = {}
    for name, y in qoi.items():
        q = np.empty((N, 201)); mean = np.empty(N); qb = np.empty((N, 201)); imp = []
        taus = None
        for f in range(5):
            tr, te = folds != f, folds == f
            forest = QuantileRegressionForest(random_state=f, n_jobs=threads).fit(X[tr], y[tr])
            s = score_quantiles(forest, X[te], y[te], levels=LEVELS); taus = s.taus
            q[te] = s.quantiles; mean[te] = forest.predict_mean(X[te])
            qb[te] = np.quantile(y[tr], taus, method="inverted_cdf")[None, :]
            imp.append(forest._forest.feature_importances_)
        def evaluate(qq):
            lo = np.searchsorted(taus, np.round((1-LEVELS)/2, 12)); hi = np.searchsorted(taus, np.round((1+LEVELS)/2, 12))
            inside = (y[:, None] > qq[:, lo]) & (y[:, None] <= qq[:, hi]); xi = inside.mean(0)
            r = y[:, None] - qq[:, 1:-1]; pin = np.mean(r * (taus[1:-1] - (r < 0)))
            return xi, dict(G=g_statistic(LEVELS, xi), coverage90=float(xi[90]), width90=float(np.mean(qq[:, hi[90]] - qq[:, lo[90]])),
                            pinball=float(pin))
        xi, m = evaluate(q); xib, mb = evaluate(qb)
        m.update(rmse=float(np.sqrt(np.mean((mean-y)**2))), sd=float(y.std(ddof=1)), r2=float(1-np.mean((mean-y)**2)/y.var()))
        lo, hi = np.searchsorted(taus, 0.05), np.searchsorted(taus, 0.95)
        scalar[name] = dict(qrf=m, baseline=mb, xi=xi.tolist(), xi_baseline=xib.tolist(), y=y.tolist(), mean=mean.tolist(),
                            lower=q[:, lo].tolist(), upper=q[:, hi].tolist(),
                            importance=dict(sorted(zip(xnames, np.mean(imp, 0).round(4).tolist()), key=lambda t: -t[1])[:8]))
        print(name, {k: round(v, 4) for k, v in m.items()}, "baseline", {k: round(v, 4) for k, v in mb.items()}, flush=True)

    # ---------- sensitivity maps: permutation importance of the 8 x 8 patch means ----------
    sens = sensitivity_maps(X[:, :64], qoi, folds, threads, rng)
    for name in scalar:
        scalar[name]["sensitivity"] = sens[name]

    # ---------- cell-wise QRF (example design) ----------
    def cell_design(lk):
        ii, jj = np.meshgrid(np.arange(PR-8, PR+72), np.arange(PC-32, PC+32), indexing="ij")
        dr, dc = (ii-PR)*5., (jj-PC)*5.
        feats = [dr, dc, np.hypot(dr, dc), lk[ii, jj]] + [uniform_filter(lk, 2*r+1, mode="nearest")[ii, jj] for r in RADII]
        s = np.linspace(0, 1, 32)[:, None, None]
        feats.append(lk[np.rint(PR + s*(ii-PR)).astype(int), np.rint(PC + s*(jj-PC)).astype(int)].mean(0))
        return np.stack([f.ravel() for f in feats], 1)
    cnames = ["downstream_m", "cross_flow_m", "distance_m", "log10_k"] + [f"mean_log10_k_{(2*r+1)*5}m" for r in RADII] + ["path_mean_log10_k"]
    n_train = int(0.7*N); train, test = np.arange(n_train), np.arange(n_train, N)
    rows = rng.choice(80*64, size=(n_train, cells_per_train))
    Xc = np.concatenate([cell_design(logk[i])[rows[j]] for j, i in enumerate(train)])
    yc = np.concatenate([win[i].ravel()[rows[j]] for j, i in enumerate(train)])
    t0 = time.time()
    models = {"qrf": slice(None), "position": slice(0, 3)}
    forests = {k: QuantileRegressionForest(n_estimators=n_estimators_cell, random_state=1, n_jobs=threads).fit(Xc[:, c], yc) for k, c in models.items()}
    print("cell fit", len(yc), round(time.time()-t0, 1), flush=True)
    cell = {k: dict(inside=np.zeros(101), n=0, rmse=[], pin=[], frac90=[], width=[], G=[]) for k in models}
    maps = {}
    for idx, i in enumerate(test):
        D, y = cell_design(logk[i]), win[i].ravel()
        for k, c in models.items():
            s = score_quantiles(forests[k], D[:, c], y, levels=LEVELS)
            mu = forests[k].predict_mean(D[:, c]); lo, hi = s.limits(0.9); xi = s.inside.mean(0)
            r = cell[k]; r["inside"] += s.inside.sum(0); r["n"] += len(y)
            r["rmse"].append(float(np.sqrt(np.mean((mu-y)**2)))); r["pin"].append(float(s.pinball.mean()))
            r["frac90"].append(float(xi[90])); r["width"].append(float(np.mean(hi-lo))); r["G"].append(g_statistic(LEVELS, xi))
            if k == "qrf" and idx < 3:
                maps[int(i)] = dict(truth=win[i], mean=mu.reshape(80, 64), lower=lo.reshape(80, 64), upper=hi.reshape(80, 64))
    cellres = {}
    for k, r in cell.items():
        xi = r["inside"]/r["n"]
        cellres[k] = dict(xi=xi.tolist(), G_pooled=g_statistic(LEVELS, xi), coverage90_pooled=float(xi[90]),
            frac90_min=min(r["frac90"]), frac90_max=max(r["frac90"]), rmse_mean=float(np.mean(r["rmse"])),
            pinball_mean=float(np.mean(r["pin"])), width90_mean=float(np.mean(r["width"])), G_mean=float(np.mean(r["G"])),
            frac90=r["frac90"])
        print("cell", k, {a: (round(b, 4) if isinstance(b, float) else "") for a, b in cellres[k].items() if not isinstance(b, list)}, flush=True)
    cellres["skill_pinball"] = 1 - cellres["qrf"]["pinball_mean"]/cellres["position"]["pinball_mean"]
    cellres["importance"] = dict(zip(cnames, forests["qrf"]._forest.feature_importances_.round(4).tolist()))
    np.savez_compressed(OUT/"cell_maps.npz", **{f"{i}_{k}": v for i, d in maps.items() for k, v in d.items()})
    json.dump(dict(N=N, n_train_cell=n_train, n_test_cell=len(test), cells_per_train_realization=cells_per_train, scalar=scalar, cell=cellres,
                   scalar_features=xnames, cell_features=cnames), open(OUT/"results.json", "w"), indent=1)
    with (OUT/"scalar_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["realization", "seed_file", "quantity", "lgcnn_value", "qrf_mean", "qrf_q05", "qrf_q95", "cv_fold"])
        for name, v in scalar.items():
            for i in range(N):
                w.writerow([i, files[i].name, name, v["y"][i], v["mean"][i], v["lower"][i], v["upper"][i], int(folds[i])])
    print("Analysis written to", OUT, flush=True)
