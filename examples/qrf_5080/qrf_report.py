"""Build the PDF report from /tmp/run/results and /tmp/run/ens."""
"""PDF report of the QRF workflow (reportlab + matplotlib)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak


def build(out):
  out = Path(out); R, ENS, FIG = out/"results", out/"ensemble", out/"figures"; FIG.mkdir(exist_ok=True)
  OUTPDF = out/"QRF_LGCNN_5080_Report.pdf"
  res = json.load(open(R/"results.json")); meta = json.load(open(ENS/"meta.json"))
  summ = np.load(R/"ensemble_summary.npz"); win = summ["win"]; N = res["N"]
  plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .25})
  BLUE, ORANGE, GREY = "#08519c", "#d94801", "#969696"
  QL = {"mean_T_C": "Mittlere Temperatur im Fenster [°C]", "max_T_C": "Maximale Temperatur im Fenster [°C]",
        "area_dT1K_m2": "Fläche mit ΔT > 1 K [m²]"}

  boreholes = meta.get("boreholes")
  if not boreholes:
      conditioning = ". Die Felder sind direkt aus dieser Verteilung gezogen, ohne Bohrloch-Konditionierung."
  else:
      origin = (f"Werte aus {boreholes['file']}" if boreholes.get("source") == "file"
                else f"synthetisch, Werte aus einem verborgenen Feld mit Seed {boreholes['truth_seed']}")
      conditioning = (f". Jedes Feld ist durch Kriging des Residuums auf {len(boreholes['cells_rc'])} Bohrlöcher "
                      f"konditioniert ({origin}).")

  # 1 workflow
  fig, ax = plt.subplots(figsize=(10, 2.2)); ax.axis("off")
  steps = ["Input-Ensemble\nlog10 K ~ GRF\n(ℓ = %g m, N = %d)" % (meta['scales_m'][0], N), "LGCNN 5080\nStep 1 (v) → Stromlinien\n→ Step 3 (T)",
           "Zielgrößen\n80 × 64 Zellen um die\nPumpen, 27,5 Jahre", "QRF (Meinshausen)\nskalare QoIs und\nzellweise Karten",
           "Validierung\nAccuracy-Plot, G,\nAbdeckung, Pinball"]
  for i, s in enumerate(steps):
      x = i*2.05
      ax.add_patch(FancyBboxPatch((x, 0), 1.75, 1, boxstyle="round,pad=0.05", fc="#deebf7", ec=BLUE))
      ax.text(x+.875, .5, s, ha="center", va="center", fontsize=8.5)
      if i: ax.annotate("", (x-.05, .5), (x-.25, .5), arrowprops=dict(arrowstyle="->", color=BLUE))
  ax.set_xlim(-.1, 10.1); ax.set_ylim(-.1, 1.1); fig.savefig(FIG/"workflow.png", dpi=200, bbox_inches="tight"); plt.close(fig)

  # 2 examples
  fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
  for j, s in enumerate([0, 1, 2]):
      d = np.load(ENS/f"{s:04d}.npz"); lk, T = d["log10k"], d["T"]
      im = axes[0, j].imshow(lk, cmap="viridis", vmin=-11, vmax=-8.3); axes[0, j].plot([272, 272], [278, 298], "r.", ms=4)
      axes[0, j].add_patch(Rectangle((240, 270), 64, 80, fill=False, ec="w", lw=1)); axes[0, j].set_title(f"Realisierung {s}: log10 K [m²]")
      im2 = axes[1, j].imshow(T, cmap="inferno", vmin=10.4, vmax=14); axes[1, j].add_patch(Rectangle((74, 104), 64, 80, fill=False, ec="c", lw=1))
      axes[1, j].set_title("LGCNN-5080 Temperatur [°C]")
      for a in axes[:, j]: a.grid(False)
  fig.colorbar(im, ax=axes[0], shrink=.8); fig.colorbar(im2, ax=axes[1], shrink=.8)
  fig.savefig(FIG/"examples.png", dpi=170, bbox_inches="tight"); plt.close(fig)

  # 3 ensemble stats
  fig, axes = plt.subplots(1, 5, figsize=(12, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.1, 1.1, 1.1]))
  for a, arr, t, cm_ in ((axes[0], win.mean(0), "Ensemble-Mittel [°C]", "inferno"), (axes[1], win.std(0, ddof=1), "Ensemble-Std [K]", "magma")):
      im = a.imshow(arr, cmap=cm_); a.set_title(t); a.grid(False); fig.colorbar(im, ax=a, shrink=.8)
  for a, (k, v) in zip(axes[2:], res["scalar"].items()):
      a.hist(v["y"], bins=25, color=BLUE, alpha=.8); a.set_title(QL[k], fontsize=8)
  fig.tight_layout(); fig.savefig(FIG/"ensemble.png", dpi=170); plt.close(fig)

  # 4 scalar QRF
  fig, axes = plt.subplots(2, 3, figsize=(11, 7))
  p = np.linspace(0, 1, 101)
  for j, (k, v) in enumerate(res["scalar"].items()):
      y, mu, lo, hi = map(np.array, (v["y"], v["mean"], v["lower"], v["upper"])); o = np.argsort(mu); x = np.arange(len(y))
      a = axes[0, j]; a.fill_between(x, lo[o], hi[o], color="#9ecae1", label="90 %-Intervall QRF"); a.plot(x, mu[o], color=BLUE, lw=1, label="QRF-Mittel")
      a.scatter(x, y[o], s=4, color=ORANGE, zorder=3, label="LGCNN-Wert"); a.set_title(QL[k], fontsize=9); a.set_xlabel("Realisierung (sortiert nach QRF-Mittel)")
      if j == 0: a.legend(frameon=False, fontsize=7)
      a = axes[1, j]; a.plot([0, 1], [0, 1], "k", lw=1); a.plot(p, v["xi"], "o-", ms=2, color=BLUE, label=f"QRF, G = {v['qrf']['G']:.3f}")
      a.plot(p, v["xi_baseline"], "s-", ms=2, color=GREY, label=f"unbedingt, G = {v['baseline']['G']:.3f}")
      a.set_xlabel("nominelle Wahrscheinlichkeit p"); a.set_ylabel("beobachteter Anteil ξ(p)"); a.set_aspect("equal"); a.legend(frameon=False, fontsize=7)
  fig.tight_layout(); fig.savefig(FIG/"scalar.png", dpi=170); plt.close(fig)

  # 5 importance
  fig, axes = plt.subplots(1, 4, figsize=(12, 3))
  for a, (k, v) in zip(axes, res["scalar"].items()):
      names, vals = zip(*list(v["importance"].items())[:6]); a.barh(names[::-1], vals[::-1], color=BLUE); a.set_title(QL[k], fontsize=8); a.tick_params(labelsize=7)
  names, vals = zip(*sorted(res["cell"]["importance"].items(), key=lambda t: t[1])); axes[3].barh(names, vals, color=ORANGE)
  axes[3].set_title("zellweises QRF", fontsize=8); axes[3].tick_params(labelsize=7)
  fig.tight_layout(); fig.savefig(FIG/"importance.png", dpi=170); plt.close(fig)

  # 5b sensitivity maps
  has_sens = all("sensitivity" in v for v in res["scalar"].values())
  if has_sens:
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 10.5))
    ext = (0, 544, 576, 0)
    for r, (k, v) in enumerate(res["scalar"].items()):
      sv = v["sensitivity"]
      for c, (key, title, cmap, sym) in enumerate((("pinball_increase", "Pinball-Zunahme (8 × 8)", "Reds", False),
                                                   ("block_pinball_increase", "Pinball-Zunahme, 2 × 2-Blöcke", "Reds", False),
                                                   ("width_change", "Änderung 90 %-Breite (8 × 8)", "RdBu_r", True))):
        a = axes[r, c]; m = np.array(sv[key])
        kw = dict(vmin=-np.abs(m).max(), vmax=np.abs(m).max()) if sym else dict(vmin=0, vmax=max(m.max(), 1e-12))
        im = a.imshow(m, cmap=cmap, extent=ext, interpolation="nearest", **kw)
        a.plot([272, 272], [278, 298], "k.", ms=5); a.add_patch(Rectangle((240, 270), 64, 80, fill=False, ec="k", lw=.8))
        a.annotate("", (40, 560), (40, 470), arrowprops=dict(arrowstyle="->", color="k"))
        a.set_title(f"{QL[k].split(' [')[0]}\n{title}", fontsize=8); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        fig.colorbar(im, ax=a, shrink=.75)
    fig.tight_layout(); fig.savefig(FIG/"sensitivity.png", dpi=160); plt.close(fig)

  # 6 cell-wise
  c = res["cell"]; maps = np.load(R/"cell_maps.npz"); first = sorted({k.split("_")[0] for k in maps.files}, key=int)[0]
  fig, axes = plt.subplots(1, 6, figsize=(13, 3.4), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1, 1, 1, 1]))
  a = axes[0]; a.plot([0, 1], [0, 1], "k", lw=1); a.plot(p, c["qrf"]["xi"], color=BLUE, label=f"QRF, G = {c['qrf']['G_pooled']:.3f}")
  a.plot(p, c["position"]["xi"], "--", color=GREY, label=f"nur Position, G = {c['position']['G_pooled']:.3f}"); a.set_aspect("equal")
  a.legend(frameon=False, fontsize=7); a.set_xlabel("p"); a.set_ylabel("ξ(p), gepoolt"); a.set_title("Accuracy-Plot (Testrealisierungen)", fontsize=8)
  a = axes[1]; a.hist(c["qrf"]["frac90"], bins=15, color=BLUE, alpha=.8, label="QRF"); a.hist(c["position"]["frac90"], bins=15, color=GREY, alpha=.6, label="Position")
  a.axvline(.9, color="k"); a.set_xlabel("Anteil im 90 %-Intervall"); a.set_title("pro Testrealisierung", fontsize=8); a.legend(frameon=False, fontsize=7)
  for a, key, t, cmap in zip(axes[2:], ["truth", "mean", "lower", "upper"], ["LGCNN", "QRF-Mittel", "5 %-Quantil", "95 %-Quantil"], ["inferno"]*4):
      im = a.imshow(maps[f"{first}_{key}"], cmap=cmap, vmin=10.4, vmax=13.5); a.set_title(f"{t} (Real. {first})", fontsize=8); a.grid(False)
  fig.colorbar(im, ax=axes[2:], shrink=.8, label="°C"); fig.savefig(FIG/"cell.png", dpi=170, bbox_inches="tight"); plt.close(fig)

  # ---------- PDF ----------
  from reportlab.pdfbase import pdfmetrics
  from reportlab.pdfbase.ttfonts import TTFont
  from reportlab.lib.fonts import addMapping
  D = str(Path(matplotlib.get_data_path())/"fonts"/"ttf") + "/"
  for n, fn in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf")):
      pdfmetrics.registerFont(TTFont(n, D+fn))
  addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-BI")
  ss = getSampleStyleSheet()
  for st in ss.byName.values(): st.fontName = "DV-B" if "Heading" in st.name or st.name == "Title" else "DV"
  body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
  H1, H2 = ss["Heading1"], ss["Heading2"]; small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.grey)
  def img(name, w=17): from PIL import Image as P; im = P.open(FIG/name); return Image(str(FIG/name), width=w*cm, height=w*cm*im.height/im.width)
  def tab(rows, widths=None):
      t = Table(rows, colWidths=widths); t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "DV"), ("FONTSIZE", (0, 0), (-1, -1), 8), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#deebf7")),
          ("GRID", (0, 0), (-1, -1), .3, colors.grey), ("ALIGN", (1, 1), (-1, -1), "RIGHT")])); return t
  f = lambda x, n=3: f"{x:.{n}f}"
  S = []
  S += [Paragraph("Quantile Regression Forest für LGCNN-5080-Ausgaben", H1),
        Paragraph("Workflow und erste Ergebnisse: Input-Ensemble → LGCNN → QRF · Stand 17.12.2026", small), Spacer(1, 8),
        Paragraph("<b>Ziel.</b> Wir prüfen, ob ein Quantile Regression Forest (QRF, Meinshausen 2006) aus Merkmalen des "
                  "Permeabilitätsfelds kalibrierte Vorhersageintervalle für die Temperaturantwort des eingefrorenen LGCNN 5080 liefert. "
                  "Die Validierung folgt Szatmári &amp; Pásztor (2019): Accuracy-Plot ξ(p) und G-Statistik nach Deutsch (1997) auf "
                  "zurückgehaltenen Realisierungen.", body), Spacer(1, 6), img("workflow.png"), Spacer(1, 6),
        Paragraph("1. Aufbau", H2),
        Paragraph(f"<b>Domäne.</b> Zentraler 576 × 544-Ausschnitt (5 m Zellen) der 2560 × 2560-Registrierung, zwei Pumpen im Abstand von 100 m "
                  f"entlang der Strömung bei Zellen (278, 272) und (298, 272). Druck wie im synthetischen 5080-Datensatz "
                  f"(Gradient −29,4 Pa/m entlang der Zeilen, Druck in Zelle (0,0) {meta['conditions']['pressure_at_00_pa']:.0f} Pa). "
                  "Das LGCNN liefert 243 × 211 Ausgabezellen (Ursprung 166); ausgewertet wird das feste 80 × 64-Fenster "
                  "(400 m × 320 m) um die Pumpen nach 27,5 Jahren.", body),
        Paragraph(f"<b>Input-Ensemble.</b> N = {N} unabhängige Felder. log10 K ist "
                  + ("normalverteilt" if meta["bounds"] is None else "trunkiert normalverteilt")
                  + f" (μ = {meta['mu']:.3f}, σ = {meta['sd']:.3f}) über einem Gauß-Feld mit Kernel "
                  f"<i>{meta.get('kernel', 'gaussian')}</i> und Korrelationslängen {meta['scales_m'][0]:g} m × {meta['scales_m'][1]:g} m "
                  f"(Seeds ab {meta['seed_offset']})" + conditioning, body),
        Paragraph("<b>Surrogat.</b> Release25-LGCNN 5080 (Step 1 BEST_predict_v_v4, Step 3 BEST_predict_T_add_s_outer) mit beschränkten "
                  "RK45-Stromlinien, CPU, über <i>load_frozen_temperature_model</i> mit vorgegebenen Betriebsbedingungen.", body),
        PageBreak(), img("examples.png", 14), Spacer(1, 4),
        Paragraph("2. Ensemble der LGCNN-Ausgaben", H2), img("ensemble.png"),
        Paragraph("Zielgrößen pro Realisierung: mittlere und maximale Temperatur im Fenster sowie die Fläche mit mehr als 1 K Erwärmung "
                  "gegenüber 10,6 °C.", body), PageBreak(),
        Paragraph("3. QRF für skalare Zielgrößen", H2),
        Paragraph("Merkmale: 64 Patch-Mittel von log10 K (8 × 8 Raster über die ganze Domäne) und 5 lokale Merkmale (K an beiden Pumpen, "
                  "Mittel um die Pumpen, Mittel entlang 400 m stromab und stromauf). 500 Bäume, Blattgröße 5, mtry = F/3. "
                  "5-fache Kreuzvalidierung über Realisierungen, sodass jede Realisierung genau einmal außerhalb des Trainings vorhergesagt wird. "
                  "Vergleich: unbedingte Quantile der Trainingswerte (gleiches Intervall für alle Realisierungen).", body), Spacer(1, 4)]
  rows = [["Zielgröße", "Modell", "R²", "RMSE", "Abdeckung 90 %", "Breite 90 %", "G", "Pinball"]]
  for k, v in res["scalar"].items():
      rows.append([QL[k].split(" [")[0], "QRF", f(v["qrf"]["r2"], 2), f(v["qrf"]["rmse"]), f(v["qrf"]["coverage90"], 2), f(v["qrf"]["width90"]), f(v["qrf"]["G"]), f(v["qrf"]["pinball"], 4)])
      rows.append(["", "unbedingt", "", f(v["qrf"]["sd"]), f(v["baseline"]["coverage90"], 2), f(v["baseline"]["width90"]), f(v["baseline"]["G"]), f(v["baseline"]["pinball"], 4)])
  S += [tab(rows), Paragraph("RMSE der Zeile „unbedingt“ = Standardabweichung der Zielgröße. Breite und Pinball in Einheiten der Zielgröße.", small),
        Spacer(1, 4), img("scalar.png", 16.5), PageBreak(), Paragraph("Merkmalswichtigkeit (Impurity-Importance des Waldes)", H2), img("importance.png"),
        *([PageBreak(), Paragraph("Sensitivitätskarten der Eingangsregionen", H2),
           Paragraph("Für jede Zielgröße wird pro Fold ein QRF nur auf den 64 Patch-Mitteln (8 × 8 Raster, je 360 m × 340 m) trainiert. "
                     "Auf den zurückgehaltenen Realisierungen wird jeweils ein Patch (bzw. ein 2 × 2-Block) über die Realisierungen permutiert, "
                     "dreimal wiederholt. Gezeigt ist die mittlere Zunahme des Pinball-Verlusts (Quantile 0,05 bis 0,95), also wie stark die "
                     "ganze Vorhersageverteilung von der Region abhängt, und die mittlere Änderung der 90 %-Intervallbreite. Blau (negativ) "
                     "heißt: Ohne die Information dieser Region werden die Intervalle schmaler, Rot (positiv): breiter, die Region verengt also "
                     "die Unsicherheit. Schwarz: Pumpen und Auswertefenster, Pfeil: Strömungsrichtung.", body),
           Paragraph("Grenzen: Benachbarte Patches sind über die Korrelationslänge korreliert. Eine einzelne Permutation kann deshalb Wichtigkeit "
                     "auf Nachbarn verteilen; die Blockkarte mildert das. Die Karten zeigen Sensitivität des Surrogats auf die Patch-Mittel, "
                     "nicht kausale Sensitivität des physikalischen Systems.", small),
           img("sensitivity.png", 15.5)] if has_sens else []),
        Paragraph("4. Zellweises QRF (Temperaturkarte)", H2),
        Paragraph(f"Merkmale je Zelle wie im 5080-PFLOTRAN-Beispiel: Position relativ zur ersten Pumpe, log10 K der Zelle, gleitende Mittel über "
                  f"25, 75 und 225 m sowie das Mittel entlang der Verbindungslinie zur Pumpe. Training auf den ersten {res['n_train_cell']} Realisierungen "
                  f"mit je {res['cells_per_train_realization']} zufälligen Zellen, Test auf den übrigen {res['n_test_cell']} Realisierungen mit allen 5120 Zellen. "
                  "Vergleich: QRF nur mit Positionsmerkmalen.", body), Spacer(1, 4)]
  rows = [["Modell", "Abdeckung 90 % (gepoolt)", "min–max je Real.", "Breite 90 % [K]", "RMSE [K]", "G gepoolt", "Pinball [K]"]]
  for k, lab in (("qrf", "QRF (alle Merkmale)"), ("position", "nur Position")):
      v = c[k]; rows.append([lab, f(v["coverage90_pooled"], 3), f"{v['frac90_min']:.2f}–{v['frac90_max']:.2f}", f(v["width90_mean"]), f(v["rmse_mean"]), f(v["G_pooled"]), f(v["pinball_mean"], 4)])
  S += [tab(rows), Paragraph(f"Pinball-Skill gegenüber „nur Position“: {c['skill_pinball']:.3f}.", small), Spacer(1, 4), img("cell.png")]
  S += [Paragraph("5. Einordnung und Grenzen", H2)]
  for t in ["Gemessen wird die Unsicherheit der LGCNN-Ausgabe, die aus unbekannter Permeabilität folgt (Eingangsunsicherheit). Die QRF-Intervalle "
            "beschreiben, wie viel Information über die Temperatur in den gewählten Merkmalen steckt; Fehler des LGCNN gegenüber PFLOTRAN sind nicht enthalten.",
            "Das LGCNN ist deterministisch. Die Intervallbreite misst daher den Informationsverlust durch die Merkmalsreduktion, nicht physikalisches Rauschen.",
            "Zellen einer Realisierung sind stark korreliert; gepoolte Zellanteile überschätzen den effektiven Stichprobenumfang. Maßgeblich ist die Streuung über Testrealisierungen.",
            "QRF-Quantile verlassen nie den Bereich der Trainingswerte; Extremwerte jenseits des Trainingsensembles werden abgeschnitten.",
            "Nur ein Eingangsmodell (eine Korrelationslänge), ein Pumpenlayout und ein Druckgradient. Die Ergebnisse sind nicht auf andere Szenarien übertragbar.",
            "Nächster Schritt für die Modellunsicherheit: QRF auf den Fehler E = T(PFLOTRAN) − T(5080) mit gepaarten Läufen (vgl. error_coupling), "
            "die LGCNN-Vorhersage dabei als zusätzliches Merkmal."]:
      S.append(Paragraph("• " + t, body))
  S += [Spacer(1, 6), Paragraph("Erzeugt mit examples/qrf_5080/workflow.py im Repo TorbenAdelhelm/Masterthesis.", small)]
  SimpleDocTemplate(str(OUTPDF), pagesize=A4, leftMargin=1.8*cm, rightMargin=1.8*cm, topMargin=1.5*cm, bottomMargin=1.5*cm,
                    title="QRF für LGCNN-5080", author="Masterthesis UQ").build(S)
  print("wrote", OUTPDF)
