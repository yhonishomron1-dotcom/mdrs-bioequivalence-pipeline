#!/usr/bin/env python3
"""Combined PASS / FAIL case-study report. Reads the outputs of mdrs_be_pipeline.py
(results_equivalent/, results_different/) and replicates.csv from mc_replicates.py."""
import os
import matplotlib
import numpy as np, pandas as pd
from PIL import Image as PI
from scipy import stats
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

TITLE = "Python-Based MDRS Bioequivalence Assessment for Generic Nasal Spray Products: Comparative PASS and FAIL Case Studies"
SIZE = ["D10_um", "D50_um", "D90_um", "Span"]
NICE = {"D10_um": "D10 (\u00b5m)", "D50_um": "D50 (\u00b5m)", "D90_um": "D90 (\u00b5m)", "Span": "Span (-)",
        "mean_circularity": "Mean circularity (-)", "mean_aspect_ratio": "Mean aspect ratio (-)"}
fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(fdir, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(fdir, "DejaVuSans-Bold.ttf")))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")
ss = getSampleStyleSheet()
for _n in ("Title", "Heading2", "Heading3"):
    ss[_n].fontName = "DejaVu-Bold"
ss["Title"].fontSize = 18; ss["Title"].leading = 22
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="DejaVu", fontSize=8.8, leading=12.5)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
W = A4[0] - 4 * cm


def load(sc):
    d = f"results_{sc}"
    be = pd.read_csv(f"{d}/data/bioequivalence_results.csv").set_index("metric")
    parts = pd.read_csv(f"{d}/data/particles.csv")
    api = parts[parts.raman_class == "API"]
    t, r = api[api.arm == "Test"].ecd_um, api[api.arm == "Reference"].ecd_um
    ks = stats.ks_2samp(t, r)
    return dict(dir=d, be=be, ks=ks.statistic, wass=stats.wasserstein_distance(np.log(t), np.log(r)),
                n_api=len(api), n_all=len(parts), ok=bool(be.loc[SIZE, "bioequivalent"].all()),
                failed=[m for m in SIZE if not be.loc[m, "bioequivalent"]])


def tbl(data, widths, hdr=True, result_col=None):
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("FONTNAME", (0, 0), (-1, -1), "DejaVu"), ("FONTSIZE", (0, 0), (-1, -1), 7.5),
          ("GRID", (0, 0), (-1, -1), .3, colors.grey), ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    if hdr:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")), ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold")]
    if result_col is not None:
        for i, row in enumerate(data[1:], start=1):
            good = row[result_col] in ("Pass", "Yes", "BIOEQUIVALENT")
            st.append(("TEXTCOLOR", (result_col, i), (result_col, i), colors.HexColor("#1b7f32" if good else "#b00020")))
    t.setStyle(TableStyle(st)); return t


def img(path, width=W):
    w, h = PI.open(path).size
    return Image(path, width=width, height=width * h / w)


def join(n):
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]


def short(m):
    return m.replace("_um", "")


def cp(k, n, a=0.05):  # Clopper-Pearson interval
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return 100 * lo, 100 * hi


A, B = load("equivalent"), load("different")
rep = pd.read_csv("replicates.csv")
ra, rb = rep[rep.scenario == "equivalent"], rep[rep.scenario == "different"]
nA, nB = len(ra), len(rb)
kA, kB = int(ra.declared_BE.sum()), int((~rb.declared_BE).sum())     # correct calls
ciA, ciB = cp(kA, nA), cp(kB, nB)


def study_table(S):
    rows = [["Metric (unit)", "Test (GM)", "Reference (GM)", "Ratio (%)", "90% CI (%)", "Result"]]
    for m in SIZE:
        r = S["be"].loc[m]
        rows.append([NICE[m], f"{r.test_gm:.3f}", f"{r.ref_gm:.3f}", f"{r.ratio_pct:.1f}",
                     f"{r.ci90_low_pct:.1f} - {r.ci90_high_pct:.1f}", "Pass" if r.bioequivalent else "Fail"])
    return tbl(rows, [3.8*cm, 2.3*cm, 2.8*cm, 2*cm, 3.2*cm, 2.4*cm], result_col=5)


S = []
S += [Paragraph(TITLE, ss["Title"]), Spacer(1, 4),
      Paragraph("Advances in bioequivalence testing of generic nasal spray products using MDRS and Python-based analysis", ss["Heading3"]),
      Paragraph("<b>All data in this report are synthetic</b> (simulated images and spectra with known ground truth). The report "
                "demonstrates and tests an analysis workflow; it contains no measurements of any real product and is not a validated "
                "regulatory method.", small), Spacer(1, 8),
      Paragraph("Abstract", ss["Heading2"]),
      Paragraph("A Python-based Morphologically-Directed Raman Spectroscopy (MDRS) workflow was developed to evaluate particle "
                "morphology and to assess bioequivalence between reference and generic nasal spray (suspension) products. The workflow "
                "segments particle images, identifies the API in each particle by Raman spectral correlation, derives lot-level API "
                "particle-size metrics (D10, D50, D90, Span) and compares Test with Reference using the 90% confidence interval of the "
                "geometric-mean ratio against 80.00%-125.00% acceptance limits. Two case studies were evaluated: "
                "<b>Case Study A</b>, a generic with comparable particle characteristics (outcome: bioequivalent), and "
                "<b>Case Study B</b>, a generic with a larger and broader particle-size distribution (outcome: not bioequivalent). "
                f"Across {nA} independent replicates per scenario, the workflow declared the comparable product equivalent in {kA}/{nA} "
                f"replicates and the different product non-equivalent in {kB}/{nB} replicates, indicating that it discriminates between "
                "the two simulated situations.", body),
      Spacer(1, 6), Paragraph("1. Materials and Methods (common to both studies)", ss["Heading2"]),
      Paragraph("Each study comprised 6 lots per arm and 4 fields of view per lot (800 x 800 px at 0.5 \u00b5m/px). Background-corrected images "
                "were thresholded (Otsu), cleaned (small-object removal, hole filling) and split by watershed. Equivalent circular diameter "
                "(ECD), circularity (4\u03c0A/P\u00b2, capped at 1), aspect ratio and solidity were measured per particle. One Raman spectrum per "
                "particle was simulated and classified as API, excipient or unassigned by Pearson correlation to a library (r \u2265 0.70). "
                "Number-based D10/D50/D90 and Span were computed on API-classified particles for each lot. The lot was the experimental unit; "
                "the Test/Reference ratio of geometric means and its 90% Welch confidence interval were calculated on the log scale, and "
                "bioequivalence for particle size was concluded only if D10, D50, D90 and Span all fell within 80.00%-125.00%. "
                "Kolmogorov-Smirnov (KS) and Wasserstein distances between pooled API distributions are reported descriptively.", body),
      PageBreak()]

# Study 1
S += [Paragraph("2. Study 1 (Case Study A): Bioequivalent Generic", ss["Heading2"]),
      Paragraph("<b>Objective.</b> Determine whether a generic product with comparable particle characteristics is declared equivalent "
                "to the reference product.", body), Spacer(1, 4),
      Paragraph("<b>Results.</b>", body), study_table(A), Spacer(1, 4),
      img(f"{A['dir']}/figures/fig5_forest.png", W * 0.75),
      Paragraph("Figure 1. Case Study A, Test/Reference ratios with 90% CI (limits 80.00-125.00%).", small), Spacer(1, 4),
      Paragraph("<b>Conclusion.</b> The 90% confidence intervals for D10, D50, D90 and Span were all within the acceptance limits of "
                "80.00%-125.00%. <b>Outcome: BIOEQUIVALENT</b> (simulated data).", body),
      PageBreak()]

# Study 2
S += [Paragraph("3. Study 2 (Case Study B): Non-Bioequivalent Generic", ss["Heading2"]),
      Paragraph("<b>Objective.</b> Determine whether a generic product with a larger and broader API particle-size distribution "
                "is detected as different from the reference product.", body), Spacer(1, 4),
      Paragraph("<b>Results.</b>", body), study_table(B), Spacer(1, 4),
      img(f"{B['dir']}/figures/fig5_forest.png", W * 0.75),
      Paragraph("Figure 2. Case Study B, Test/Reference ratios with 90% CI (limits 80.00-125.00%).", small), Spacer(1, 4),
      Paragraph(f"<b>Conclusion.</b> The 90% confidence intervals for {join([short(m) for m in B['failed']])} fell outside the predefined "
                "acceptance limits of 80.00%-125.00%. <b>Outcome: NOT BIOEQUIVALENT</b> (simulated data). Note that D10 remained within "
                "the limits, so the difference is concentrated in the upper part of the distribution, which is why more than one metric "
                "is evaluated.", body),
      PageBreak()]

# Comparative
def lab(m, S_):
    return f"{S_['be'].loc[m, 'ratio_pct']:.1f}% ({S_['be'].loc[m, 'ci90_low_pct']:.1f} - {S_['be'].loc[m, 'ci90_high_pct']:.1f})"


S += [Paragraph("4. Comparative Analysis", ss["Heading2"]),
      tbl([["Feature", "Case Study A (PASS)", "Case Study B (FAIL)"],
           ["D50 ratio, % (90% CI)", lab("D50_um", A), lab("D50_um", B)],
           ["D90 ratio, % (90% CI)", lab("D90_um", A), lab("D90_um", B)],
           ["Span ratio, % (90% CI)", lab("Span", A), lab("Span", B)],
           ["Metrics within 80.00-125.00%", f"{4 - len(A['failed'])} of 4", f"{4 - len(B['failed'])} of 4"],
           ["KS statistic (pooled API ECD)", f"{A['ks']:.3f}", f"{B['ks']:.3f}"],
           ["Wasserstein distance, ln(ECD) (-)", f"{A['wass']:.3f}", f"{B['wass']:.3f}"],
           ["API particles analysed (n)", f"{A['n_api']:,}", f"{B['n_api']:,}"],
           ["Outcome", "BIOEQUIVALENT" if A["ok"] else "NOT BIOEQUIVALENT", "BIOEQUIVALENT" if B["ok"] else "NOT BIOEQUIVALENT"]],
          [6*cm, 5.3*cm, 5.3*cm], result_col=None), Spacer(1, 6),
      Paragraph("The KS statistic and Wasserstein distance are roughly an order of magnitude larger for Case Study B, consistent with "
                "the confidence-interval outcome. They are descriptive: with thousands of particles the KS p-value is significant even "
                "for trivial differences, so neither measure is used as an acceptance criterion.", body), Spacer(1, 8)]

S += [Paragraph("5. Replicate Study: Does the Workflow Discriminate?", ss["Heading2"]),
      Paragraph("A single run per scenario cannot show that a pass or a fail is not a chance event. The complete pipeline (image "
                f"simulation, segmentation, Raman classification, statistics) was therefore repeated with {nA} independent random seeds "
                "for each scenario, using the same settings as the case studies.", body), Spacer(1, 4),
      tbl([["Scenario", "Replicates", "Declared BE", "Declared not BE", "Correct call, % (95% CI)"],
           ["A: comparable generic", nA, kA, nA - kA, f"{100*kA/nA:.0f} ({ciA[0]:.0f} - {ciA[1]:.0f})"],
           ["B: different generic", nB, nB - kB, kB, f"{100*kB/nB:.0f} ({ciB[0]:.0f} - {ciB[1]:.0f})"]],
          [4.2*cm, 2.2*cm, 2.6*cm, 3*cm, 4.6*cm]), Spacer(1, 3),
      Paragraph("Confidence intervals are exact (Clopper-Pearson). Per-metric pass counts in Scenario B: "
                + ", ".join(f"{short(m)} {int(rb[m + '_pass'].sum())}/{nB}" for m in SIZE) + ".", small), Spacer(1, 8)]

S += [Paragraph("6. Discussion", ss["Heading2"]),
      Paragraph("The workflow identified the comparable generic as equivalent and the different generic as non-equivalent, both in the "
                f"case studies and in all {nA} replicates of each scenario. This supports the statement that the analysis is "
                "able to separate the two simulated situations, and that neither a permanent pass nor a permanent fail is built in. "
                "The replicate results should be interpreted within their limits: ", body),
      Paragraph(f"&bull; With {nA} replicates, an observed 100% correct-call rate is still compatible with a true rate as low as about "
                f"{min(ciA[0], ciB[0]):.0f}%; more replicates would narrow this.<br/>"
                "&bull; Scenario B differs from the reference by a large margin (D50 about 36% higher). The study shows detection of "
                "that difference; it does not establish the smallest difference the method could detect, which would need a series of "
                "intermediate effect sizes.<br/>"
                "&bull; Scenario A is simulated with a small true shift (about 2% in median size). The pass rate under larger or "
                "more variable lot-to-lot differences was not explored.<br/>"
                "&bull; Whether a given particle-size difference matters clinically cannot be answered by this study; the "
                "80.00%-125.00% limits are used here as an illustrative acceptance criterion.<br/>"
                "&bull; Images, spectra and noise are generated by the same code that analyses them, so real-instrument artefacts "
                "(focus, agglomerates, fluorescence, polymorphs) are not represented.", body), Spacer(1, 8),
      Paragraph("7. Conclusion", ss["Heading2"]),
      Paragraph("The synthetic MDRS workflow detected, classified and quantified API particles in simulated nasal suspension images "
                "and, by comparing lot-level particle-size metrics with 80.00%-125.00% acceptance limits, returned an equivalent outcome "
                "for a comparable generic (Case Study A) and a non-equivalent outcome for a generic with larger, broader particles "
                f"(Case Study B), reproducibly across {nA} replicates per scenario. The work shows how image analysis, Raman "
                "classification and statistical evaluation can be combined in Python to support particle characterisation and "
                "bioequivalence investigations. Use with real product data would require instrument-specific method validation and "
                "a statistical approach agreed with the relevant regulatory agency.", body), Spacer(1, 10),
      Paragraph("Supporting material: per-scenario reports and CSV data (results_equivalent/, results_different/), "
                "replicates.csv, and the code (mdrs_be_pipeline.py, mc_replicates.py, build_combined_report.py).", small)]

doc = SimpleDocTemplate("MDRS_BE_combined_report.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm,
                        topMargin=1.8*cm, bottomMargin=1.8*cm, title=TITLE)
doc.build(S)
print("wrote MDRS_BE_combined_report.pdf")
