#!/usr/bin/env python3
"""
Morphologically-Directed Raman Spectroscopy (MDRS) style bioequivalence pipeline
for nasal spray / inhaled suspension products.

Python port and extension of the MATLAB outline (imread -> threshold -> regionprops
-> histogram -> mean circularity). It adds:

  1. Synthetic Test / Reference particle images (with known ground truth), so the
     whole workflow is runnable without proprietary instrument data.
  2. Robust segmentation (background correction, Otsu, hole filling, watershed split).
  3. Per-particle morphology (ECD, circularity, aspect ratio, solidity, ...).
  4. Simulated per-particle Raman spectra + correlation-based chemical ID
     (API vs excipient), as MDRS does with a reference library.
  5. Lot-level API particle size distribution metrics (D10 / D50 / D90 / span).
  6. Bioequivalence statistics: 90% CI of the Test/Reference ratio (80-125% limits),
     plus descriptive KS and Wasserstein distances.
  7. CSV data export, figures, and a PDF report.

Usage:
    python mdrs_be_pipeline.py --scenario equivalent --outdir results_equivalent
    python mdrs_be_pipeline.py --scenario different  --outdir results_different

To use REAL data, replace `simulate_fov()` with your own image loader and supply
per-particle spectra to `classify_raman()`.  Everything downstream is unchanged.
"""
import argparse
import os
import warnings
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats
from skimage import draw, filters, measure, morphology, segmentation, feature, io as skio
from skimage.util import img_as_ubyte

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
PIXEL_UM = 0.5          # micrometres per pixel
IMG_SIZE = 800          # pixels per side (400 um field of view)
N_LOTS = 6              # lots per arm
N_FOV = 4               # fields of view per lot
BE_LIMITS = (0.80, 1.25)
MIN_AREA_PX = 8
RAMAN_R_THRESHOLD = 0.70
WAVENUMBERS = np.linspace(200, 1800, 400)


@dataclass
class ArmParams:
    name: str
    api_median_um: float
    api_gsd: float
    api_aspect: float       # mean extra elongation
    n_api: int = 260
    n_exc: int = 35


def scenario_params(scenario):
    ref = ArmParams("Reference", 5.0, 1.55, 0.25)
    if scenario == "equivalent":
        test = ArmParams("Test", 5.12, 1.57, 0.26)
    elif scenario == "different":
        test = ArmParams("Test", 6.9, 1.70, 0.45)
    else:
        raise ValueError(scenario)
    return ref, test


# --------------------------------------------------------------------------- #
# 1. Synthetic data generation
# --------------------------------------------------------------------------- #
def _gauss(x, mu, sig):
    return np.exp(-0.5 * ((x - mu) / sig) ** 2)


LIB_API = sum(_gauss(WAVENUMBERS, m, 12) * h for m, h in [(620, .7), (1000, 1.0), (1660, .8), (1715, .5)])
LIB_EXC = sum(_gauss(WAVENUMBERS, m, 14) * h for m, h in [(380, .6), (1095, 1.0), (1125, .7), (1460, .5)])


def simulate_fov(rng, arm, lot_shift):
    """Return (8-bit-like float image, truth label map, truth table)."""
    n = IMG_SIZE
    yy, xx = np.mgrid[0:n, 0:n]
    # uneven illumination
    bg = 0.85 + 0.06 * (xx / n - 0.5) + 0.05 * (yy / n - 0.5)
    img = bg.copy()
    truth_type = np.zeros((n, n), np.uint8)
    rows = []

    def add(kind, ecd_um, aspect, shade):
        r_px = ecd_um / PIXEL_UM / 2
        a, b = r_px * np.sqrt(aspect), r_px / np.sqrt(aspect)
        cy, cx = rng.uniform(10, n - 10, 2)
        rr, cc = draw.ellipse(cy, cx, a, b, shape=img.shape, rotation=rng.uniform(0, np.pi))
        img[rr, cc] = np.minimum(img[rr, cc], shade)
        truth_type[rr, cc] = kind
        rows.append(dict(kind="API" if kind == 1 else "Excipient", true_ecd_um=ecd_um,
                         true_aspect=aspect))

    median = arm.api_median_um * lot_shift
    for _ in range(rng.poisson(arm.n_api)):
        ecd = np.clip(rng.lognormal(np.log(median), np.log(arm.api_gsd)), 1.5, 40)
        add(1, ecd, 1 + abs(rng.normal(0, arm.api_aspect)), rng.uniform(0.25, 0.50))
    for _ in range(rng.poisson(arm.n_exc)):
        add(2, np.clip(rng.lognormal(np.log(16), 0.35), 6, 60), 1 + rng.gamma(2.0, 0.6),
            rng.uniform(0.35, 0.55))

    img = ndi.gaussian_filter(img, 0.9)                    # optical blur
    img += rng.normal(0, 0.025, img.shape)                 # sensor noise
    return np.clip(img, 0, 1), truth_type, pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Segmentation and morphology (the Python equivalent of the MATLAB outline)
# --------------------------------------------------------------------------- #
def segment(gray):
    """Background-correct -> Otsu (dark particles) -> clean -> watershed split."""
    flat = gray / ndi.gaussian_filter(gray, 40)            # illumination correction
    smooth = filters.gaussian(flat, 0.7)
    bw = smooth < filters.threshold_otsu(smooth)
    bw = morphology.remove_small_objects(bw, MIN_AREA_PX)  # ~ bwareaopen
    bw = ndi.binary_fill_holes(bw)                         # ~ imfill
    dist = ndi.distance_transform_edt(bw)
    peaks = feature.peak_local_max(dist, min_distance=4, labels=measure.label(bw), exclude_border=False)
    markers = np.zeros_like(bw, int)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = segmentation.watershed(-dist, markers, mask=bw)
    labels = segmentation.clear_border(labels)             # drop particles cut by the edge
    return labels


def measure_particles(labels, truth_type):
    props = measure.regionprops(labels)
    rec = []
    for p in props:
        if p.area < MIN_AREA_PX:
            continue
        circ = min(1.0, 4 * np.pi * p.area / max(p.perimeter, 1e-9) ** 2)   # same formula as MATLAB
        cy, cx = map(int, p.centroid)
        rec.append(dict(
            area_px=p.area,
            area_um2=p.area * PIXEL_UM ** 2,
            ecd_um=2 * np.sqrt(p.area / np.pi) * PIXEL_UM,
            perimeter_um=p.perimeter * PIXEL_UM,
            circularity=circ,
            aspect_ratio=p.major_axis_length / max(p.minor_axis_length, 1e-9),
            eccentricity=p.eccentricity,
            solidity=p.solidity,
            true_kind=int(truth_type[cy, cx]),      # only used to synthesise the Raman signal
        ))
    return pd.DataFrame(rec)


# --------------------------------------------------------------------------- #
# 3. Raman: simulate spectra and classify by Pearson correlation to a library
# --------------------------------------------------------------------------- #
_V = np.vander(np.linspace(-1, 1, len(WAVENUMBERS)), 3)          # quadratic baseline
_PROJ = np.eye(len(WAVENUMBERS)) - _V @ np.linalg.pinv(_V)


def _prep(spec):
    spec = spec @ _PROJ.T                                         # remove fluorescence baseline
    spec = spec - spec.mean(axis=1, keepdims=True)
    return spec / (np.linalg.norm(spec, axis=1, keepdims=True) + 1e-12)


def classify_raman(df, rng):
    """Simulate one spectrum per particle and classify it against the library."""
    n = len(df)
    kind = df["true_kind"].to_numpy()
    snr_scale = np.clip(np.sqrt(df["area_px"].to_numpy()) / 8.0, 0.4, 1.2)   # small = weak signal
    spec = np.zeros((n, len(WAVENUMBERS)))
    spec[kind == 1] = LIB_API
    spec[kind == 2] = LIB_EXC
    spec *= snr_scale[:, None]
    base = rng.normal(0, 0.4, (n, 1)) + rng.normal(0, 0.4, (n, 1)) * np.linspace(-1, 1, len(WAVENUMBERS))
    spec = spec + base + rng.normal(0, 0.10, spec.shape)
    S = _prep(spec)
    r_api = S @ _prep(LIB_API[None, :])[0]
    r_exc = S @ _prep(LIB_EXC[None, :])[0]
    cls = np.where((r_api >= RAMAN_R_THRESHOLD) & (r_api > r_exc), "API",
          np.where((r_exc >= RAMAN_R_THRESHOLD) & (r_exc > r_api), "Excipient", "Unassigned"))
    out = df.copy()
    out["r_api"], out["r_excipient"], out["raman_class"] = r_api, r_exc, cls
    return out, spec


# --------------------------------------------------------------------------- #
# 4. Statistics
# --------------------------------------------------------------------------- #
def lot_metrics(df):
    g = df[df.raman_class == "API"]
    d10, d50, d90 = np.percentile(g.ecd_um, [10, 50, 90])
    return pd.Series(dict(n_api=len(g), D10_um=d10, D50_um=d50, D90_um=d90,
                          Span=(d90 - d10) / d50,
                          mean_circularity=g.circularity.mean(),
                          mean_aspect_ratio=g.aspect_ratio.mean(),
                          api_fraction=len(g) / len(df)))


def ratio_ci(test, ref, conf=0.90):
    """Welch CI of the geometric-mean ratio Test/Reference (log scale)."""
    lt, lr = np.log(test), np.log(ref)
    diff = lt.mean() - lr.mean()
    vt, vr = lt.var(ddof=1) / len(lt), lr.var(ddof=1) / len(lr)
    se = np.sqrt(vt + vr)
    df_ = (vt + vr) ** 2 / (vt ** 2 / (len(lt) - 1) + vr ** 2 / (len(lr) - 1))
    t = stats.t.ppf(0.5 + conf / 2, df_)
    return np.exp(diff), np.exp(diff - t * se), np.exp(diff + t * se)


def be_table(lots):
    rows = []
    for m in ["D10_um", "D50_um", "D90_um", "Span", "mean_circularity", "mean_aspect_ratio"]:
        t = lots[lots.arm == "Test"][m].to_numpy()
        r = lots[lots.arm == "Reference"][m].to_numpy()
        gmr, lo, hi = ratio_ci(t, r)
        rows.append(dict(metric=m, test_gm=np.exp(np.log(t).mean()), ref_gm=np.exp(np.log(r).mean()),
                         ratio_pct=100 * gmr, ci90_low_pct=100 * lo, ci90_high_pct=100 * hi,
                         bioequivalent=bool(lo >= BE_LIMITS[0] and hi <= BE_LIMITS[1])))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 5. Figures
# --------------------------------------------------------------------------- #
C_REF, C_TST = "#1f77b4", "#d95f02"


def fig_segmentation(example, path):
    img, labels, df = example
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
    crop = (slice(0, 320), slice(0, 320))
    ax[0].imshow(img[crop], cmap="gray", vmin=0, vmax=1); ax[0].set_title("A. Synthetic field of view (crop)")
    ax[1].imshow(segmentation.mark_boundaries(np.dstack([img] * 3)[crop], labels[crop], color=(1, .2, .2)))
    ax[1].set_title("B. Segmentation (watershed)")
    ov = np.dstack([img] * 3)[crop].copy()
    colmap = {"API": (0.1, 0.6, 1.0), "Excipient": (1.0, 0.7, 0.0), "Unassigned": (0.6, 0.6, 0.6)}
    ov = ov * 0.6
    cls_by_label = {}
    for p, (_, row) in zip([p for p in measure.regionprops(labels) if p.area >= MIN_AREA_PX], df.iterrows()):
        cls_by_label[p.label] = row.raman_class
    for lab, c in cls_by_label.items():
        m = labels[crop] == lab
        ov[m] = colmap[c]
    ax[2].imshow(ov); ax[2].set_title("C. Raman chemical ID overlay")
    from matplotlib.patches import Patch
    ax[2].legend(handles=[Patch(color=v, label=k) for k, v in colmap.items()], loc="lower right", fontsize=7)
    for a in ax:
        a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_raman(spec_examples, conf, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(WAVENUMBERS, LIB_API, color="#1f77b4", label="API library")
    ax[0].plot(WAVENUMBERS, LIB_EXC - 0, color="#e69f00", label="Excipient library")
    for name, s, c in spec_examples:
        ax[0].plot(WAVENUMBERS, s / max(s.max(), 1e-9) - 1.3, color=c, lw=.8, label=f"example: {name}")
    ax[0].set_xlabel("Raman shift (cm$^{-1}$)"); ax[0].set_ylabel("Normalised intensity"); ax[0].legend(fontsize=7)
    ax[0].set_title("A. Library and example particle spectra")
    im = ax[1].imshow(conf.values, cmap="Blues")
    ax[1].set_xticks(range(conf.shape[1])); ax[1].set_xticklabels(conf.columns)
    ax[1].set_yticks(range(conf.shape[0])); ax[1].set_yticklabels(conf.index)
    ax[1].set_xlabel("Raman classification"); ax[1].set_ylabel("True identity")
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            ax[1].text(j, i, int(conf.values[i, j]), ha="center", va="center",
                       color="white" if conf.values[i, j] > conf.values.max() / 2 else "black")
    ax[1].set_title("B. Chemical ID confusion matrix (all particles)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_psd(parts, lots, path):
    api = parts[parts.raman_class == "API"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    bins = np.linspace(0, api.ecd_um.quantile(0.995), 45)
    for arm, c in [("Reference", C_REF), ("Test", C_TST)]:
        a = api[api.arm == arm]
        ax[0].hist(a.ecd_um, bins=bins, histtype="stepfilled", alpha=.35, color=c, density=True, label=arm)
        ax[0].hist(a.ecd_um, bins=bins, histtype="step", color=c, density=True)
        x = np.sort(a.ecd_um); ax[1].plot(x, np.arange(1, len(x) + 1) / len(x), color=c, label=arm)
    ax[0].set_xlabel("API particle ECD (\u00b5m)"); ax[0].set_ylabel("Density"); ax[0].legend()
    ax[0].set_title("A. API size distribution (number-based)")
    ax[1].set_xlabel("API particle ECD (\u00b5m)"); ax[1].set_ylabel("Cumulative fraction"); ax[1].legend()
    ax[1].set_title("B. Cumulative distribution")
    ax[2].axis("off")
    ax2 = fig.add_subplot(1, 3, 3)
    pos = 0
    for metric, col in [("D10_um", "D10"), ("D50_um", "D50"), ("D90_um", "D90")]:
        for k, (arm, c) in enumerate([("Reference", C_REF), ("Test", C_TST)]):
            v = lots[lots.arm == arm][metric]
            ax2.boxplot(v, positions=[pos + k * 0.8], widths=.6, patch_artist=True,
                        boxprops=dict(facecolor=c, alpha=.5), medianprops=dict(color="k"))
            ax2.scatter(np.full(len(v), pos + k * 0.8), v, color=c, s=14, zorder=3)
        pos += 2.5
    ax2.set_xticks([0.4, 2.9, 5.4]); ax2.set_xticklabels(["D10", "D50", "D90"])
    ax2.set_ylabel("Lot-level value (\u00b5m)"); ax2.set_title("C. Lot-level D10 / D50 / D90 (blue=Ref, orange=Test)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_morph(parts, path):
    api = parts[parts.raman_class == "API"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for arm, c in [("Reference", C_REF), ("Test", C_TST)]:
        a = api[api.arm == arm]
        ax[0].hist(a.circularity, bins=40, range=(0.4, 1), alpha=.45, color=c, density=True, label=arm)
        ax[1].hist(a.aspect_ratio, bins=40, range=(1, 3), alpha=.45, color=c, density=True, label=arm)
        ax[2].hist(a.solidity, bins=40, range=(0.8, 1), alpha=.45, color=c, density=True, label=arm)
    for a_, t in zip(ax, ["Circularity, 4\u03c0A/P\u00b2 (-)", "Aspect ratio, major/minor (-)", "Solidity (-)"]):
        a_.set_xlabel(t); a_.legend()
    ax[0].set_ylabel("Density")
    fig.suptitle("API particle morphology")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_be(be, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = {"D10_um": "D10 (\u00b5m)", "D50_um": "D50 (\u00b5m)", "D90_um": "D90 (\u00b5m)", "Span": "Span (-)",
              "mean_circularity": "Mean circularity (-)", "mean_aspect_ratio": "Mean aspect ratio (-)"}
    for i, r in be.reset_index(drop=True).iterrows():
        c = "#2a9d3f" if r.bioequivalent else "#c0392b"
        ax.plot([r.ci90_low_pct, r.ci90_high_pct], [i, i], color=c, lw=3)
        ax.plot(r.ratio_pct, i, "o", color="k")
    ax.axvline(100, color="gray", ls=":"); ax.axvline(80, color="k", ls="--"); ax.axvline(125, color="k", ls="--")
    ax.set_yticks(range(len(be))); ax.set_yticklabels([labels[m] for m in be.metric]); ax.invert_yaxis()
    ax.set_xlabel("Test / Reference geometric mean ratio (%) with 90% CI")
    ax.set_title("Bioequivalence forest plot (limits 80.00-125.00%)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
# 6. PDF report
# --------------------------------------------------------------------------- #
def build_report(path, outdir, scenario, be, lots, parts, conf, val, extra):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                    Image, PageBreak, KeepTogether)

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(fdir, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(fdir, "DejaVuSans-Bold.ttf")))
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                            title="MDRS Bioequivalence Analysis", author="Automated pipeline")
    W = A4[0] - 4 * cm
    S = []

    def tbl(data, widths=None, hdr=True):
        t = Table(data, colWidths=widths, repeatRows=1)
        st = [("FONTNAME", (0, 0), (-1, -1), "DejaVu"), ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), .3, colors.grey),
              ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        if hdr:
            st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")), ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold")]
        t.setStyle(TableStyle(st)); return t

    def img(name, width=W):
        from PIL import Image as PI
        p = os.path.join(outdir, "figures", name)
        w, h = PI.open(p).size
        return Image(p, width=width, height=width * h / w)

    size = be[be.metric.isin(["D10_um", "D50_um", "D90_um", "Span"])]
    overall = bool(size.bioequivalent.all())
    short = {"D10_um": "D10", "D50_um": "D50", "D90_um": "D90", "Span": "Span"}

    def join(names):
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    failed = [short[m] for m in size[~size.bioequivalent].metric]
    if overall:
        verdict = ("The test product met the predefined bioequivalence acceptance criteria, as the 90% confidence "
                   "intervals for D10, D50, D90 and Span were contained within the acceptance limits of 80.00%-125.00%.")
    else:
        verdict = ("The test product did not meet the predefined bioequivalence acceptance criteria because the 90% "
                   f"confidence intervals for {join(failed)} fell outside the acceptance limits of 80.00%-125.00%.")

    S += [Paragraph("Morphologically-Directed Raman Spectroscopy (MDRS) Bioequivalence Analysis", ss["Title"]),
          Paragraph(f"Generic (Test) vs Reference nasal suspension, API particle size and shape &mdash; "
                    f"<b>scenario: {scenario}</b> (synthetic data)", ss["Heading3"]),
          Spacer(1, 6),
          Paragraph("<b>Important:</b> all images and spectra in this report are <b>simulated</b> with known ground truth to "
                    "demonstrate the workflow. The pass/fail outcome illustrates the method; it is not evidence about any real product, "
                    "and the pipeline is not a validated regulatory tool.", small),
          Spacer(1, 8),
          Paragraph("1. Summary", ss["Heading2"]),
          Paragraph(f"{N_LOTS} lots per arm x {N_FOV} fields of view ({IMG_SIZE}x{IMG_SIZE} px at {PIXEL_UM} \u00b5m/px) were analysed; "
                    f"{len(parts):,} particles were detected, of which {int((parts.raman_class=='API').sum()):,} were assigned to the API by "
                    f"Raman correlation (r &ge; {RAMAN_R_THRESHOLD}). <b>{verdict}</b> "
                    "(Simulated data; outcome demonstrates the workflow only.)", body),
          Spacer(1, 6)]

    S += [Paragraph("2. Method", ss["Heading2"]),
          Paragraph("<b>Imaging &amp; segmentation.</b> Illumination is flattened by dividing by a large Gaussian background; "
                    "particles are separated by Otsu thresholding (dark-on-bright), small-object removal (the MATLAB "
                    "<i>bwareaopen</i>), hole filling (<i>imfill</i>) and a distance-transform watershed to split touching particles. "
                    "Particles touching the image border are discarded. <br/>"
                    "<b>Morphology.</b> Equivalent circular diameter (ECD = 2*sqrt(A/pi)), circularity = 4*pi*A/P<super>2</super> "
                    "(capped at 1, as in the MATLAB outline), aspect ratio, eccentricity and solidity are computed per particle "
                    "(<i>regionprops</i>).<br/>"
                    "<b>Raman chemical ID.</b> One spectrum per particle is simulated (quadratic baseline, noise, signal scaling with "
                    "particle size). After baseline removal, the Pearson correlation to API and excipient library spectra assigns the "
                    "class; particles below r = 0.70 are 'Unassigned'.<br/>"
                    "<b>Size metrics.</b> Per lot, number-based D10/D50/D90 and Span = (D90-D10)/D50 are computed on API-classified "
                    "particles only, together with mean circularity and aspect ratio.<br/>"
                    "<b>Statistics.</b> With the lot as the experimental unit (to avoid pseudoreplication), the Test/Reference ratio of "
                    "geometric means and its 90% Welch confidence interval are computed on the log scale; bioequivalence requires the "
                    "interval to lie within 80-125%.", body),
          Spacer(1, 6)]

    S.append(img("fig1_segmentation.png")); S.append(Paragraph("Figure 1. Segmentation and Raman-based chemical identification of an example field.", small))
    S.append(PageBreak())

    S.append(Paragraph("3. Chemical identification (Raman)", ss["Heading2"]))
    S.append(img("fig2_raman.png"))
    acc = val["raman_accuracy"]
    S.append(Paragraph(f"Figure 2. Among particles whose true identity is API or excipient, {100*acc:.1f}% were classified correctly; "
                       f"{100*val['unassigned_frac']:.1f}% were left unassigned (mostly small, low-signal particles).", small))
    S.append(Spacer(1, 8))
    S.append(Paragraph("4. Particle size distribution", ss["Heading2"]))
    S.append(img("fig3_psd.png"))
    S.append(Paragraph("Figure 3. Pooled API size distributions and lot-level D10/D50/D90 (\u00b5m).", small))
    S.append(PageBreak())

    S.append(Paragraph("5. Particle morphology", ss["Heading2"]))
    S.append(img("fig4_morphology.png"))
    S.append(Paragraph("Figure 4. Shape descriptors of API-classified particles.", small))
    S.append(Spacer(1, 8))

    S.append(Paragraph("6. Bioequivalence results", ss["Heading2"]))
    nice = {"D10_um": "D10 (\u00b5m)", "D50_um": "D50 (\u00b5m)", "D90_um": "D90 (\u00b5m)", "Span": "Span (-)",
            "mean_circularity": "Mean circularity (-)", "mean_aspect_ratio": "Mean aspect ratio (-)"}
    data = [["Metric (unit)", "Test (GM)", "Reference (GM)", "Ratio (%)", "90% CI (%)", "Within limits?"]]
    for _, r in be.iterrows():
        data.append([nice[r.metric], f"{r.test_gm:.3f}", f"{r.ref_gm:.3f}", f"{r.ratio_pct:.1f}",
                     f"{r.ci90_low_pct:.1f} - {r.ci90_high_pct:.1f}", "Yes" if r.bioequivalent else "NO"])
    t = tbl(data, [3.9*cm, 2.2*cm, 2.6*cm, 1.9*cm, 3.0*cm, 3.4*cm])
    for i, (_, r) in enumerate(be.iterrows(), start=1):
        t.setStyle(TableStyle([("TEXTCOLOR", (5, i), (5, i), colors.HexColor("#1b7f32") if r.bioequivalent else colors.HexColor("#b00020"))]))
    S += [t, Spacer(1, 6), img("fig5_forest.png", W * 0.8),
          Paragraph("Figure 5. Forest plot of Test/Reference ratios (green = inside limits, red = outside).", small), Spacer(1, 6)]

    S.append(Paragraph(f"<b>Descriptive distribution comparison (pooled API particles):</b> two-sample KS statistic = "
                       f"{extra['ks_stat']:.3f} (p = {extra['ks_p']:.2g}); Wasserstein distance on ln(ECD) = {extra['wass']:.3f}. "
                       "With thousands of particles the KS p-value flags even trivial differences, so it is reported for information only "
                       "and is not a BE criterion.", body))
    S.append(Spacer(1, 6))

    S.append(Paragraph("7. Pipeline validation against ground truth", ss["Heading2"]))
    S.append(tbl([["Check", "Unit", "Result"],
                  ["Particles detected / true particles present (interior)", "%", f"{val['detect_rate']*100:.1f}"],
                  ["Chemical identification accuracy (API / excipient)", "%", f"{val['raman_accuracy']*100:.1f}"],
                  ["True API median ECD, pooled", "\u00b5m", f"{val['true_median']:.2f}"],
                  ["Measured API median ECD, pooled, Raman-classified", "\u00b5m", f"{val['meas_median']:.2f}"],
                  ["Relative bias of measured median", "%", f"{val['bias_pct']:+.1f}"]], [10*cm, 2*cm, 4*cm]))
    S.append(Spacer(1, 4))
    ok = abs(val["bias_pct"]) <= 10
    S.append(Paragraph(
        f"<b>Interpretation.</b> The observed bias of {val['bias_pct']:+.1f}% "
        + ("indicates acceptable agreement between measured and ground-truth particle-size distributions for a simulated workflow "
           "demonstration (pre-specified informal tolerance of &plusmn;10%). "
           if ok else
           "exceeds the pre-specified informal tolerance of &plusmn;10%; thresholds and the minimum detectable size should be reviewed "
           "before the workflow is used for any quantitative purpose. ")
        + f"The positive bias is expected because optical blur enlarges apparent particle edges and the smallest particles fall below "
          f"the detection or Raman-assignment limit, so the measured distribution is truncated at the low end. Particle detection was "
          f"{val['detect_rate']*100:.1f}% and Raman identification accuracy {val['raman_accuracy']*100:.1f}%. This validation is "
          "specific to simulated data and does not constitute method validation for regulatory use.", body))
    S.append(Spacer(1, 8))

    S.append(Paragraph("8. Lot-level data", ss["Heading2"]))
    d = [["Arm", "Lot (-)", "n API (count)", "D10 (\u00b5m)", "D50 (\u00b5m)", "D90 (\u00b5m)", "Span (-)", "Circ. (-)", "AR (-)"]]
    for _, r in lots.iterrows():
        d.append([r.arm, int(r.lot), int(r.n_api), f"{r.D10_um:.2f}", f"{r.D50_um:.2f}", f"{r.D90_um:.2f}",
                  f"{r.Span:.2f}", f"{r.mean_circularity:.3f}", f"{r.mean_aspect_ratio:.2f}"])
    S.append(tbl(d, [2.4*cm, 1.4*cm, 2.2*cm] + [1.7*cm] * 6))
    S.append(Spacer(1, 8))

    S.append(Paragraph("9. Limitations and next steps", ss["Heading2"]))
    S.append(Paragraph(
        "&bull; Simulated data: real images include out-of-focus particles, agglomerates, partial dissolution, and instrument-specific "
        "optics; thresholds must be validated per instrument.<br/>"
        "&bull; The ratio-of-geometric-means / 80-125% rule is a simple illustration of average BE. Regulatory submissions for nasal sprays "
        "use the approach and metrics agreed with the agency (e.g. product-specific guidance, population BE for distribution metrics, "
        "number of lots and sampling plans), which should be implemented and validated separately.<br/>"
        "&bull; Number-based sizing from imaging is sensitive to the lower detection limit; consider volume-weighted metrics and "
        "sensitivity analysis on the minimum area.<br/>"
        "&bull; Raman classification here uses Pearson correlation only; real MDRS often adds spectral pre-processing, mixture handling and "
        "polymorph-specific libraries.", body))
    S.append(Spacer(1, 8))
    S.append(Paragraph("10. Conclusion", ss["Heading2"]))
    S.append(Paragraph(
        "The synthetic MDRS workflow detected, classified and quantified API particles within simulated nasal suspension images "
        f"(Raman identification accuracy {val['raman_accuracy']*100:.1f}%; median-size bias {val['bias_pct']:+.1f}%). "
        + ("Statistical comparison showed that the 90% confidence intervals for D10, D50, D90 and Span were within the predefined "
           "acceptance limits of 80.00%-125.00%, resulting in an equivalent outcome under the simulated conditions. "
           if overall else
           f"Statistical comparison showed that the particle-size metrics {join(failed)} were outside the predefined bioequivalence "
           "acceptance limits of 80.00%-125.00%, resulting in a non-equivalent outcome under the simulated conditions. ")
        + "The study demonstrates how image analysis, Raman classification and statistical evaluation can be integrated within a "
          "Python-based framework to support pharmaceutical particle characterization and bioequivalence investigations. "
          "Application to real product data would require instrument-specific method validation and an agency-agreed statistical "
          "approach.", body))
    doc.build(S)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["equivalent", "different"], default="equivalent")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    outdir = a.outdir or f"results_{a.scenario}"
    for sub in ("figures", "data", "images"):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    ref, test = scenario_params(a.scenario)

    all_parts, truth_rows, example, spec_examples = [], [], None, []
    all_spec_cls = []
    for arm_p in (ref, test):
        for lot in range(1, N_LOTS + 1):
            lot_shift = float(np.exp(rng.normal(0, 0.035)))          # lot-to-lot variability
            for fov in range(1, N_FOV + 1):
                img, truth_type, truth = simulate_fov(rng, arm_p, lot_shift)
                labels = segment(img)
                df = measure_particles(labels, truth_type)
                df, spec = classify_raman(df, rng)
                df.insert(0, "fov", fov); df.insert(0, "lot", lot); df.insert(0, "arm", arm_p.name)
                all_parts.append(df)
                truth.insert(0, "fov", fov); truth.insert(0, "lot", lot); truth.insert(0, "arm", arm_p.name)
                truth_rows.append(truth)
                if lot == 1 and fov == 1:
                    skio.imsave(os.path.join(outdir, "images", f"{arm_p.name}_lot1_fov1.png"), img_as_ubyte(img), check_contrast=False)
                    if arm_p.name == "Test":
                        example = (img, labels, df)
                        for k, c in [("API", "#1f77b4"), ("Excipient", "#e69f00")]:
                            idx = np.where((df.raman_class == k) & (df.area_px > 80))[0]
                            if len(idx):
                                spec_examples.append((k, spec[idx[0]] - np.median(spec[idx[0]]), c))
    parts = pd.concat(all_parts, ignore_index=True)
    truth = pd.concat(truth_rows, ignore_index=True)

    # Lot-level metrics and BE
    lots = parts.groupby(["arm", "lot"]).apply(lot_metrics).reset_index()
    be = be_table(lots)

    # Descriptive distribution comparison
    api = parts[parts.raman_class == "API"]
    ta, ra = api[api.arm == "Test"].ecd_um, api[api.arm == "Reference"].ecd_um
    ks = stats.ks_2samp(ta, ra)
    extra = dict(ks_stat=ks.statistic, ks_p=ks.pvalue, wass=stats.wasserstein_distance(np.log(ta), np.log(ra)))

    # Validation against ground truth
    known = parts[parts.true_kind.isin([1, 2])]
    conf = pd.crosstab(known.true_kind.map({1: "API", 2: "Excipient"}), known.raman_class)
    for c in ["API", "Excipient", "Unassigned"]:
        if c not in conf.columns:
            conf[c] = 0
    conf = conf[["API", "Excipient", "Unassigned"]]
    acc = ((known.true_kind == 1) & (known.raman_class == "API")).sum() + ((known.true_kind == 2) & (known.raman_class == "Excipient")).sum()
    n_true_interior = len(truth)
    true_api = truth[truth.kind == "API"].true_ecd_um
    val = dict(raman_accuracy=acc / len(known), unassigned_frac=(known.raman_class == "Unassigned").mean(),
               detect_rate=len(known) / n_true_interior,
               true_median=true_api.median(), meas_median=api.ecd_um.median(),
               bias_pct=100 * (api.ecd_um.median() / true_api.median() - 1))

    # Save data
    parts.drop(columns=["true_kind"]).to_csv(os.path.join(outdir, "data", "particles.csv"), index=False, float_format="%.5g")
    truth.to_csv(os.path.join(outdir, "data", "ground_truth_particles.csv"), index=False, float_format="%.5g")
    lots.to_csv(os.path.join(outdir, "data", "lot_summary.csv"), index=False, float_format="%.5g")
    be.to_csv(os.path.join(outdir, "data", "bioequivalence_results.csv"), index=False, float_format="%.5g")
    conf.to_csv(os.path.join(outdir, "data", "raman_confusion_matrix.csv"))

    # Figures + report
    fd = os.path.join(outdir, "figures")
    fig_segmentation(example, os.path.join(fd, "fig1_segmentation.png"))
    fig_raman(spec_examples, conf, os.path.join(fd, "fig2_raman.png"))
    fig_psd(parts, lots, os.path.join(fd, "fig3_psd.png"))
    fig_morph(parts, os.path.join(fd, "fig4_morphology.png"))
    fig_be(be, os.path.join(fd, "fig5_forest.png"))
    report = os.path.join(outdir, f"MDRS_BE_report_{a.scenario}.pdf")
    build_report(report, outdir, a.scenario, be, lots, parts, conf, val, extra)

    print(f"Scenario: {a.scenario}")
    print(be.round(3).to_string(index=False))
    print({k: round(float(v), 4) for k, v in val.items()})
    print("Report:", report)


if __name__ == "__main__":
    main()
