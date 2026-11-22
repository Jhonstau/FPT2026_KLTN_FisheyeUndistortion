"""
Report section on PolarCurveNet (architecture, output, loss, training, results) as a Word file.

Writes the four figures to out/polar_report/ and the document to <repo root>/PolarCurveNet_report_section.docx.
Key numbers are asserted against the run outputs, so a stale value stops the build.

Usage
-----
    python scripts/_tools/polar_report_docx.py --data D:/kltn_tmp/eval_data --cpu-bench out/polar_report/bench_cpu.json   (from scripts/_tools/bench_cpu_all.py)

Style rules for this report: full names (no px, vs, CPU...), formulas only where they carry the method,
loss and metrics in words, no italics, no arrows in the text, measured facts only.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
FISH = ROOT / "FisheyeDistortion"
sys.path.insert(0, str(FISH / "scripts"))
import model_polar as mp

KOUT = FISH / "models" / "kout"
RUN5 = KOUT / "fisheye-polar-w1-v3d"
FIGS = FISH / "out" / "polar_report"
OUT_DOC = ROOT / "PolarCurveNet_report_section.docx"
EXAMPLE = "pb1_004845.jpg"          # Poly Haven urban_courtyard_02
ORANGE, BLUE, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#1f1f1f", "#5f5f5f", "#e3e3e3"
FONT = "Times New Roman"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#9a9a9a",
                     "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False})


# ---------- numbers ----------
def lens_curve(th, k, f):
    t2 = th * th
    return f * th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def theta_limit(k, f, n=256, cap=1.75):
    t = np.linspace(0, cap, n)
    r = lens_curve(t, k, f)
    ok = np.cumprod(np.r_[True, r[1:] > r[:-1]]).astype(bool) & (r <= 320)
    return t[np.flatnonzero(ok)[-1]]


def check_numbers(data):
    """Everything the text states as a measurement that can be recomputed from files."""
    m = json.loads((RUN5 / "metrics.json").read_text())
    assert m["best_epoch"] == 139 and round(m["best_val_px"], 2) == 4.77
    assert m["config"]["epochs"] == 150 and m["config"]["ls_fp32"] is True
    t = m["results"]["test"]
    assert t["n"] == 4480 and round(t["grid_px_mean"], 2) == 4.66
    assert [round(t["r2"][k], 1) for k in ("k1", "k2")] == [-8.6, -3.9]
    assert [round(t["r2"][k]) for k in ("k3", "k4")] == [-45, -128] and round(t["r2"]["fx"], 2) == 0.81
    net = mp.PolarCurveNet(1.0)
    n = lambda x: sum(p.numel() for p in x.parameters())
    assert (n(net), n(net.features), n(net.radial), n(net.head)) == (327316, 25096, 169472, 132748)
    h = pd.read_csv(RUN5 / "history.csv")
    assert round(h.train_px.iloc[-1], 2) == 3.83 and len(h) == 150
    ev = json.loads((KOUT / "fisheye-v3-eval2" / "eval.json").read_text())["results"]
    assert {r["n"] for r in ev if r["test"] == "D test, unseen places"} == {4230}
    for seed, best in (("seed1", 134), ("seed2", 141)):
        assert json.loads((KOUT / f"fisheye-polar-w1-v3d-{seed}" / "metrics.json").read_text())["best_epoch"] == best
    for run in ("fisheye-tinyvit-21m-v3-d", "fisheye-dinov2-s14-v3-d"):
        assert json.loads((KOUT / run / "metrics.json").read_text())["config"]["loss"] == "curv"
    for run in ("fisheye-tinyvit-5m-v3-d", "fisheye-tinycnn-224-v3-d"):
        assert json.loads((KOUT / run / "metrics.json").read_text())["config"]["loss"] == "huber"

    sizes = {}
    for s in ("train", "val", "test"):
        lab = pd.read_csv(Path(data) / "D" / f"labels_{s}.csv")
        assert (lab.cx == 320).all() and (lab.cy == 320).all() and (lab.fx == lab.fy).all()
        sizes[s] = lab.kind.value_counts().to_dict()
    assert sizes["train"] == {"flat": 44930, "pano_square": 16016}, sizes
    assert sum(sizes["val"].values()) == 4574 and sizes["test"] == {"flat": 2520, "pano_square": 1960}

    # fitted polynomial: where it stops rising, inside the range the loss covers
    d = pd.read_csv(RUN5 / "predictions_test.csv")
    th = np.radians(np.linspace(0.05, 100.27, 2006))
    fold, first, past90 = 0, [], 0
    for _, row in d.iterrows():
        pr = lens_curve(th, [row[f"pred_k{i}"] for i in range(1, 5)], row.pred_fx)
        tr = lens_curve(th, [row[f"true_k{i}"] for i in range(1, 5)], row.true_fx)
        ok = np.r_[True, np.diff(tr) > 0] & (tr <= 320)
        lim = (len(ok) if ok.all() else ok.argmin()) - 1
        dn = np.diff(pr) <= 0
        if dn.any():
            first.append(np.degrees(th[dn.argmax()]))
        fold += dn[:lim].any()
        past90 += np.degrees(th[lim]) > 90
    assert fold == 294 and past90 / len(d) > 0.73, (fold, past90)
    print(f"checks passed; fold {fold} ({fold / len(d):.1%}), first turn >= {min(first):.1f} deg, "
          f"past 90 deg {past90 / len(d):.1%}")
    return {"fold": fold, "first": min(first), "past90": past90 / len(d)}


# ---------- figures ----------
def fig_polar(img):
    a_deg, rad = 300.0, 190.0
    p = mp.to_polar(img)
    fig, ax = plt.subplots(1, 2, figsize=(4.9, 2.4), gridspec_kw={"width_ratios": [1.0, 0.86]})
    ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    t = np.linspace(0, 2 * np.pi, 400)
    ax[0].plot(320 + rad * np.cos(t), 320 + rad * np.sin(t), color=ORANGE, lw=1.6)
    a = math.radians(a_deg)
    ax[0].plot([320, 320 + 320 * math.cos(a)], [320, 320 + 320 * math.sin(a)], color=BLUE, lw=1.6)
    ax[0].plot(320, 320, "o", ms=3.5, color="white", mec=INK, mew=0.5)
    ax[0].set_title("Fisheye frame (640 × 640 pixels)", fontsize=7, color=INK, loc="left")
    ax[0].axis("off")
    ax[1].imshow(p, cmap="gray", extent=[0, 320, 360, 0], aspect="auto", vmin=0, vmax=255)
    ax[1].axvline(rad, color=ORANGE, lw=1.6, label="Circle around the centre")
    ax[1].axhline(a_deg, color=BLUE, lw=1.6, label="Line from the centre to the rim")
    ax[1].set_xlabel("Distance from the centre (pixels)")
    ax[1].set_ylabel("Angle around the centre (degrees)")
    ax[1].set_yticks(range(0, 361, 90))
    ax[1].set_title("Angle–radius image (512 × 256)", fontsize=7, color=INK, loc="left")
    ax[1].spines[["top", "right"]].set_visible(True)
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    fig.savefig(FIGS / "fig_polar_input.png", dpi=250)
    plt.close(fig)


def fig_arch():
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    ax.set_xlim(0, 6.3); ax.set_ylim(0, 3.3); ax.axis("off")
    w, h, gap = 1.1, 0.98, 0.2
    xs = [i * (w + gap) for i in range(5)]
    y1, y2 = 2.2, 0.62
    style = {"train": ("#fbe3d9", ORANGE, "-"), "fixed": ("#efefef", "#7d7d7d", "-"),
             "io": ("white", INK, "-"), "loss": ("white", BLUE, "--")}

    def box(x, y, title, shape, kind):
        fill, edge, ls = style[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fill, ec=edge,
                                    lw=0.9, ls=ls))
        ax.text(x + w / 2, y + h - 0.09, title, ha="center", va="top", fontsize=6.9, color=INK, linespacing=1.15)
        ax.text(x + w / 2, y + 0.08, shape, ha="center", va="bottom", fontsize=6.7, color=MUTED, linespacing=1.1)

    def link(a, b, color=INK, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color, ls=ls,
                                     shrinkA=0, shrinkB=0))

    top = [("Fisheye frame", "3 × 640 × 640", "io"),
           ("Polar\nresampling,\ngreyscale", "1 × 512 × 256", "fixed"),
           ("Stem and six\ndepthwise\nseparable blocks", "96 × 8 × 64", "train"),
           ("Mean and\nmaximum over\nangle", "192 × 64", "fixed"),
           ("Three one-\ndimensional\nconvolutions", "64 × 16", "train")]
    for x, b in zip(xs, top):
        box(x, y1, *b)
    for i in range(4):
        link((xs[i] + w, y1 + h / 2), (xs[i + 1], y1 + h / 2))
    bottom = [("Grid error\nagainst the true\nlens (training)", "one value", "loss"),
              ("Lens: focal\nlength and\nk1 to k4", "5 values", "io"),
              ("Fixed least-\nsquares layer", "5 coefficients", "fixed"),
              ("Cumulative sum\nof positive\nsteps", "12 radii", "fixed"),
              ("Two fully\nconnected\nlayers", "12 values", "train")]
    for x, b in zip(xs, bottom):
        box(x, y2, *b)
    link((xs[4] + w / 2, y1), (xs[4] + w / 2, y2 + h))
    for i in (4, 3, 2):
        link((xs[i], y2 + h / 2), (xs[i - 1] + w, y2 + h / 2))
    link((xs[1], y2 + h / 2), (xs[0] + w, y2 + h / 2), BLUE, "--")
    lx = 0.0
    for kind, label in (("train", "Trainable"), ("fixed", "No trainable weights"), ("io", "Input and output"),
                        ("loss", "Training only")):
        fill, edge, ls = style[kind]
        ax.add_patch(FancyBboxPatch((lx, 0.14), 0.2, 0.14, boxstyle="round,pad=0,rounding_size=0.02", fc=fill, ec=edge,
                                    lw=0.9, ls=ls))
        ax.text(lx + 0.27, 0.21, label, va="center", fontsize=7, color=INK)
        lx += 0.42 + 0.075 * len(label)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIGS / "fig_architecture.png", dpi=300)
    plt.close(fig)


def fig_curve(img, lab):
    net = mp.load(RUN5 / "best.pt")
    x = mp.normalise(mp.to_polar(img)[None])
    with torch.no_grad():
        radii = net.radii(x)[0].double().numpy()
        c = net(x)[0].double().numpy()
    k, f = lab[["k1", "k2", "k3", "k4"]].to_numpy(float), float(lab.fx)
    lim = theta_limit(k, f)
    th = lim * (np.arange(32) + 0.5) / 32
    pw = lambda t: np.stack([t ** (2 * i + 1) for i in range(5)], -1)
    r_pred, r_true = pw(th) @ c, lens_curve(th, k, f)
    err = r_pred - r_true
    fine = np.linspace(0, lim, 300)
    deg = np.degrees
    print(f"example: limit {deg(lim):.1f} deg, grid error {np.abs(err).mean():.2f} pixels")
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.65))
    ax[0].plot(deg(fine), lens_curve(fine, k, f), color=BLUE, lw=2, label="True lens curve")
    ax[0].plot(deg(fine), pw(fine) @ c, color=ORANGE, lw=1.4, ls="--", label="Fitted polynomial")
    ax[0].plot(deg(mp.TH_OUT.numpy()), radii, "o", ms=4, color=ORANGE, mec="white", mew=0.6, label="Twelve predicted radii")
    ax[0].set_xlabel("Ray angle from the optical axis (degrees)")
    ax[0].set_ylabel("Image radius (pixels)")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    ax[1].bar(deg(th), err, width=deg(lim) / 32 * 0.72, color=ORANGE)
    ax[1].axhline(0, color="#7d7d7d", lw=0.7)
    ax[1].set_xlabel("Ray angle from the optical axis (degrees)")
    ax[1].set_ylabel("Predicted minus true radius (pixels)")
    ax[1].text(0.03, 0.07, f"Mean absolute difference: {np.abs(err).mean():.2f} pixels", transform=ax[1].transAxes,
               va="bottom", fontsize=7, color=INK)
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig_curve_and_loss.png", dpi=250)
    plt.close(fig)
    return float(np.abs(err).mean()), float(deg(lim))


def fig_training():
    h = pd.read_csv(RUN5 / "history.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ax.plot(h.epoch, h.val_px, color=ORANGE, lw=1.0, label="Validation")
    ax.plot(h.epoch, h.train_px, color=INK, lw=1.4, ls="--", label="Training (augmented images)")
    b = h.loc[h.val_px.idxmin()]
    ax.plot(b.epoch, b.val_px, "o", ms=6, color=ORANGE, mec="white", mew=0.8)
    ax.annotate(f"Best epoch {int(b.epoch)}: {b.val_px:.2f} pixels", (b.epoch, b.val_px), (b.epoch - 4, 7.4),
                ha="right", fontsize=7, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    ax.set_ylim(3, 15); ax.set_xlim(0, 152)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Mean grid error (pixels)")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_training.png", dpi=250)
    plt.close(fig)


# ---------- Word helpers ----------
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_RF = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'


def mr(t, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f'<m:r>{sty}{_RF}<m:t xml:space="preserve">{t}</m:t></m:r>'


def msup(b, e):
    return f"<m:sSup><m:e>{b}</m:e><m:sup>{e}</m:sup></m:sSup>"


def msub(b, s):
    return f"<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>"


def msubsup(b, s, e):
    return f"<m:sSubSup><m:e>{b}</m:e><m:sub>{s}</m:sub><m:sup>{e}</m:sup></m:sSubSup>"


def msum(lo, hi, body):
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
            f"<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>")


def omath(body):
    return parse_xml(f'<m:oMath xmlns:m="{M}" xmlns:w="{W}">{body}</m:oMath>')


class Report:
    def __init__(self):
        self.doc = Document()
        s = self.doc.sections[0]
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
        self.text_w = s.page_width - s.left_margin - s.right_margin
        self.n_fig = self.n_tab = self.n_eq = 0
        st = self.doc.styles
        self._font(st["Normal"], 11.5, False)
        st["Normal"].paragraph_format.space_after = Pt(7)
        st["Normal"].paragraph_format.line_spacing = 1.12
        self._font(st["Title"], 18, True)
        pb = st["Title"].element.find(qn("w:pPr")).find(qn("w:pBdr"))
        if pb is not None:
            pb.getparent().remove(pb)
        st["Title"].paragraph_format.space_after = Pt(10)
        self._font(st["Heading 1"], 13.5, True)
        st["Heading 1"].paragraph_format.space_before = Pt(14)
        st["Heading 1"].paragraph_format.space_after = Pt(5)
        self._font(st["Heading 2"], 11.5, True)
        st["Heading 2"].paragraph_format.space_before = Pt(9)
        st["Heading 2"].paragraph_format.space_after = Pt(3)
        self._font(st["Caption"], 10, False)
        st["Caption"].paragraph_format.space_after = Pt(9)
        self._font(st["List Bullet"], 11.5, False)
        st["List Bullet"].paragraph_format.space_after = Pt(3)
        self._page_number()

    @staticmethod
    def _font(style, size, bold):
        style.font.name, style.font.size, style.font.bold, style.font.italic = FONT, Pt(size), bold, False
        style.font.color.rgb = RGBColor(0, 0, 0)
        rf = style.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            rf.attrib.pop(qn(f"w:{a}"), None)
        for a in ("ascii", "hAnsi", "eastAsia", "cs"):
            rf.set(qn(f"w:{a}"), FONT)

    def _page_number(self):
        p = self.doc.sections[0].footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if kind:
                e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind)
            else:
                e = OxmlElement("w:instrText"); e.text = txt
            r._r.append(e)
        r.font.size = Pt(10)

    @staticmethod
    def runs(p, text, size=None, bold=None):
        """~x~ is subscript, ^x^ superscript."""
        for part in re.split(r"(~[^~]+~|\^[^^]+\^)", text):
            if not part:
                continue
            r = p.add_run(part[1:-1] if part[0] in "~^" and len(part) > 2 else part)
            if part[0] == "~":
                r.font.subscript = True
            elif part[0] == "^":
                r.font.superscript = True
            if size:
                r.font.size = Pt(size)
            if bold is not None:
                r.font.bold = bold
        return p

    def h1(self, t):
        self.doc.add_heading(t, 1)

    def h2(self, t):
        self.doc.add_heading(t, 2)

    def p(self, text):
        p = self.runs(self.doc.add_paragraph(), text)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return p

    def bullets(self, items):
        for t in items:
            self.runs(self.doc.add_paragraph(style="List Bullet"), t)

    def eq(self, body):
        self.n_eq += 1
        p = self.doc.add_paragraph()
        p.paragraph_format.tab_stops.add_tab_stop(self.text_w // 2, WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(self.text_w, WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        p._p.append(omath(body))
        p.add_run(f"\t({self.n_eq})")
        return self.n_eq

    def fig(self, path, caption, alt, width=6.25):
        self.n_fig += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(3)
        pic = p.add_run().add_picture(str(path), width=Inches(width))
        pic._inline.docPr.set("descr", alt)
        c = self.runs(self.doc.add_paragraph(style="Caption"), f"Figure {self.n_fig}. {caption}")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def table(self, caption, header, rows, widths, notes=None, align_right_from=1):
        self.n_tab += 1
        c = self.runs(self.doc.add_paragraph(style="Caption"), f"Table {self.n_tab}. {caption}")
        c.paragraph_format.keep_with_next = True
        c.paragraph_format.space_after = Pt(3)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for i, row in enumerate([header] + rows):
            tr = t.rows[i]._tr.get_or_add_trPr()
            tr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                tr.append(OxmlElement("w:tblHeader"))
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j])
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = i < len(rows)
                self.runs(p, str(val), size=9.5, bold=(i == 0) or None)
                if j >= align_right_from:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i else WD_ALIGN_PARAGRAPH.CENTER
                if i == 0:
                    sh = OxmlElement("w:shd")
                    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), "E9E9E9")
                    cell._tc.get_or_add_tcPr().append(sh)
        n = self.doc.add_paragraph()
        n.paragraph_format.space_before = Pt(3)
        n.paragraph_format.space_after = Pt(9)
        if notes:
            self.runs(n, notes, size=9.5)


# ---------- the section ----------
def write(chk, ex_px, ex_lim, bench):
    R = Report()
    R.doc.add_paragraph("PolarCurveNet: Architecture, Loss and Training", style="Title")

    R.h1("1. Overview")
    R.p("PolarCurveNet is a compact convolutional neural network that estimates the lens of a fisheye camera from a "
        "single image. It has 327,316 trainable parameters and uses about 62 million multiply–accumulate operations "
        "per image. It differs in three ways from direct regression of lens parameters from a single image, as in "
        "DeepCalib [1] and in the TinyViT-21M model of this work:")
    R.bullets(["It builds the radial symmetry of the lens into its input and pooling instead of learning it from data.",
               "It predicts the lens curve instead of the individual distortion coefficients.",
               "It assumes that the principal point lies at the image centre instead of predicting it."])

    R.h1("2. Camera Model")
    R.p("The lens follows the Kannala–Brandt model [2]. A ray at angle θ from the optical axis lands at the image radius")
    th = mr("θ")
    R.eq(mr("r(θ) = f (θ + ") + msub(mr("k"), mr("1")) + msup(th, mr("3")) + mr(" + ") + msub(mr("k"), mr("2"))
         + msup(th, mr("5")) + mr(" + ") + msub(mr("k"), mr("3")) + msup(th, mr("7")) + mr(" + ")
         + msub(mr("k"), mr("4")) + msup(th, mr("9")) + mr(")"))
    R.p("where f is the focal length in pixels and k~1~ to k~4~ are the distortion coefficients. When the principal "
        "point lies at the image centre and the horizontal and vertical focal lengths are equal, the image radius "
        "depends only on θ and not on the direction of the ray around the centre. Every label in the v3 D dataset "
        "meets both conditions, with the centre at (320, 320). The lens is then fully described by the single curve r(θ).")

    R.h1("3. Polar Input")
    R.p("The 640 × 640 frame is converted to greyscale and resampled around the image centre into a polar image of "
        "512 rows and 256 columns. Rows are the angle around the centre, from 0 to 360 degrees. Columns are the distance "
        "from the centre, from 0 to 320 pixels, which gives 1.25 pixels per column. Sampling first uses 1,024 rows, which "
        "area averaging then reduces to 512. Values are scaled to the range 0 to 1, reduced by 0.45 and divided by 0.25. "
        "Image content farther than 320 pixels from the centre, in the corners of the frame, is not read.")
    R.fig(FIGS / "fig_polar_input.png",
          "A fisheye frame from the v3 D test set and the polar image read by the network. The circle maps to a column "
          "and the line from the centre maps to a row. The black band at the right lies outside the fisheye rim.",
          "Left: a circular fisheye image of a courtyard with an orange circle and a blue radial line. Right: its polar "
          "image, where the circle is a vertical line and the radial line is a horizontal line.", width=4.9)
    R.p("Figure 1 shows the mapping. A circle around the centre becomes one column. A line from the centre to the rim "
        "becomes one row, so each of the 512 rows samples the same radial curve in a different direction. A rotation of "
        "the camera about its optical axis becomes a circular shift of the rows. Esteves et al. [3] use polar resampling "
        "in the same way to turn rotation into translation.")

    R.h1("4. Network Architecture")
    R.p("Figure 2 shows the full network and Table 1 lists every stage.")
    R.fig(FIGS / "fig_architecture.png",
          "PolarCurveNet. The stages run left to right along the top row and right to left along the bottom row. The "
          "numbers in each box give the output size as channels × angle × radius, or channels × radius after pooling.",
          "Block diagram of the stages from fisheye frame to polar resampling, feature extractor, angle pooling, "
          "one-dimensional convolutions, fully connected layers, cumulative sum, least-squares layer, lens and grid error.",
          width=6.2)
    R.h2("4.1 Feature extractor")
    R.p("The feature extractor works on the two-dimensional polar image. It is a stem convolution followed by six "
        "depthwise separable blocks [4]. Each block is a 3 × 3 depthwise convolution followed by a 1 × 1 convolution, "
        "and each of the two is followed by batch normalisation and a rectified linear unit. All 3 × 3 convolutions pad "
        "circularly along the angle axis, since the first and last rows are neighbours, and with zeros along the radius "
        "axis. The strides reduce the angle axis by a factor of 64, from 512 to 8 rows, and the radius axis by a factor "
        "of 4, from 256 to 64 columns.")
    R.h2("4.2 Pooling over angle")
    R.p("The mean and the maximum over the 8 remaining rows are concatenated, which gives 192 channels at 64 radius "
        "positions. After this step the features have no angle axis left. The output is not exactly independent of "
        "camera roll, because the strided convolutions sample the rows at fixed positions, so random row shifts are also "
        "used as training augmentation (Section 7).")
    R.h2("4.3 Radial head")
    R.p("Three one-dimensional convolutions along the radius, each with kernel size 5, batch normalisation and a "
        "rectified linear unit, reduce the profile to 64 channels at 16 positions. Two fully connected layers then map "
        "these 1,024 values to 128 values and to the 12 outputs z~1~ to z~12~. The two-dimensional feature extractor "
        "holds 25,096 parameters (7.7%), the one-dimensional convolutions 169,472 (51.8%) and the fully connected "
        "layers 132,748 (40.6%).")
    rows = [["Input", "Polar image", "–", "1 × 512 × 256", "0"],
            ["Stem", "3 × 3 convolution", "2, 1", "16 × 256 × 256", "176"],
            ["Block 1", "Depthwise separable", "2, 1", "24 × 128 × 256", "608"],
            ["Block 2", "Depthwise separable", "2, 2", "32 × 64 × 128", "1,096"],
            ["Block 3", "Depthwise separable", "2, 1", "48 × 32 × 128", "1,984"],
            ["Block 4", "Depthwise separable", "2, 2", "64 × 16 × 64", "3,728"],
            ["Block 5", "Depthwise separable", "2, 1", "96 × 8 × 64", "7,040"],
            ["Block 6", "Depthwise separable", "1, 1", "96 × 8 × 64", "10,464"],
            ["Pooling", "Mean and maximum over angle", "–", "192 × 64", "0"],
            ["Radial 1", "Convolution, kernel 5", "1", "96 × 64", "92,352"],
            ["Radial 2", "Convolution, kernel 5", "2", "96 × 32", "46,272"],
            ["Radial 3", "Convolution, kernel 5", "2", "64 × 16", "30,848"],
            ["Fully connected 1", "1,024 to 128 values", "–", "128", "131,200"],
            ["Fully connected 2", "128 to 12 values", "–", "12", "1,548"],
            ["Radii", "Cumulative sum of positive steps", "–", "12", "0"],
            ["Least squares", "Fixed matrix", "–", "5", "0"],
            ["Total", "", "", "", "327,316"]]
    R.table("Stages of PolarCurveNet. Strides are given as angle, radius for the two-dimensional stages and as radius "
            "for the one-dimensional stages. Parameter counts include batch normalisation.",
            ["Stage", "Operation", "Stride", "Output size", "Parameters"], rows, [1.3, 2.3, 0.6, 1.2, 0.85],
            align_right_from=2)

    R.h1("5. Output: from Radii to the Lens")
    R.h2("5.1 Twelve radii")
    R.p("The network predicts points on the lens curve, not lens parameters. The twelve outputs become the image radii "
        "of rays at twelve fixed angles θ~j~, evenly spaced from 7.5 to 90 degrees:")
    R.eq(msub(mr("r"), mr("j")) + mr(" = 320 ") + msum(mr("i = 1"), mr("j"), mr("0.1 ") + mr("softplus", True) + mr("(")
         + msub(mr("z"), mr("i")) + mr(")")) + mr(",   j = 1, …, 12"))
    R.p("The softplus function is positive, so each radius is larger than the one before it.")
    R.h2("5.2 Fixed least-squares layer")
    R.p("Equation (1) can be written as r(θ) = c~0~ θ + c~1~ θ^3^ + c~2~ θ^5^ + c~3~ θ^7^ + c~4~ θ^9^, which is linear "
        "in the coefficients c. A fixed layer fits these coefficients to the twelve radii by least squares:")
    R.eq(mr("c = ") + msup(mr("A"), mr("+")) + mr(" r,   ") + msub(mr("A"), mr("j,i")) + mr(" = ")
         + msubsup(th, mr("j"), mr("2i + 1")) + mr(",   i = 0, …, 4"))
    R.p("where A^+^ is the pseudo-inverse of the 12 × 5 matrix A, computed once and stored, and r is the vector of the "
        "twelve radii. The layer has no trainable weights and is differentiable, so the network trains end to end "
        "through it. The lens follows directly:")
    R.eq(mr("f = ") + msub(mr("c"), mr("0")) + mr(",   ") + msub(mr("k"), mr("i")) + mr(" = ") + msub(mr("c"), mr("i"))
         + mr(" / ") + msub(mr("c"), mr("0")) + mr(",   i = 1, …, 4"))
    R.p("Predicting points on the lens and recovering the camera model in closed form by linear least squares follows "
        "AnyCalib [5], which regresses one ray per pixel. PolarCurveNet applies the same principle with twelve radii. "
        "The last layer starts with its weights scaled by 0.01 and its bias set so that the first output is the mean "
        "lens curve of the training set.")
    R.h2("5.3 Why the curve is predicted")
    R.p("The individual coefficients are not identifiable from the curve. With k~1~ fixed at its mean, refitting k~2~ to "
        "k~4~ and f reproduces every v3 lens curve within 0.08 pixels. On the v3 D test set, the coefficient of "
        "determination of the values derived by Polar run_5 (v3 D dataset) is 0.81 for f and −8.6, −3.9, −45 and −128 for "
        "k~1~ to k~4~, at a mean grid error of 4.66 pixels.")
    R.h2("5.4 Range of the constraint")
    R.p(f"The increasing order applies to the twelve radii and not to the fitted polynomial. On the 4,480 images of the "
        f"v3 D test set, the polynomial of Polar run_5 (v3 D dataset) stops increasing inside the range of the grid error "
        f"on {chk['fold']} images ({chk['fold'] / 44.8:.1f}%), and no polynomial stops increasing below "
        f"{chk['first']:.1f} degrees. The radii end at 90 degrees, while the range of the grid error extends past 90 "
        f"degrees for {chk['past90'] * 100:.1f}% of the test lenses. There the curve is the extrapolation of the polynomial.")
    R.fig(FIGS / "fig_curve_and_loss.png",
          f"Output and loss on the image of Figure 1. Left: the twelve predicted radii, the polynomial fitted to them "
          f"and the true lens curve. Right: the difference at the 32 ray angles of the grid error, from 0 to the limit "
          f"angle of {ex_lim:.1f} degrees. The mean of the absolute differences, {ex_px:.2f} pixels, is the loss of "
          f"this image.",
          "Left: predicted radii and fitted polynomial lying on the true lens curve. Right: bars of predicted minus true "
          "radius at 32 ray angles.")

    R.h1("6. Loss")
    R.p("PolarCurveNet is trained on a single term, the grid error, computed in 32-bit floating point. For each image, "
        "32 ray angles are placed at the midpoints of 32 equal intervals between 0 and the limit angle of the true lens. "
        "The limit angle is the largest angle, up to 1.75 radians (about 100 degrees), at which the true curve is still "
        "increasing and lands within 320 pixels. The grid error of the image is the mean absolute difference, in pixels, "
        "between the predicted radius and the true radius at these angles. The loss of a batch is the mean over its images.")
    R.p("The predicted radii in the loss come from the polynomial coefficients, so the gradient passes through the "
        "least-squares layer. Both lenses share the same centre and have equal horizontal and vertical focal lengths, so "
        "this value equals the mean distance between the points where the two lenses project the same grid of rays. That "
        "distance is the grid error reported for every model in this work.")
    R.p("Table 2 compares the training losses. The losses are on different scales: the loss of PolarCurveNet is in pixels, "
        "while the other losses are unitless. Models are therefore compared on the grid error and not on their loss values.")
    R.table("Training losses on the v3 D dataset. The Huber term is computed on the z-scored lens parameters.",
            ["Model", "Output", "Loss"],
            [["PolarCurveNet", "12 radii, 5 curve coefficients", "Grid error"],
             ["TinyViT-21M, DINOv2", "8 lens parameters", "Grid error divided by 10, plus 0.3 × Huber term"],
             ["TinyViT-5M, TinyCNN-224", "8 lens parameters", "Huber term only"]],
            [1.9, 2.0, 2.35], align_right_from=9)

    R.h1("7. Training")
    R.p("Table 3 gives the configuration of Polar run_5 (v3 D dataset). Polar run_6 and Polar run_7 (v3 D dataset) use the "
        "same configuration with seeds 1 and 2. Labels are the exact lenses used to render each image. Augmentation is "
        "applied to the polar image: a random circular shift of the rows, which equals a random camera roll; a random "
        "mirror of the angle axis; a brightness gain from 0.6 to 1.4; a gamma from 0.7 to 1.4; and Gaussian noise with a "
        "standard deviation from 0 to 6 grey levels.")
    R.table("Training configuration of Polar run_5 (v3 D dataset).", ["Setting", "Value"],
            [["Training images", "60,946 (44,930 flat photographs, 16,016 panorama squares)"],
             ["Validation images", "4,574"],
             ["Test images", "4,480 (2,520 flat photographs, 1,960 panorama squares)"],
             ["Optimiser", "AdamW [6], weight decay 0.02"],
             ["Learning rate", "0.002, 2 linear warm-up epochs, then cosine decay"],
             ["Batch size", "128"],
             ["Epochs", "150, with no early stopping"],
             ["Gradient clipping", "Norm 5"],
             ["Precision", "16-bit mixed precision; least-squares layer and loss in 32-bit"],
             ["Model selection", "Lowest mean grid error on the validation set"],
             ["Hardware", "One NVIDIA T4 on Kaggle"]],
            [1.7, 4.55], align_right_from=9)
    R.p("Figure 4 shows the grid error during training. "
        "Polar run_5 reached its lowest validation error at epoch 139, with 4.77 pixels; the last epoch gave a training "
        "error of 3.83 pixels on augmented images. Polar run_6 and Polar run_7 reached theirs at epochs 134 and 141. The "
        "validation error varied strongly between epochs until the learning rate had decayed, at about epoch 125.")
    R.fig(FIGS / "fig_training.png",
          "Grid error during training of Polar run_5 (v3 D dataset). The vertical axis stops at 15 pixels, which cuts the "
          "highest validation peaks.",
          "Line chart of training and validation grid error over 150 epochs. Validation swings strongly until about epoch "
          "125 and then settles near 4.8 pixels.")

    R.h1("8. Results")
    c = lambda n: f"{bench[n]['ms_median']:.1f}"
    R.table("Results on the v3 D test set, places unseen in training (4,230 images). Values with ± are the mean and sample "
            "standard deviation of three seeds. Grid errors are in pixels, peak signal-to-noise ratio in decibels, parameters "
            "in millions and latencies in milliseconds.",
            ["Model", "Mean grid error", "Median grid error", "Median peak signal-to-noise ratio",
             "Parameters", "NVIDIA T4 latency", "Processor latency"],
            [["TinyViT-21M", "4.47", "3.82", "22.91", "20.6", "12.9", c("TinyViT-21M")],
             ["PolarCurveNet", "4.67 ± 0.02", "3.95 ± 0.05", "22.64 ± 0.05", "0.33", "2.5", c("Polar")],
             ["DINOv2", "4.91", "4.32", "22.49", "23.1", "8.6", c("DINOv2")],
             ["TinyViT-5M", "5.61 ± 0.10", "4.88 ± 0.11", "22.27 ± 0.07", "5.07", "12.3", c("TinyViT-5M")],
             ["TinyCNN-224", "9.03 ± 0.06", "8.15 ± 0.15", "20.58 ± 0.11", "0.29", "2.1", c("TinyCNN-224")],
             ["Mean lens", "14.77", "13.13", "19.88", "–", "–", "–"]],
            [1.2, 0.85, 0.85, 1.05, 0.85, 0.72, 0.73],
            notes=f"Latency is for one image in 32-bit floating point, network only. The processor is an Intel Core i7-12700H "
                  f"with 14 threads, the median of five rounds of 30 passes. Polar resampling adds "
                  f"{bench['polar_unwrap_ms']:.1f} milliseconds on the same processor. Mean lens always predicts the "
                  f"average lens of the v3 C training set.")
    R.p("On the real street video (fixed camera, 46 hand-marked straight lines), the median lens curve of Polar run_5 "
        "(v3 D dataset) over 100 frames leaves the marked lines at a root mean square distance of 2.51 pixels from straight. "
        "The hand calibration fitted on those lines gives 2.20 pixels. On WoodScape, which was used for evaluation only and "
        "whose lenses lie outside the training range, the mean grid error with the image centre is 31.4 ± 3.0 pixels, "
        "against 18.3 pixels for the mean lens.")

    R.h1("9. Scope of the Model")
    R.bullets(["The principal point is fixed at the centre of the frame, and the horizontal and vertical focal lengths are "
               "equal.",
               "The network reads the frame only up to 320 pixels from the centre.",
               "The twelve radii end at 90 degrees; beyond that angle the curve is the extrapolation of the polynomial.",
               "The network uses a greyscale image."])

    R.h1("References")
    for ref in [
        '[1] O. Bogdan, V. Eckstein, F. Rameau, and J.-C. Bazin, "DeepCalib: A deep learning approach for automatic intrinsic '
        'calibration of wide field-of-view cameras," in Proc. European Conference on Visual Media Production (CVMP), 2018, '
        'doi: 10.1145/3278471.3278479.',
        '[2] J. Kannala and S. S. Brandt, "A generic camera model and calibration method for conventional, wide-angle, and '
        'fish-eye lenses," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 28, no. 8, pp. 1335–1340, '
        '2006, doi: 10.1109/TPAMI.2006.153.',
        '[3] C. Esteves, C. Allen-Blanchette, X. Zhou, and K. Daniilidis, "Polar transformer networks," arXiv preprint '
        'arXiv:1709.01889, 2017.',
        '[4] A. G. Howard, M. Zhu, B. Chen, D. Kalenichenko, W. Wang, T. Weyand, M. Andreetto, and H. Adam, "MobileNets: '
        'Efficient convolutional neural networks for mobile vision applications," arXiv preprint arXiv:1704.04861, 2017.',
        '[5] J. Tirado-Garín and J. Civera, "AnyCalib: On-manifold learning for model-agnostic single-view camera '
        'calibration," arXiv preprint arXiv:2503.12701, 2025.',
        '[6] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. International Conference on '
        'Learning Representations (ICLR), 2019.']:
        p = R.doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        p.paragraph_format.space_after = Pt(4)
        for r in p.runs:
            r.font.size = Pt(10.5)
    R.doc.core_properties.title = "PolarCurveNet: Architecture, Loss and Training"
    R.doc.core_properties.author = ""
    R.doc.save(OUT_DOC)
    print("wrote", OUT_DOC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/kltn_tmp/eval_data")
    ap.add_argument("--cpu-bench", required=True)
    a = ap.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    chk = check_numbers(a.data)
    lab = pd.read_csv(Path(a.data) / "D" / "test" / "labels.csv").set_index("filename").loc[EXAMPLE]
    img = cv2.imread(str(Path(a.data) / "D" / "test" / "images" / EXAMPLE))
    fig_polar(img)
    fig_arch()
    ex_px, ex_lim = fig_curve(img, lab)
    fig_training()
    write(chk, ex_px, ex_lim, json.loads(Path(a.cpu_bench).read_text()))


if __name__ == "__main__":
    main()
