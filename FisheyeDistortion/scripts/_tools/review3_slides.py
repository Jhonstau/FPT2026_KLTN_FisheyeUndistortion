"""Build the Review 3 defence deck (Slides_Review3_Fisheye_ADAS_EN.pptx in the repo root).

Structure follows kiem-tra-khoi-luong-task-3-truoc-review-lan-3.docx (Giai doan 5 slide frame), preceded by the
feedback of Reviews 1 and 2 (AI_Capstone_Review123_GFA26AI05.xlsx). Numbers come from Report_Fisheye_ADAS_EN.docx
and docs/evidence/. Figures are extracted from the report itself, so they are the real model outputs.

    .venv/Scripts/python.exe FisheyeDistortion/scripts/_tools/review3_slides.py [output.pptx]
"""
from __future__ import annotations

import io
import re
import sys
import tempfile
from pathlib import Path

import cv2
import docx
import numpy as np
from docx.oxml.ns import qn
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn as pqn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Slides_Review3_Fisheye_ADAS_EN.pptx"
REPORT = ROOT / "Report_Fisheye_ADAS_Final.docx"
SHOTS = ROOT / "docs" / "evidence" / "screenshots"   # dashboard + Grafana, captured from the Docker stack
CROPS = {  # name: (file, crop box in pixels of the 1920x1080 screenshot)
    "live": ("dashboard_live.png", (362, 76, 1560, 700)),
    "gear": ("dashboard_gear.png", (1235, 80, 1555, 635)),
    "save": ("dashboard_save_frame.png", (670, 185, 1250, 895)),
    "history": ("dashboard_history.png", (0, 60, 760, 500)),
    # GitHub Actions, taken by the team from the repository's Actions tab on 2026-11-20
    "gh_ci": ("github_actions_ci.png", (22, 32, 790, 232)),
    "gh_cd": ("github_actions_cd.png", (8, 38, 776, 238)),
    "gh_runs": ("github_actions_history.png", (0, 0, 1447, 657)),
    "grafana": ("grafana.png", (0, 20, 1920, 1000)),
}
VIDEO = ROOT / "media" / "sample.mp4"

# ---------------------------------------------------------------- palette (asphalt + lane-marking orange)
INK = RGBColor(0x1E, 0x23, 0x29)
INK2 = RGBColor(0x2C, 0x33, 0x3C)
TEXT = RGBColor(0x22, 0x27, 0x2E)
MUTED = RGBColor(0x5F, 0x6A, 0x76)
LIGHT = RGBColor(0xF1, 0xF3, 0xF5)
LINE = RGBColor(0xD3, 0xD8, 0xDE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT = RGBColor(0xE8, 0x70, 0x2A)   # our model (same orange as the report figures)
ACCENT_T = RGBColor(0xFC, 0xE9, 0xDD)
BLUE = RGBColor(0x2F, 0x7E, 0xD8)     # TinyViT-5M (same blue as the report figures)
GRAY = RGBColor(0x8C, 0x93, 0x9C)
GREEN = RGBColor(0x2E, 0x9E, 0x6B)
AMBER = RGBColor(0xE0, 0xA1, 0x1B)
RED = RGBColor(0xC8, 0x45, 0x3B)
HEAD = "Cambria"
BODY = "Calibri"

W, H = 13.333, 7.5
MX = 0.6            # side margin
TOP = 1.55          # content top on content slides


# ---------------------------------------------------------------- figures from the report
def extract_figures(dst: Path) -> dict[int, Path]:
    d = docx.Document(str(REPORT))
    pending, out = [], {}
    for el in d.element.body.iterchildren():
        if el.tag != qn("w:p"):
            continue
        p = docx.text.paragraph.Paragraph(el, d)
        blips = el.findall(".//" + qn("a:blip"))
        if blips:
            pending += [d.part.related_parts[b.get(qn("r:embed"))] for b in blips]
            continue
        m = re.match(r"Figure (\d+)\.", p.text.strip())
        if m and pending:
            n = int(m.group(1))
            im = Image.open(io.BytesIO(pending[0].blob)).convert("RGB")
            im.thumbnail((2200, 2200))
            fn = dst / f"fig{n:02d}.png"
            im.save(fn, optimize=True)
            out[n] = fn
            pending = []
    return out


def fisheye_disc(dst: Path, frame_no: int = 23930) -> Path:
    """Round fisheye frame from the street video with a transparent outside (cover motif)."""
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, fr = cap.read()
    if not ok:
        raise SystemExit("cannot read media/sample.mp4")
    fr = cv2.resize(fr, (900, 900), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    yy, xx = np.mgrid[:900, :900]
    alpha = (((xx - 449.5) ** 2 + (yy - 449.5) ** 2) <= 446 ** 2).astype(np.uint8) * 255
    fn = dst / "disc.png"
    Image.fromarray(np.dstack([rgb, alpha])).save(fn)
    return fn


# ---------------------------------------------------------------- drawing helpers
def rgb_fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color


def no_line(shape):
    shape.line.fill.background()


def box(slide, x, y, w, h, color=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    rgb_fill(s, color) if color is not None else s.fill.background()
    if line is None:
        no_line(s)
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    if name:
        s.name = name
    s.text_frame.text = ""
    return s


def _run(p, text, size, color, bold=False, font=BODY, italic=False):
    r = p.add_run()
    r.text = text
    f = r.font
    f.size, f.bold, f.name, f.italic = Pt(size), bold, font, italic
    f.color.rgb = color
    return r


def text(slide, x, y, w, h, content, size=18, color=TEXT, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, margin=0.0, space_after=6, line_spacing=None, name=None):
    """content: str | list of paragraphs; a paragraph is str or list of (text, opts) runs or dict(bullet=..)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    paras = content if isinstance(content, list) else [content]
    first = True
    for para in paras:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(space_after)
        if line_spacing:
            p.line_spacing = line_spacing
        opts = {}
        if isinstance(para, dict):
            opts, para = para, para["t"]
        if opts.get("bullet"):
            _bullet(p, opts.get("level", 0), opts.get("bcolor", ACCENT))
        runs = para if isinstance(para, list) else [(para, {})]
        for t, ro in runs:
            _run(p, t, ro.get("size", opts.get("size", size)), ro.get("color", opts.get("color", color)),
                 ro.get("bold", opts.get("bold", bold)), ro.get("font", font))
    return tb


def _bullet(p, level, color):
    pPr = p._p.get_or_add_pPr()
    indent = 0.28 + 0.3 * level
    pPr.set("marL", str(Inches(indent)))
    pPr.set("indent", str(-Inches(0.24)))
    for tag in ("a:buClr", "a:buFont", "a:buChar"):
        for e in pPr.findall(pqn(tag)):
            pPr.remove(e)
    clr = pPr.makeelement(pqn("a:buClr"), {})
    srgb = clr.makeelement(pqn("a:srgbClr"), {"val": str(color)})
    clr.append(srgb)
    pPr.append(clr)
    pPr.append(pPr.makeelement(pqn("a:buFont"), {"typeface": "Arial"}))
    pPr.append(pPr.makeelement(pqn("a:buChar"), {"char": "•" if level == 0 else "–"}))


def B(t, **kw):
    """bullet paragraph"""
    return dict(t=t, bullet=True, **kw)


def picture(slide, path, x, y, w, h, align="center", name=None):
    """fit image inside the box, keep aspect"""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    px = x + (w - pw) / 2 if align == "center" else (x if align == "left" else x + w - pw)
    py = y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if name:
        pic.name = name
    pic.bottom_in = py + ph
    return pic


def caption(slide, x, y, w, t, align=PP_ALIGN.LEFT):
    text(slide, x, y, w, 0.35, t, size=12, color=MUTED, align=align)


def ring(slide, cx, cy, r, color=ACCENT, width=6):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r))
    s.fill.background()
    s.line.color.rgb = color
    s.line.width = Pt(width)
    s.shadow.inherit = False
    s.name = "Lens ring"
    return s


def badge(slide, x, y, label, d=0.5, color=ACCENT, fg=WHITE, size=16):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    rgb_fill(s, color)
    no_line(s)
    s.shadow.inherit = False
    tf = s.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, label, size, fg, True)
    return s


def chip(slide, x, y, w, label, color, h=0.34, size=12):
    s = box(slide, x, y, w, h, color=color, radius=0.5)
    tf = s.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, label, size, WHITE, True)
    return s


def shape_text(s, content, size=16, color=TEXT, bold=False, align=PP_ALIGN.CENTER, margin=0.08,
               anchor=MSO_ANCHOR.MIDDLE):
    tf = s.text_frame
    tf.word_wrap = True
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = para if isinstance(para, list) else [(para, {})]
        for t, ro in runs:
            _run(p, t, ro.get("size", size), ro.get("color", color), ro.get("bold", bold))


def connector(slide, x1, y1, x2, y2, color=GRAY, width=1.75):
    c = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(pqn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def placeholder(slide, x, y, w, h, title, detail, dark=False):
    s = box(slide, x, y, w, h, color=INK2 if dark else LIGHT, line=ACCENT, radius=0.04, name="Placeholder")
    s.line.dash_style = 4  # dash
    s.line.width = Pt(2)
    shape_text(s, [[(title, dict(size=22, bold=True, color=ACCENT))],
                   [(detail, dict(size=16, color=LINE if dark else MUTED))]])
    return s


def table(slide, x, y, w, rows, col_w, size=15, row_h=0.42, header_fill=INK, bold_cells=(), shade_rows=(),
          align_right_from=1, name=None, left_cols=()):
    """rows[0] is the header. bold_cells: set of (r, c). shade_rows: rows tinted in ACCENT_T (our model)."""
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    if name:
        gf.name = name
    tbl = gf.table
    tblPr = gf._element.graphic.graphicData.tbl.tblPr
    sid = tblPr.find(pqn("a:tableStyleId"))
    if sid is None:
        sid = tblPr.makeelement(pqn("a:tableStyleId"), {})
        tblPr.append(sid)
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # No Style, No Grid
    for i, cw in enumerate(col_w):
        tbl.columns[i].width = Inches(cw)
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if r == 0:
                fill = header_fill
            elif r in shade_rows:
                fill = ACCENT_T
            else:
                fill = WHITE if r % 2 else LIGHT
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (c < align_right_from or c in left_cols) else PP_ALIGN.CENTER
            _run(p, str(rows[r][c]), size, WHITE if r == 0 else TEXT, r == 0 or (r, c) in bold_cells)
    return tbl


def bar_chart(slide, x, y, w, h, cats, series, colors, title=None, number_format="0.00", vmax=None,
              legend=False, point_colors=None, label_size=12, gap=60, name=None, axis_format=None):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    ch.font.name = BODY
    ch.font.size = Pt(12)
    ch.font.color.rgb = MUTED
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        tp = ch.chart_title.text_frame.paragraphs[0]
        tp.runs[0].font.size = Pt(14)
        tp.runs[0].font.bold = True
        tp.runs[0].font.color.rgb = TEXT
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.number_format = axis_format or number_format
    va.tick_labels.number_format_is_linked = False
    if vmax is not None:
        va.maximum_scale = vmax
    va.minimum_scale = 0
    ca = ch.category_axis
    ca.format.line.color.rgb = LINE
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = TEXT
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = -10 if len(series) > 1 else 0
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(label_size)
    dl.font.color.rgb = TEXT
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = colors[i]
        s.format.line.fill.background()
    if point_colors:
        for j, col in enumerate(point_colors):
            pt = plot.series[0].points[j]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = col
    return ch


# ---------------------------------------------------------------- slide frames
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def _new(self, bg):
        s = self.prs.slides.add_slide(self.blank)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = bg
        self.n += 1
        return s

    def content(self, part, title, notes=""):
        s = self._new(WHITE)
        text(s, MX, 0.38, 9, 0.35, part.upper(), size=13, color=ACCENT, bold=True, name="Part")
        text(s, MX, 0.68, W - 2 * MX, 0.75, title, size=30, color=TEXT, bold=True, font=HEAD, name="Title")
        text(s, W - MX - 3.5, H - 0.42, 3.5, 0.3, f"Review 3  ·  FA26AI70  ·  {self.n}", size=11, color=MUTED,
             align=PP_ALIGN.RIGHT, name="Footer")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def dark(self, notes=""):
        s = self._new(INK)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def save(self):
        self.prs.save(str(OUT))


# ---------------------------------------------------------------- the deck
def build(fig: dict[int, Path], disc: Path, shots: dict[str, Path]):
    d = Deck()

    # 1 ---------------------------------------------------------- cover
    s = d.dark("Introduce the team, the supervisor and the topic. Today: first the feedback of Reviews 1 and 2 "
               "and what we changed, then the Review 3 content.")
    ring(s, 9.95, 3.75, 2.75, ACCENT, 7)
    picture(s, disc, 7.35, 1.15, 5.2, 5.2, name="Fisheye frame")
    text(s, MX, 0.7, 6.6, 0.4, "FPT UNIVERSITY  ·  AI CAPSTONE PROJECT  ·  REVIEW 3", size=14, color=ACCENT, bold=True)
    text(s, MX, 1.25, 6.5, 2.6, "Learning Fisheye Lens Parameters for Image Undistortion in a Driver Warning Pipeline",
         size=36, color=WHITE, bold=True, font=HEAD, line_spacing=0.95)
    text(s, MX, 3.85, 6.5, 0.9, "Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning "
         "System using Fisheye camera for Driver Assistance", size=16, color=LINE)
    text(s, MX, 4.75, 6.6, 2.4, [
        [("Project code  ", dict(color=GRAY)), ("FA26AI70", dict(color=WHITE, bold=True)),
         ("   Group  ", dict(color=GRAY)), ("GFA26AI05", dict(color=WHITE, bold=True))],
        [("Members  ", dict(color=GRAY)), ("Nguyen Ke Thinh (SS181150)  ·  Đang Nguyen Minh Duy (SE194216)  ·  "
                                           "Nguyen Ngoc Bao Phuc (SE184167)", dict(color=WHITE))],
        [("Supervisor  ", dict(color=GRAY)), ("Nguyen Xuan Huy", dict(color=WHITE)),
         ("   Ext supervisor  ", dict(color=GRAY)), ("Nguyen Quoc Trung", dict(color=WHITE))],
        [("Reviewers  ", dict(color=GRAY)), ("Nguyễn Trọng Tài  ·  Lê Phú Nguyên", dict(color=WHITE))],
    ], size=15, space_after=4)

    # 2 ---------------------------------------------------------- agenda
    s = d.content("Agenda", "What we present today",
                  "Part 0 answers the comments from Reviews 1 and 2. Parts 1 to 5 follow the Review 3 slide frame.")
    items = [("0", "Feedback from Reviews 1 and 2", "what the reviewers asked and what changed"),
             ("1", "Problem and objectives", "fisheye distortion, pain points, key contributions"),
             ("2", "Proposed method", "end-to-end pipeline, our lens model, warning module"),
             ("3", "Experimental results", "datasets, benchmark, real camera, failure cases"),
             ("4", "Product and architecture", "Docker services, UI, optimisation, CI/CD, tests, demo"),
             ("5", "Conclusion", "summary, self-assessment, limitations, future work")]
    for i, (n, t, sub) in enumerate(items):
        col, row = i // 3, i % 3
        x, y = MX + col * 6.15, TOP + 0.25 + row * 1.6
        box(s, x, y, 5.85, 1.35, LIGHT)
        badge(s, x + 0.3, y + 0.38, n, d=0.6, color=ACCENT if n == "0" else INK, size=20)
        text(s, x + 1.15, y + 0.22, 4.55, 0.45, t, size=20, bold=True)
        text(s, x + 1.15, y + 0.7, 4.55, 0.5, sub, size=16, color=MUTED)

    # 3 ---------------------------------------------------------- Review 1 feedback
    P0 = "Part 0  ·  Feedback from previous reviews"
    s = d.content(P0, "Review 1: reviewer comments and our response",
                  "Reviewers: Nguyễn Trọng Tài, Lê Phú Nguyên. Each row quotes the comment from the Review 1 sheet. "
                  "Latency: full pipeline 29.06 ms per frame on an RTX 4060 laptop GPU (FP32, benchmark of 2026-11-11); "
                  "about 26 FPS on a Kaggle T4; 4.5 FPS in the CPU-only Docker image.")
    rows = [
        ("Đề tài này sẽ demo như thế nào?",
         "Web dashboard in Docker. Input: sample street video, uploaded video or image, camera or RTSP stream. "
         "Shows the fisheye and undistorted views with boxes, lanes and the warning level (live demo in Part 4)."),
        ("Đề tài này sẽ không khả thi nếu xài hệ thống nhúng là ESP32-S3",
         "ESP32-S3 dropped. The system runs on a PC with a GPU or CPU, packaged with Docker. "
         "Deployment on an embedded device is listed as future work."),
        ("Cần phải xác thực rằng nó hoạt động tốt trong sự hỗn loạn của đường xá Việt Nam",
         "Data weighted toward dense two-wheeler traffic: IDD gives 48% of the undistortion photos and 93% of the "
         "motorcycle boxes. Tested on a fisheye street video recorded by the team (qualitative, no labels)."),
        ("Đề tài có tính thực tế, nhưng cần latency không được lâu hơn 1 giây",
         "Full pipeline 29 ms per frame (34.4 FPS, GPU); 26 FPS on a Kaggle T4; about 222 ms per frame "
         "(4.5 FPS) CPU-only. The lens is estimated once per video."),
    ]
    y = TOP + 0.05
    for i, (q, a) in enumerate(rows):
        h = 1.22
        box(s, MX, y, 4.35, h, ACCENT_T)
        text(s, MX + 0.2, y + 0.1, 3.95, h - 0.2, q, size=16, color=TEXT, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        box(s, MX + 4.5, y, W - 2 * MX - 4.5, h, LIGHT)
        text(s, MX + 4.7, y + 0.1, W - 2 * MX - 4.9, h - 0.2, a, size=16, anchor=MSO_ANCHOR.MIDDLE)
        y += h + 0.15

    # 4 ---------------------------------------------------------- Review 2 comment 1
    s = d.content(P0, "Review 2: more compute, little gain over the baseline",
                  "At Review 2 the proposed lens model was TinyViT-21M (20.6 million parameters). It was replaced by "
                  "our model (327,316 parameters). Numbers: Table 21 of the report, test set of Fisheye Dataset, "
                  "3 seeds. Latency per image as reported in Table 21.")
    box(s, MX, TOP, W - 2 * MX, 0.62, ACCENT_T)
    text(s, MX + 0.25, TOP + 0.06, W - 2 * MX - 0.5, 0.5,
         [[("Comment:  ", dict(bold=True, color=ACCENT)),
           ("“Đánh đổi nhiều tài nguyên tính toán nhưng hiệu suất không cao hơn so với baseline bao nhiêu.”",
            dict(bold=True))]], size=18, anchor=MSO_ANCHOR.MIDDLE)
    cards = [("Review 2 proposal", "TinyViT-21M", GRAY,
              [("20.6 M", "parameters"), ("12.9 ms", "latency"), ("4.47 pixels", "mean grid error")]),
             ("Baseline 2", "TinyViT-5M", BLUE,
              [("5.07 M", "parameters"), ("12.3 ms", "latency"), ("5.61 pixels", "mean grid error")]),
             ("Review 3 proposal", "Our model", ACCENT,
              [("0.33 M", "parameters"), ("2.5 ms", "latency"), ("4.67 pixels", "mean grid error")])]
    cw = (W - 2 * MX - 0.6) / 3
    for i, (tag, nm, col, stats) in enumerate(cards):
        x = MX + i * (cw + 0.3)
        y0 = TOP + 0.9
        box(s, x, y0, cw, 3.45, ACCENT_T if i == 2 else LIGHT)
        chip(s, x + 0.3, y0 + 0.25, 2.3, tag.upper(), col, size=12)
        text(s, x + 0.3, y0 + 0.7, cw - 0.6, 0.5, nm, size=24, bold=True, font=HEAD)
        for j, (v, lab) in enumerate(stats):
            yy = y0 + 1.35 + j * 0.72
            text(s, x + 0.3, yy, 1.9, 0.6, v, size=24, bold=True, color=col if i else TEXT)
            text(s, x + 2.25, yy + 0.1, cw - 2.4, 0.5, lab, size=16, color=MUTED)
    text(s, MX, TOP + 4.5, W - 2 * MX, 0.9, [
        B([("Against TinyViT-5M: ", dict(bold=True)), ("17% lower grid error with 15 times fewer parameters "
                                                       "and 2.5 ms instead of 12.3 ms.", {})]),
        B([("Against TinyViT-21M: ", dict(bold=True)), ("0.20 pixels higher grid error with 63 times fewer "
                                                        "parameters; now a reference model only.", {})]),
    ], size=18, space_after=4)

    # 5 ---------------------------------------------------------- Review 2 comment 2
    s = d.content(P0, "Review 2: the output was not undistorted well",
                  "Dataset v1: about 26% of lens curves folded back before the border; image content only reached "
                  "about 60 degrees, so k3 and k4 could not be learned. The rebuilt dataset adds 20,000 views from "
                  "612 panoramas (rim 80 to 90 degrees), the monotonicity check and a split by place. "
                  "Straight-line error: Table 23, 46 hand-marked segments, median lens over 100 frames, 3 seeds.")
    box(s, MX, TOP, 7.75, 0.62, ACCENT_T)
    text(s, MX + 0.25, TOP + 0.06, 7.3, 0.5, [[("Comment:  ", dict(bold=True, color=ACCENT)),
                                                ("“Output model không khử méo hiệu quả.”", dict(bold=True))]],
         size=18, anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX, TOP + 0.85, 7.75, 0.4, "What changed", size=20, bold=True, font=HEAD)
    text(s, MX, TOP + 1.3, 7.75, 1.9, [
        B("Dataset v1: 26% of lens curves folded back; content only up to about 60°"),
        B("Rebuilt: 20,000 panorama views cover the rim (80–90°), every lens passes a monotonicity check, "
          "split by place to avoid leakage"),
        B("Loss changed to the grid error in pixels, the same quantity we evaluate"),
    ], size=17, space_after=4)
    text(s, MX, TOP + 3.3, 7.75, 0.4, "Straight-line error on our street video", size=20, bold=True, font=HEAD)
    stats = [("16.14", "pixels", "raw fisheye frame", GRAY), ("2.44", "pixels", "our model, 3 seeds", ACCENT),
             ("2.20", "pixels", "hand calibration on the same lines", INK)]
    for i, (v, u, lab, col) in enumerate(stats):
        x = MX + i * 2.62
        box(s, x, TOP + 3.8, 2.47, 1.55, ACCENT_T if i == 1 else LIGHT)
        text(s, x + 0.2, TOP + 3.9, 2.1, 0.7, [[(v, dict(size=34, bold=True, color=col)),
                                                (" " + u, dict(size=16, color=MUTED))]])
        text(s, x + 0.2, TOP + 4.6, 2.1, 0.7, lab, size=15, color=MUTED)
    pic = picture(s, fig[49], 8.75, TOP - 0.05, 4.0, 4.95)
    caption(s, 8.75, pic.bottom_in + 0.03, 4.0, "Fisheye input (left), undistorted with our model (right)",
            align=PP_ALIGN.CENTER)

    # 6 ---------------------------------------------------------- problem
    P1 = "Part 1  ·  Problem and objectives"
    s = d.content(P1, "Fisheye cameras see wide but bend the road",
                  "Input: raw fisheye video from a dashcam. Output: flat image with vehicle boxes, lanes and a warning "
                  "level. The main difficulty is estimating the lens from one image, with no labelled real fisheye data.")
    pains = [("1", "Strong distortion", "Straight lines curve, lane markings are no longer parallel, vehicles near the "
                                        "edge are squeezed"),
             ("2", "Detectors trained on flat images", "Large driving datasets use ordinary cameras; their models lose "
                                                      "accuracy on fisheye frames"),
             ("3", "Checkerboard calibration", "Manual, needs the physical camera, repeated for every camera or "
                                              "mounting; impossible for arbitrary dashcam footage")]
    for i, (n, t, sub) in enumerate(pains):
        y = TOP + 0.1 + i * 1.5
        badge(s, MX, y + 0.05, n, d=0.6, color=INK, size=20)
        text(s, MX + 0.85, y, 4.7, 0.45, t, size=20, bold=True)
        text(s, MX + 0.85, y + 0.45, 4.7, 0.95, sub, size=16, color=MUTED)
    box(s, MX, TOP + 4.6, 5.55, 0.85, ACCENT_T)
    text(s, MX + 0.2, TOP + 4.65, 5.15, 0.75, "Our approach: a small network reads the lens from the image, "
         "OpenCV undistorts, flat-image detectors run unchanged.", size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    pic = picture(s, fig[39], 6.55, TOP + 0.3, 6.2, 4.2)
    caption(s, 6.55, pic.bottom_in + 0.08, 6.2, "A street frame from our fisheye dashcam and its flat view with the "
            "lens predicted by our model", align=PP_ALIGN.CENTER)

    # 7 ---------------------------------------------------------- objectives & contributions
    s = d.content(P1, "Objectives and key contributions",
                  "Four contributions, each with its main number. Detectors are never retrained on fisheye images.")
    contrib = [("1", "Synthetic Fisheye Dataset", "Labelled with the 8 Kannala–Brandt parameters; dashcam photos "
                "and panorama views, split by place", "70,000", "images"),
               ("2", "Small lens model", "Predicts 12 points on the lens curve from an angle–radius image; "
                "least squares gives the parameters", "0.33 M", "parameters"),
               ("3", "Flat-image detectors reused", "YOLO26n and BezierLaneNet (ResNet-18) run on undistorted "
                "frames without retraining", "0.845", "lane F1"),
               ("4", "Pipeline and product", "Warning module on real fisheye video; dashboard with Docker, "
                "CI/CD, monitoring and tests", "34.4", "FPS, full pipeline")]
    cw = (W - 2 * MX - 0.3) / 2
    for i, (n, t, sub, v, u) in enumerate(contrib):
        x, y = MX + (i % 2) * (cw + 0.3), TOP + 0.05 + (i // 2) * 2.75
        box(s, x, y, cw, 2.5, LIGHT)
        badge(s, x + 0.3, y + 0.3, n, d=0.6, color=ACCENT, size=20)
        text(s, x + 1.1, y + 0.36, cw - 1.4, 0.5, t, size=20, bold=True)
        text(s, x + 1.1, y + 0.9, cw - 3.3, 1.5, sub, size=16, color=MUTED)
        text(s, x + cw - 2.2, y + 0.95, 2.0, 0.8, v, size=34, bold=True, color=ACCENT, align=PP_ALIGN.RIGHT)
        text(s, x + cw - 2.2, y + 1.7, 2.0, 0.6, u, size=14, color=MUTED, align=PP_ALIGN.RIGHT)

    # 8 ---------------------------------------------------------- pipeline
    P2 = "Part 2  ·  Proposed method"
    s = d.content(P2, "End-to-end pipeline: input, models, output",
                  "Two clocks. Once per video: our model on N frames (40 by default, 100 on the street video), median "
                  "of the 12 radii, conversion to the 8 parameters, cv2.fisheye.initUndistortRectifyMap. Every frame: "
                  "one cv2.remap, then the two detectors, OC-SORT and the warning module.")
    picture(s, fig[38], MX, TOP, W - 2 * MX, 3.6)
    clocks = [("Once per video", "Sample N frames, run our model, take the median lens curve, build the undistortion "
               "map", "about 2.5 ms per frame + one map build"),
              ("Every frame", "cv2.remap gives the flat image; detectors, tracker and warning module return "
               "SAFE, CAUTION or DANGER", "remap 1.3–2 ms; pipeline 26–34 FPS")]
    cw = (W - 2 * MX - 0.3) / 2
    for i, (t, sub, cost) in enumerate(clocks):
        x = MX + i * (cw + 0.3)
        box(s, x, TOP + 3.8, cw, 1.6, LIGHT)
        text(s, x + 0.25, TOP + 3.9, cw - 0.5, 0.45, t, size=20, bold=True)
        text(s, x + 0.25, TOP + 4.35, cw - 0.5, 0.65, sub, size=16, color=MUTED)
        text(s, x + 0.25, TOP + 5.0, cw - 0.5, 0.35, cost, size=15, bold=True, color=ACCENT)

    # 9 ---------------------------------------------------------- our model vs baselines
    s = d.content(P2, "Our lens model: what differs from the baselines",
                  "Three differences from direct regression (DeepCalib, TinyCNN, TinyViT): radial symmetry is built into "
                  "the input and the pooling; the output is the lens curve, not the coefficients; the principal point is "
                  "fixed at the image centre. Table 15 of the report.")
    picture(s, fig[28], MX, TOP - 0.05, 5.4, 5.45)
    rows = [["", "Our model", "TinyCNN", "TinyViT-5M"],
            ["Input", "Grey angle–radius image 512×256", "RGB 224×224", "RGB 224×224"],
            ["Output", "12 radii, then 5 curve coefficients", "8 parameters", "8 parameters"],
            ["Pretraining", "None", "None", "ImageNet"],
            ["Loss", "Grid error (pixels)", "Huber", "Huber"],
            ["Parameters", "0.33 M", "0.29 M", "5.07 M"],
            ["Compute (MAC)", "0.062 billion", "0.090 billion", "1.27 billion"]]
    table(s, 6.3, TOP, 6.43, rows, [1.55, 2.08, 1.4, 1.4], size=15, row_h=0.52,
          bold_cells={(1, 1), (2, 1), (4, 1), (6, 1)}, align_right_from=1)
    text(s, 6.3, TOP + 3.85, 6.43, 1.6, [
        B("Rotation of the camera becomes a circular shift of rows"),
        B("Rim detail kept: 1.25 pixels per column, against about 3 when resizing to 224"),
        B("Circular padding along the angle axis: 0° and 359.3° are neighbours"),
    ], size=16, space_after=3)

    # 10 --------------------------------------------------------- output & loss
    s = d.content(P2, "Predict the lens curve, not the coefficients",
                  "Example from the report: forcing k1 of the first test lens to 0.012 and refitting the others changes "
                  "the curve by only 0.08 pixels on average (0.21 at most). The coefficients cannot be identified from "
                  "the image, the curve can.")
    picture(s, fig[27], MX, TOP - 0.05, 5.2, 2.6)
    caption(s, MX, TOP + 2.55, 5.2, "Input: the fisheye frame resampled by angle and distance from the centre",
            align=PP_ALIGN.CENTER)
    picture(s, fig[30], 6.0, TOP - 0.05, 6.73, 3.0)
    steps = [("1", "12 radii", "At 7.5°, 15°, 22.5°, 30°, 37.5°, 45°, 52.5°, 60°, 67.5°, 75°, 82.5° and 90°; "
              "softplus steps summed, so they always increase"),
             ("2", "Fixed least squares", "r(θ) = c0θ + c1θ³ + c2θ⁵ + c3θ⁷ + c4θ⁹ fitted to the 12 radii; "
              "f = c0, ki = ci / c0; no trainable weights"),
             ("3", "Grid error loss", "Mean absolute radius error at 32 angles, in pixels; adapted from LaRecNet; "
              "never punishes an equivalent coefficient set")]
    cw = (W - 2 * MX - 0.6) / 3
    for i, (n, t, sub) in enumerate(steps):
        x = MX + i * (cw + 0.3)
        box(s, x, TOP + 3.15, cw, 2.25, LIGHT)
        y = TOP + 3.35
        badge(s, x + 0.25, y, n, d=0.5, color=ACCENT, size=16)
        text(s, x + 0.9, y + 0.03, cw - 1.1, 0.45, t, size=19, bold=True)
        text(s, x + 0.25, y + 0.62, cw - 0.45, 1.4, sub, size=15, color=MUTED)

    # 11 --------------------------------------------------------- warning module
    s = d.content(P2, "Warning module: from boxes and lanes to one risk level",
                  "No camera calibration is needed: lateral distances use an assumed lane width of 3.5 m, and the time "
                  "to collision comes from the growth rate of each box over the last 0.7 s. Table 18 of the report.")
    picture(s, fig[40], MX, TOP - 0.05, 7.2, 3.1)
    rows = [["Warning", "Rule", "Level"],
            ["Forward collision", "Time to collision below 1.5 s", "DANGER"],
            ["Forward collision", "Time to collision below 3.0 s", "CAUTION"],
            ["Lane departure / change", "Wheel within 0.10 m of the line, or time to line crossing below 0.6 s",
             "CAUTION"],
            ["Lane change conflict", "Turn signal on and a road user near in the target lane", "DANGER"]]
    table(s, MX, TOP + 3.2, 7.2, rows, [2.1, 3.9, 1.2], size=15, row_h=0.44, align_right_from=2)
    text(s, 8.1, TOP, 4.63, 0.45, "Which boxes count", size=20, bold=True, font=HEAD)
    text(s, 8.1, TOP + 0.5, 4.63, 2.6, [
        B("Normal driving: boxes in the ego lane, or near in an adjacent lane"),
        B("Crossing a line: also every box on the side the car moves to"),
        B("At most one lane detected: every box"),
    ], size=16, space_after=4)
    text(s, 8.1, TOP + 2.75, 4.63, 0.45, "Fixed after the street video", size=20, bold=True, font=HEAD)
    text(s, 8.1, TOP + 3.25, 4.63, 2.2, [
        B("False crossing: 98 of 300 frames, now 42 for a car and 0 for a motorbike"),
        B("Collision warning dropped 3 frames after its vehicle is lost; 163 of 167 frames of a real cut-in kept"),
    ], size=16, space_after=4)

    # 12 --------------------------------------------------------- datasets
    P3 = "Part 3  ·  Experimental results"
    s = d.content(P3, "Three datasets and how imbalance is handled",
                  "Undistortion: Table 9 (results on 4,230 test images from places never seen in development). "
                  "Object detection: Figure 18 and 19. Lane: Table 11. All splits by source image, place or recording "
                  "group, so no frame or place appears in two splits.")
    sets = [("Undistortion", "70,000", "synthetic fisheye images",
             ["Train 60,946 · dev 4,574 · test 4,480", "Photos from IDD 48%, Mapillary Vistas 29%, BDD100K 23%",
              "Panorama views 29%: the only images that reach the rim"]),
            ("Object detection", "57,996", "images, 4 classes",
             ["BDD100K 56% · IDD 26% · Mapillary Vistas 18%", "Rider merged into its two-wheeler (79.8% matched)",
              "9.4 boxes per image; 59.2% of boxes are small"]),
            ("Lane detection", "198,711", "images, Bézier labels",
             ["CurveLanes 119,925 · CULane 72,382 · TuSimple 6,404", "Split 98 / 1 / 1 by recording clip",
              "98.0% of CurveLanes images are curved"])]
    cw = (W - 2 * MX - 0.6) / 3
    for i, (t, v, u, lines) in enumerate(sets):
        x = MX + i * (cw + 0.3)
        box(s, x, TOP, cw, 3.5, LIGHT)
        text(s, x + 0.25, TOP + 0.15, cw - 0.5, 0.45, t, size=20, bold=True)
        text(s, x + 0.25, TOP + 0.55, cw - 0.5, 0.7, v, size=36, bold=True, color=ACCENT)
        text(s, x + 0.25, TOP + 1.2, cw - 0.5, 0.35, u, size=15, color=MUTED)
        text(s, x + 0.25, TOP + 1.65, cw - 0.45, 1.8, [B(l) for l in lines], size=15, color=TEXT, space_after=3)
    text(s, MX, TOP + 3.7, W - 2 * MX, 0.45, "Class imbalance", size=20, bold=True, font=HEAD)
    text(s, MX, TOP + 4.15, W - 2 * MX, 1.3, [
        B("Vehicles are 78.0% of training boxes, bicycles 1.4%: class control fills the training set with images "
          "that contain a bicycle (4,081) or a motorcycle (10,156)"),
        B("Per-class confidence thresholds chosen by the best F1 on the dev set: pedestrian 0.35, bicycle 0.12, "
          "motorcycle 0.29, vehicle 0.25"),
    ], size=16, space_after=4)

    # 13 --------------------------------------------------------- benchmark
    s = d.content(P3, "Undistortion benchmark: baselines against our model",
                  "Test set of Fisheye Dataset, 4,230 images from unseen places. Mean and standard deviation over 3 "
                  "seeds. Mean lens always predicts the average training lens. TinyViT-21M and DINOv2 are large "
                  "reference models, not candidates. Grid error is lower-better, PSNR higher-better.")
    rows = [["Model", "Role", "Mean grid error (pixels)", "Median PSNR (dB)", "Parameters (M)", "Latency (ms)"],
            ["Mean lens", "No learning", "14.97", "19.93", "–", "–"],
            ["TinyCNN", "Baseline 1", "9.03 ± 0.06", "20.58 ± 0.11", "0.29", "2.1"],
            ["TinyViT-5M", "Baseline 2", "5.61 ± 0.10", "22.27 ± 0.07", "5.07", "12.3"],
            ["Our model", "Proposed", "4.67 ± 0.02", "22.64 ± 0.05", "0.33", "2.5"],
            ["TinyViT-21M", "Reference", "4.47", "22.91", "20.6", "12.9"],
            ["DINOv2", "Reference", "4.91", "22.49", "23.1", "8.6"]]
    table(s, MX, TOP, 7.65, rows, [1.3, 1.2, 1.4, 1.6, 1.2, 0.95], size=15, row_h=0.6,
          bold_cells={(4, 2), (4, 3), (2, 4), (2, 5)}, shade_rows={4}, align_right_from=2)
    caption(s, MX, TOP + 4.3, 7.35, "Bold: best of the three candidate models. Shaded: proposed model.")
    text(s, MX, TOP + 4.7, 7.35, 0.8, "Grid error: 17% lower than TinyViT-5M and about half of TinyCNN; "
         "69% lower than the mean lens.", size=16, bold=True)
    bar_chart(s, 8.5, TOP - 0.1, 4.23, 5.55, ["Mean lens", "TinyCNN", "TinyViT-5M", "Our model"],
              [("Mean grid error", (14.97, 9.03, 5.61, 4.67))], [GRAY], title="Mean grid error (pixels)",
              point_colors=[LINE, GRAY, BLUE, ACCENT], vmax=17, label_size=14, gap=50, name="Grid error chart", axis_format="0")

    # 14 --------------------------------------------------------- real camera
    s = d.content(P3, "Real fisheye camera: lines become straight",
                  "No checkerboard calibration exists for the street camera, so 46 segments that are straight in the "
                  "world (poles, kerbs, lane markings) were marked by hand. Error = root mean square distance from a "
                  "straight line after undistortion. Median lens over the same 100 frames for every model.")
    rows = [["Lens", "Straight-line error (pixels)"],
            ["Raw frame, no undistortion", "16.14"],
            ["Mean lens", "5.13"],
            ["TinyCNN", "4.47 ± 0.22"],
            ["TinyViT-5M", "2.82 ± 0.22"],
            ["Our model", "2.44 ± 0.09"],
            ["TinyViT-21M (reference)", "2.98"],
            ["DINOv2 (reference)", "2.40"],
            ["Hand calibration, fitted on the same lines", "2.20"]]
    table(s, MX, TOP, 6.6, rows, [4.3, 2.3], size=16, row_h=0.5, bold_cells={(5, 1)}, shade_rows={5})
    text(s, MX, TOP + 4.65, 6.6, 0.8, "Median over frames narrows the spread (10th–90th percentile): 2.38–3.18 "
         "pixels for 1 frame, 2.48–2.77 for 40 frames.", size=16, color=MUTED)
    picture(s, fig[49], 7.6, TOP - 0.05, 5.13, 5.45)

    # 15 --------------------------------------------------------- failure cases
    s = d.content(P3, "Failure cases: WoodScape and the stress test",
                  "WoodScape: 500 real images, very different lenses (stretch the outer rays, about 190 degrees), "
                  "centre 2 to 4 pixels off, 4:3 frames, car body in view. The stress test applies one WoodScape-like "
                  "change at a time to 1,000 synthetic test images (seed 42). Tables 24 and 25.")
    text(s, MX, TOP, 5.3, 0.45, "WoodScape (500 real images)", size=20, bold=True, font=HEAD)
    rows = [["Model", "Grid error (pixels)", "PSNR (dB)"],
            ["Mean lens", "19.19", "16.80"],
            ["TinyViT-5M", "25.85 ± 5.82", "16.78"],
            ["Our model", "31.38 ± 3.01", "15.92"],
            ["TinyCNN", "36.21 ± 1.53", "15.96"]]
    table(s, MX, TOP + 0.5, 5.3, rows, [1.7, 2.0, 1.6], size=15, row_h=0.5, bold_cells={(1, 1), (1, 2)},
          shade_rows={3}, align_right_from=1)
    text(s, MX, TOP + 3.2, 5.3, 2.2, [
        B("All three light models are worse than the mean lens"),
        B("Our model assumes the centre is at the image centre; it does not predict it"),
    ], size=16, space_after=4)
    text(s, 6.3, TOP, 6.43, 0.45, "Stress test, grid error (pixels)", size=20, bold=True, font=HEAD)
    rows = [["Change", "Ours", "TinyViT-5M", "TinyCNN"],
            ["Unchanged", "4.66", "5.62", "9.19"],
            ["4:3 frame, black bands", "5.40", "7.90", "11.44"],
            ["Centre moved 3 pixels", "7.37", "7.30", "10.47"],
            ["Centre moved 10 pixels", "16.46", "15.30", "17.12"],
            ["Car body over the lower frame", "11.96", "6.92", "12.16"],
            ["All three (3-pixel shift)", "12.64", "9.72", "14.11"]]
    table(s, 6.3, TOP + 0.5, 6.43, rows, [3.0, 1.0, 1.3, 1.13], size=15, row_h=0.5,
          bold_cells={(1, 1), (2, 1), (3, 2), (4, 2), (5, 2), (6, 2)}, align_right_from=1)
    caption(s, 6.3, TOP + 4.1, 6.43, "Bold: lowest error in each row.")
    text(s, 6.3, TOP + 4.45, 6.43, 1.0, "Largest single cost for our model: the car body, 4.66 to 11.96 pixels.",
         size=16, bold=True)

    # 16 --------------------------------------------------------- training curves & ablation
    s = d.content(P3, "Training curves and test-time averaging",
                  "Training: 150 epochs, best validation grid error 4.77, 4.81 and 4.79 pixels at epochs 139, 134 and "
                  "141; the three seeds end within 0.04 pixels. Test-time averaging (Figure 48d) is almost free in the "
                  "pipeline, which predicts the lens once per video from many frames.")
    picture(s, fig[42], MX, TOP - 0.05, W - 2 * MX, 2.75)
    caption(s, MX, TOP + 2.7, W - 2 * MX, "Our model on Fisheye Dataset, 3 seeds: training and validation grid error "
            "per epoch", align=PP_ALIGN.CENTER)
    bar_chart(s, MX, TOP + 3.05, 6.6, 2.45, ["1 pass", "+ mirrored", "8 rotated or mirrored", "2 seeds × 8"],
              [("Grid error", (4.67, 4.55, 4.51, 4.27))], [ACCENT], title="Test-time averaging, mean grid error "
              "(pixels)", vmax=5.5, label_size=13, gap=70, point_colors=[GRAY, ACCENT, ACCENT, ACCENT],
              name="Averaging chart", axis_format="0")
    text(s, 7.5, TOP + 3.15, 5.23, 2.3, [
        B("No overfitting: gap between validation and training error settles at about 1 pixel"),
        B("Error measured only inside the rim: ours 4.41, TinyViT-5M 4.98, TinyCNN 8.02 pixels; same order"),
    ], size=16, space_after=5)

    # 17 --------------------------------------------------------- detectors
    s = d.content(P3, "Detection models on flat test images",
                  "BezierLaneNet (ResNet-18): 4.10 M parameters at inference, existence threshold 0.8 chosen on the dev "
                  "set. YOLO26n: 2.38 M parameters, 5.3 GFLOPs, fine-tuned from COCO for 60 epochs. Recall is lower "
                  "than precision for every class, mainly small distant objects.")
    bar_chart(s, MX, TOP - 0.05, 6.0, 4.65, ["TuSimple", "CULane", "CurveLanes", "Overall"],
              [("Precision", (0.919, 0.889, 0.844, 0.861)), ("Recall", (0.817, 0.900, 0.797, 0.830)),
               ("F1", (0.865, 0.894, 0.820, 0.845))], [GRAY, BLUE, ACCENT], title="BezierLaneNet: lanes",
              number_format="0.00", vmax=1.0, legend=True, label_size=11, gap=60, name="Lane chart")
    bar_chart(s, 6.73, TOP - 0.05, 6.0, 4.65, ["pedestrian", "bicycle", "motorcycle", "vehicle", "all"],
              [("mAP50", (0.56, 0.42, 0.72, 0.81, 0.63)), ("mAP50-95", (0.30, 0.24, 0.47, 0.55, 0.39))],
              [ACCENT, GRAY], title="YOLO26n: road users", number_format="0.00", vmax=1.0, legend=True,
              label_size=11, gap=60, name="Detection chart")
    text(s, MX, TOP + 4.75, W - 2 * MX, 0.7, [[("Lane F1 0.845", dict(bold=True, color=ACCENT)),
                                               ("  on 1,987 test images  ·  ", {}),
                                               ("YOLO26n mAP50 0.630, mAP50-95 0.391", dict(bold=True, color=ACCENT)),
                                               ("  on 3,000 test images", {})]], size=18, align=PP_ALIGN.CENTER)

    # 18 --------------------------------------------------------- raw vs undistorted
    s = d.content(P3, "Flat-image detectors: raw fisheye against undistorted",
                  "Three frames of the street video through the dashboard in side-by-side mode, lens from 40 frames, "
                  "pipeline thresholds, no retraining (Figure 52). Unlabelled frames: these observations are only "
                  "indicative.")
    picture(s, fig[52], MX, TOP - 0.05, 4.2, 5.5)
    rows = [["Three street frames", "Raw fisheye", "Undistorted"],
            ["Lanes returned", "6, 4, 4", "3, 3, 2"],
            ["Lane confidence", "0.82–0.99", "0.92–1.00"],
            ["Lanes on real markings", "Only near the centre", "Each on a line or road edge"],
            ["Boxes from YOLO26n", "8", "9"],
            ["Boxes kept by the pipeline", "1", "6"],
            ["Forward collision caution", "None", "Frame 2, TTC 6.7 s"]]
    table(s, 5.2, TOP, 7.53, rows, [2.9, 2.1, 2.53], size=16, row_h=0.56, align_right_from=1)
    text(s, 5.2, TOP + 4.15, 7.53, 1.3, [
        B("Raw frames: objects squeezed toward the centre, box bottoms in the upper half, dropped by the pipeline"),
        B("Full pipeline on a Kaggle T4: models about 80 FPS, end to end about 26 FPS"),
    ], size=16, space_after=4)

    # 19 --------------------------------------------------------- architecture
    P4 = "Part 4  ·  Product and architecture"
    s = d.content(P4, "System architecture: three Docker services",
                  "docker compose up starts the dashboard, Prometheus and Grafana. Checkpoints, training logs and the "
                  "sample video are mounted read-only; saved frames and recordings live in a named volume. Images: CPU "
                  "3.21 GB, GPU 10.8 GB. Tested on 2026-11-12: CPU 4.5 FPS, GPU 20.2 FPS (side by side, FP32, RTX 4060).")
    # inputs
    ins = ["Video file or image", "USB camera", "RTSP / HTTP stream"]
    for i, t in enumerate(ins):
        b = box(s, MX, TOP + 0.55 + i * 1.0, 2.2, 0.75, LIGHT, line=LINE)
        shape_text(b, t, size=15)
        connector(s, MX + 2.2, TOP + 0.93 + i * 1.0, 3.35, TOP + 1.95)
    text(s, MX, TOP + 0.05, 2.2, 0.4, "Inputs", size=16, bold=True, color=MUTED)
    # dashboard container
    c = box(s, 3.35, TOP, 5.2, 3.9, WHITE, line=ACCENT, radius=0.03, name="Dashboard container")
    text(s, 3.55, TOP + 0.1, 4.8, 0.4, "dashboard  ·  port 8501", size=17, bold=True, color=ACCENT)
    inner = [("REST API (Flask + waitress)", "JSON, Swagger at /api/docs"),
             ("Inference engine", "our model, YOLO26n, BezierLaneNet, OC-SORT, warning module"),
             ("MJPEG video streams", "fisheye, undistorted, source"),
             ("/metrics", "Prometheus text format")]
    for i, (t, sub) in enumerate(inner):
        b = box(s, 3.55, TOP + 0.6 + i * 0.8, 4.8, 0.68, LIGHT)
        shape_text(b, [[(t, dict(bold=True, size=15))], [(sub, dict(size=13, color=MUTED))]], align=PP_ALIGN.LEFT,
                   margin=0.12)
    # browser
    b = box(s, 3.35, TOP + 4.2, 5.2, 0.85, INK)
    shape_text(b, [[("Browser: dashboard UI", dict(bold=True, color=WHITE, size=16))],
                   [("polls /api/state, shows MJPEG streams", dict(color=LINE, size=13))]])
    connector(s, 5.95, TOP + 4.2, 5.95, TOP + 3.9, color=ACCENT)
    # prometheus & grafana
    p = box(s, 9.35, TOP + 0.5, 3.38, 1.25, LIGHT, line=LINE)
    shape_text(p, [[("Prometheus  ·  9090", dict(bold=True, size=16))],
                   [("scrapes /metrics every 5 s, keeps 15 days", dict(size=13, color=MUTED))]])
    g = box(s, 9.35, TOP + 2.35, 3.38, 1.25, LIGHT, line=LINE)
    shape_text(g, [[("Grafana  ·  3000", dict(bold=True, size=16))],
                   [("dashboard “Fisheye ADAS”, 24 panels", dict(size=13, color=MUTED))]])
    connector(s, 9.35, TOP + 1.12, 8.55, TOP + 3.02, color=GRAY)
    connector(s, 11.04, TOP + 2.35, 11.04, TOP + 1.75, color=GRAY)
    text(s, 9.35, TOP + 3.85, 3.38, 1.4, [
        B("HTTP REST between services"),
        B("Missing checkpoint: page and /api/health report it (HTTP 503), the stack still starts"),
    ], size=14, space_after=3)

    # 20 --------------------------------------------------------- UI
    s = d.content(P4, "User interface: input, output and feedback",
                  "Live tab of the dashboard running in the GPU Docker stack on the sample street video, side-by-side "
                  "mode: detectors on the raw fisheye frame (A) and on the frame undistorted with our model (B). Left: "
                  "source and the lens estimated once from 40 frames (f = 203.5 pixels).")
    pic = picture(s, shots["live"], MX, TOP, 7.4, 5.0, name="Dashboard live tab")
    caption(s, MX, pic.bottom_in + 0.05, 7.4, "Live tab, side by side: raw fisheye (A) and undistorted (B), "
            "RTX 4060 laptop GPU")
    feats = [("Input", "Sample video, uploaded video or image, camera, RTSP or HTTP stream"),
             ("Output", "Fisheye, undistorted or side-by-side view with boxes, lanes, ego lane, warning level and "
                        "risk timeline"),
             ("Feedback and history", "Save frame with Correct or Wrong and the ground truth (level, lanes, "
                                      "vehicles); saved frames can be edited or deleted"),
             ("Settings", "FP32 or FP16, lens model (ours, TinyViT, TinyCNN), thresholds, turn signal, vehicle "
                          "width; model comparison tab")]
    for i, (t, sub) in enumerate(feats):
        y = TOP + i * 1.36
        badge(s, 8.3, y + 0.05, str(i + 1), d=0.48, color=ACCENT, size=15)
        text(s, 8.95, y, 3.8, 0.4, t, size=18, bold=True)
        text(s, 8.95, y + 0.4, 3.8, 0.95, sub, size=14, color=MUTED)

    # 20b -------------------------------------------------------- UI details
    s = d.content(P4, "User interface: settings, feedback and saved frames",
                  "Gear menu: every setting of the pipeline. Save frame: stores the frame with what the models "
                  "predicted and, optionally, the correct answer as ground truth. Saved frames: the history, with the "
                  "share of frames whose predicted warning level matches the ground truth.")
    panels = [("gear", MX, 2.75, "Settings menu on the player"),
              ("save", MX + 3.05, 4.0, "Save frame with the ground truth")]
    for key, x, w, cap in panels:
        pic = picture(s, shots[key], x, TOP, w, 4.75, align="left")
        caption(s, x, pic.bottom_in + 0.05, w, cap)
    x = MX + 7.35
    pic = picture(s, shots["history"], x, TOP, W - MX - x, 2.6, align="left")
    caption(s, x, pic.bottom_in + 0.05, W - MX - x, "Saved frames: history and agreement with the ground truth")
    text(s, x, pic.bottom_in + 0.5, W - MX - x, 2.0, [
        B("Precision FP32 or FP16, lens model, number of frames for the lens estimate"),
        B("Saved frames can be filtered, edited or deleted, and exported as JSON"),
    ], size=15, space_after=4)

    # 21 --------------------------------------------------------- optimisation benchmark
    s = d.content(P4, "Inference optimisation: before and after",
                  "Machine: RTX 4060 Laptop GPU and Intel CPU, PyTorch 2.14.1, 2026-11-11. Median latency, batch 1, "
                  "network only unless noted. ONNX INT8 uses static quantisation calibrated on 200 test images; its "
                  "grid error is on the other 4,280. Full pipeline memory is the VRAM peak with all models loaded. "
                  "Source: docs/evidence/optimization_benchmark.md.")
    rows = [["Model", "Configuration", "Device", "Latency (ms)", "Change", "Memory (MB)", "Accuracy"],
            ["Our model", "PyTorch FP32", "CPU", "5.96", "", "29.2", "4.67 pixels"],
            ["Our model", "ONNX Runtime FP32", "CPU", "2.42", "−59%", "24.6", "4.67 pixels"],
            ["Our model", "ONNX Runtime INT8", "CPU", "1.11", "−81%", "–", "20.99 pixels"],
            ["Our model", "PyTorch FP16", "GPU", "2.31", "+27%", "354 (was 674)", "5.25 pixels"],
            ["YOLO26n", "PyTorch FP32", "CPU", "32.13", "", "–", "box F1 99.84%"],
            ["YOLO26n", "ONNX Runtime FP32", "CPU", "21.18", "−34%", "67.1", "box F1 92.52%"],
            ["Full pipeline", "PyTorch FP32", "GPU", "29.06 (34.4 FPS)", "", "363.1", "–"],
            ["Full pipeline", "PyTorch FP16", "GPU", "32.08 (31.2 FPS)", "+10%", "372.8", "–"]]
    table(s, MX, TOP, W - 2 * MX, rows, [1.75, 2.25, 0.95, 2.05, 1.0, 1.75, 2.38], size=15, row_h=0.5,
          bold_cells={(3, 3), (2, 6), (1, 6), (2, 5), (6, 3), (7, 3), (7, 5)}, align_right_from=2)
    caption(s, MX, TOP + 4.6, W - 2 * MX, "Change: latency against FP32 on the same device. Accuracy: grid error on "
            "the test set (our model); box F1 at IoU 0.5 against the GPU FP32 output on street frames (YOLO26n).")
    text(s, MX, TOP + 5.0, W - 2 * MX, 0.45, "Grid error, lower is better; bold marks the best value in each "
         "column group.", size=14, color=MUTED)

    # 22 --------------------------------------------------------- CI/CD + monitoring
    s = d.content(P4, "MLOps: CI/CD pipeline on GitHub Actions",
                  "CI (.github/workflows/ci.yml) runs on every push or pull request to main: Ruff lint, then the 24 "
                  "tests not marked slow, with a JUnit report. CD (cd.yml) starts when CI succeeds on main: builds the "
                  "Docker image, pushes it to ghcr.io and smoke-tests it. The deploy job is skipped because no server "
                  "is configured (repository variable DEPLOY_HOST not set). History as of 2026-11-20: CI 5 of 5 and "
                  "CD 2 of 2 runs passed.")
    steps = [("Push to main", "", INK), ("Lint", "Ruff", INK2), ("Tests", "pytest + JUnit report", INK2),
             ("Build image", "docker/Dockerfile", ACCENT), ("Push", "ghcr.io, latest + commit", ACCENT),
             ("Smoke test", "page, API, /metrics", ACCENT), ("Deploy", "over SSH, optional", GRAY)]
    gap = 0.3
    sw = (W - 2 * MX - gap * 6) / 7
    for i, (t, sub, col) in enumerate(steps):
        x = MX + i * (sw + gap)
        b = box(s, x, TOP + 0.35, sw, 1.05, col, radius=0.12)
        para = [[(t, dict(bold=True, size=15, color=WHITE))]]
        if sub:
            para.append([(sub, dict(size=12, color=WHITE))])
        shape_text(b, para, margin=0.06)
        if i:
            connector(s, x - gap + 0.03, TOP + 0.875, x - 0.03, TOP + 0.875, color=GRAY)
    text(s, MX, TOP - 0.05, 3, 0.35, "CI", size=14, bold=True, color=MUTED)
    text(s, MX + 3 * (sw + gap), TOP - 0.05, 3, 0.35, "CD", size=14, bold=True, color=ACCENT)
    y0 = TOP + 1.7
    text(s, MX, y0, 5.6, 0.4, "Job graphs of the latest runs", size=18, bold=True, font=HEAD)
    pic = picture(s, shots["gh_ci"], MX, y0 + 0.45, 5.6, 1.46, align="left", name="CI job graph")
    caption(s, MX, pic.bottom_in + 0.02, 5.6, "CI #5: lint 21 s, then test 1 min 7 s")
    pic = picture(s, shots["gh_cd"], MX, pic.bottom_in + 0.4, 5.6, 1.46, align="left", name="CD job graph")
    caption(s, MX, pic.bottom_in + 0.02, 5.6, "CD #2: image 1 min 28 s; deploy skipped (no server configured)")
    x = MX + 5.95
    text(s, x, y0, W - MX - x, 0.4, "Run history", size=18, bold=True, font=HEAD)
    pic = picture(s, shots["gh_runs"], x, y0 + 0.45, W - MX - x, 3.0, align="left", name="Actions run history")
    caption(s, x, pic.bottom_in + 0.02, W - MX - x, "Actions tab: CI 5 / 5 and CD 2 / 2 runs passed; each CD run "
            "follows a successful CI run")

    # 22b -------------------------------------------------------- monitoring
    s = d.content(P4, "Monitoring: Prometheus and Grafana",
                  "Prometheus scrapes the dashboard's /metrics endpoint every 5 s and keeps 15 days. Grafana opens the "
                  "“Fisheye ADAS” dashboard (24 panels) as its home page; viewing needs no login. Screenshot taken while "
                  "the GPU stack played the sample video (last 15 minutes).")
    pic = picture(s, shots["grafana"], MX, TOP, 8.4, 4.9, align="left", name="Grafana")
    caption(s, MX, pic.bottom_in + 0.05, 8.4, "Grafana “Fisheye ADAS” during a session on the sample video "
            "(GPU stack, RTX 4060 laptop)")
    x = MX + 8.75
    text(s, x, TOP, W - MX - x, 0.45, "What is measured", size=20, bold=True, font=HEAD)
    text(s, x, TOP + 0.5, W - MX - x, 4.5, [
        B("Processing rate and latency per stage"),
        B("Detections and warning frames per second"),
        B("Requests per second, mean and slowest response time, errors per endpoint"),
        B("CPU, memory, GPU use and GPU memory"),
        B("Saved frames by rating"),
    ], size=16, space_after=6)

    # 23 --------------------------------------------------------- testing
    s = d.content(P4, "System testing: unit, integration and load",
                  "pytest: 29 passed in 27.5 s on the machine with the checkpoints; CI runs the 24 tests not marked "
                  "slow. Load test with Locust: each user polls /api/state every 250 ms like an open dashboard tab, "
                  "45 s per step, load generator on the same RTX 4060 laptop. Source: docs/evidence.")
    text(s, MX, TOP, 5.2, 0.45, "Unit and integration: 29 / 29 passed", size=20, bold=True, font=HEAD)
    rows = [["Test file", "Tests", "Covers"],
            ["test_risk_assessment", "8", "Warning rules"],
            ["test_api", "7", "Every HTTP endpoint, API docs"],
            ["test_extras", "5", "Feedback store, metrics"],
            ["test_inference", "5", "Real checkpoints, FP16 = FP32"],
            ["test_lens_curve", "4", "Least squares, monotone radii"]]
    table(s, MX, TOP + 0.5, 5.4, rows, [1.95, 0.7, 2.75], size=14, row_h=0.5, align_right_from=1, left_cols={2})
    box(s, MX, TOP + 3.75, 5.4, 1.1, LIGHT)
    text(s, MX + 0.2, TOP + 3.85, 5.0, 0.95, [
        [("UAT (SUS / CSAT)", dict(bold=True))],
        [("Not carried out in this version.", dict(color=MUTED))],
    ], size=16, space_after=4)
    text(s, 6.3, TOP, 6.43, 0.45, "Load test (Locust)", size=20, bold=True, font=HEAD)
    rows = [["Users", "RPS", "Failures", "Mean (ms)", "95th pct (ms)", "Video FPS"],
            ["10", "33.1", "0.00%", "3.4", "8", "17.0"],
            ["50", "181.8", "0.00%", "3.5", "8", "16.1"],
            ["100", "368.5", "0.00%", "4.0", "9", "14.6"],
            ["200", "738.2", "0.00%", "5.1", "11", "12.8"],
            ["400", "1,307.2", "0.00%", "24.6", "53", "8.7"]]
    table(s, 6.3, TOP + 0.5, 6.43, rows, [0.85, 1.05, 1.1, 1.1, 1.25, 1.08], size=15, row_h=0.5,
          align_right_from=0)
    text(s, 6.3, TOP + 3.65, 6.43, 1.8, [
        B("0% failures up to 400 concurrent users; highest throughput 1,307 requests per second"),
        B("Video processing slows from about 17.5 FPS with no load to 8.7 FPS at 400 users"),
    ], size=16, space_after=4)

    # 24 --------------------------------------------------------- demo
    s = d.dark("Live demo, or the backup video if the network or the server fails. Suggested order: open the sample "
               "street video, wait for the lens estimate, switch to side-by-side, show a warning, save a frame with "
               "ground truth, open Grafana.")
    ring(s, 9.95, 3.75, 2.75, ACCENT, 7)
    text(s, MX, 0.7, 6.5, 0.4, "PART 4  ·  PRODUCT DEMO", size=14, color=ACCENT, bold=True)
    text(s, MX, 1.2, 6.5, 1.0, "Live demo", size=44, color=WHITE, bold=True, font=HEAD)
    text(s, MX, 2.2, 6.4, 0.9, "Placeholder: this slide will be replaced with our program or the backup demo video "
         "(3–5 minutes).", size=18, color=LINE)
    flow = ["Open the sample street video or the fisheye camera", "Lens estimated once from the first frames",
            "Side-by-side: raw fisheye and undistorted view", "Boxes, lanes, ego lane and warning level",
            "Save a frame with the ground truth", "Grafana: live metrics of the session"]
    for i, t in enumerate(flow):
        y = 3.35 + i * 0.6
        badge(s, MX, y, str(i + 1), d=0.44, color=ACCENT, size=14)
        text(s, MX + 0.65, y + 0.03, 6.0, 0.45, t, size=18, color=WHITE)
    placeholder(s, 7.9, 1.7, 4.1, 4.1, "Demo video", "Insert video here", dark=True)

    # 25 --------------------------------------------------------- summary
    P5 = "Part 5  ·  Conclusion"
    s = d.content(P5, "Summary of results",
                  "From Section VII.1 of the report. On WoodScape the approach does not hold yet; see limitations.")
    stats = [("4.67", "pixels", "grid error of our model on the synthetic test set (0.33 M parameters, 2.5 ms)"),
             ("2.44", "pixels", "straight-line error on our street camera; raw frame 16.14"),
             ("70,000", "images", "synthetic fisheye dataset, split by place"),
             ("0.845", "F1", "BezierLaneNet on flat test images; YOLO26n mAP50 0.630"),
             ("34.4", "FPS", "full pipeline on an RTX 4060 laptop GPU (29 ms per frame)"),
             ("29 / 29", "tests", "passed; 0% failures at 400 concurrent users")]
    cw = (W - 2 * MX - 0.6) / 3
    for i, (v, u, lab) in enumerate(stats):
        x, y = MX + (i % 3) * (cw + 0.3), TOP + 0.05 + (i // 3) * 2.7
        box(s, x, y, cw, 2.45, ACCENT_T if i < 2 else LIGHT)
        text(s, x + 0.3, y + 0.25, cw - 0.6, 0.9, [[(v, dict(size=40, bold=True, color=ACCENT)),
                                                    ("  " + u, dict(size=18, color=MUTED))]])
        text(s, x + 0.3, y + 1.2, cw - 0.6, 1.15, lab, size=16)

    # 26 --------------------------------------------------------- self-assessment
    s = d.content(P5, "Self-assessment: Task 3 checklist",
                  "Status as of 2026-11-20. Items for LLM/RAG topics do not apply. Team: check every status before "
                  "the review.")
    DONE, PROG, TODO, NA = ("Done", GREEN), ("In progress", AMBER), ("Not done", RED), ("N/A", GRAY)
    items = [("UI/UX: input, display, history, feedback", DONE), ("Streaming response (LLM/RAG)", NA),
             ("Model optimisation (FP16, ONNX, INT8)", DONE), ("Latency and memory benchmark", DONE),
             ("Citation and guardrails (RAG)", NA), ("CI/CD pipeline (GitHub Actions)", DONE),
             ("Docker Compose services", DONE), ("Monitoring (Prometheus + Grafana)", DONE),
             ("Unit and integration tests", DONE), ("Load test (RPS, latency)", DONE),
             ("UAT (SUS / CSAT)", TODO), ("Thesis report", PROG),
             ("Citation style and plagiarism check", PROG), ("Defence slides", PROG),
             ("Slide review (font, tables, visuals)", PROG), ("Repository: README, Docker, API docs", DONE),
             ("Public checkpoints and dataset", TODO), ("Demo video (3–5 minutes)", TODO)]
    cw = (W - 2 * MX - 0.4) / 3
    for i, (t, (lab, col)) in enumerate(items):
        x, y = MX + (i // 6) * (cw + 0.2), TOP + (i % 6) * 0.86
        box(s, x, y, cw, 0.74, LIGHT)
        badge(s, x + 0.12, y + 0.17, str(i + 1), d=0.4, color=INK, size=12)
        text(s, x + 0.62, y + 0.05, cw - 2.0, 0.64, t, size=14, anchor=MSO_ANCHOR.MIDDLE)
        chip(s, x + cw - 1.32, y + 0.2, 1.2, lab, col, size=12)

    # 27 --------------------------------------------------------- limitations & future work
    s = d.content(P5, "Limitations and future work",
                  "From Sections VI.2, VI.3 and VII.3 of the report and the optimisation benchmark.")
    cw = (W - 2 * MX - 0.3) / 2
    box(s, MX, TOP, cw, 5.4, LIGHT)
    text(s, MX + 0.3, TOP + 0.15, cw - 0.6, 0.45, "Limitations", size=22, bold=True, font=HEAD)
    text(s, MX + 0.3, TOP + 0.7, cw - 0.6, 4.6, [
        B("Real-camera evaluation: one target camera; on WoodScape all light models are worse than the mean lens "
          "(ours 31.4 against 19.2 pixels)"),
        B("Centre assumed at the image centre, fx = fy; car body in view raises our error from 4.66 to 11.96 pixels"),
        B("Detection on undistorted frames checked only qualitatively, without labels"),
        B("Warning thresholds not tuned with vehicle speed; time to collision assumes a constant closing speed"),
        B("Lines near the rim stay slightly curved, so the pipeline keeps a cropped view (57.5° at the edges)"),
        B("INT8 raises the grid error from 4.67 to 20.99 pixels; no UAT yet"),
    ], size=15, space_after=5)
    x = MX + cw + 0.3
    box(s, x, TOP, cw, 5.4, ACCENT_T)
    text(s, x + 0.3, TOP + 0.15, cw - 0.6, 0.45, "Future work", size=22, bold=True, font=HEAD)
    text(s, x + 0.3, TOP + 0.7, cw - 0.6, 4.6, [
        B("Real fisheye evaluation set with lane and box labels on undistorted frames"),
        B("Synthetic data with off-centre lenses, fx different from fy, rectangular frames and car-body occlusion"),
        B("A branch that predicts the distortion centre, or centre detection from the image circle"),
        B("Light fine-tuning of the two detectors on undistorted images"),
        B("Optimise and deploy the pipeline on an embedded device"),
    ], size=15, space_after=5)

    # 28 --------------------------------------------------------- thank you
    s = d.dark("Thank the committee, the supervisors and the reviewers. Open for questions.")
    ring(s, 9.95, 3.75, 2.75, ACCENT, 7)
    picture(s, disc, 7.35, 1.15, 5.2, 5.2)
    text(s, MX, 2.2, 6.5, 1.2, "Thank you", size=54, color=WHITE, bold=True, font=HEAD)
    text(s, MX, 3.45, 6.5, 1.3, "To the committee, our supervisors Nguyen Xuan Huy and Nguyen Quoc Trung, and the "
         "reviewers Nguyễn Trọng Tài and Lê Phú Nguyên.", size=20, color=LINE)
    text(s, MX, 4.8, 6.5, 0.7, "Questions and answers", size=26, color=ACCENT, bold=True, font=HEAD)

    d.save()
    return d.n


def crop_shots(dst: Path) -> dict[str, Path]:
    out = {}
    for key, (fn, bx) in CROPS.items():
        fp = dst / f"shot_{key}.png"
        Image.open(SHOTS / fn).convert("RGB").crop(bx).save(fp)
        out[key] = fp
    return out


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fig = extract_figures(tmp)
        disc = fisheye_disc(tmp)
        n = build(fig, disc, crop_shots(tmp))
    print(f"{OUT}  ({n} slides, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
