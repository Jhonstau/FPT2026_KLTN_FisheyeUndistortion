"""Model comparison slides (16:9 HTML) built from the saved run files, the same numbers the dashboard tab showed.

    .venv/Scripts/python.exe docs/slides/make_comparison_slide.py      # writes docs/slides/model_comparison.html

Slide 1: lens estimation, baselines versus our model. Slide 2: the lane and vehicle detectors used in the pipeline.
YOLO11n is left out on purpose (not part of the report). Best value of each column in bold, units in every header.
"""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Pipeline"))
import dashboard_metrics as M  # noqa: E402

OUT = Path(__file__).resolve().parent / "model_comparison.html"
ROLE = {"Baseline": "Baseline", "Earlier proposal": "Reference (large)", "Proposed": "Proposed"}
GREEN, GREY = "#1E6B52", "#B9C6C0"


def bars(rows, key, unit, digits, lower_better, width=330, bar_h=26, gap=12, label_w=120):
    vals = [r[key] for r in rows]
    vmax = max(vals) or 1
    best = min(vals) if lower_better else max(vals)
    h = len(rows) * (bar_h + gap)
    out = [f'<svg viewBox="0 0 {label_w + width + 70} {h}" width="100%" role="img">']
    for i, r in enumerate(rows):
        y = i * (bar_h + gap)
        w = max(2, width * r[key] / vmax)
        ours = r["role"] == "Proposed"
        out.append(f'<text x="{label_w - 8}" y="{y + bar_h * 0.7}" text-anchor="end" class="bl{" ours" if ours else ""}">'
                   f'{html.escape(r["model"])}</text>')
        out.append(f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="3" '
                   f'fill="{GREEN if ours else GREY}"/>')
        out.append(f'<text x="{label_w + w + 8}" y="{y + bar_h * 0.7}" class="bv{" best" if r[key] == best else ""}">'
                   f'{r[key]:.{digits}f}</text>')
    out.append("</svg>")
    return "".join(out)


def fmt(v, d, best, sd=None):
    s = f"{v:.{d}f}" + (f' <span class="sd">± {sd:.{d}f}</span>' if sd else "")
    return f"<b>{s}</b>" if v == best else s


def slide_lens(u):
    rows = u["rows"]
    n = rows[0]["n_test"]
    cols = [("params_m", "Parameters (millions)", 2, True), ("cpu_ms", "CPU latency (ms)", 2, True),
            ("t4_ms", "T4 GPU latency (ms)", 2, True), ("grid_px", "Grid error (pixels)", 2, True),
            ("grid_px_unseen", "Grid error, unseen places (pixels)", 2, True), ("psnr", "PSNR, median (dB)", 2, False)]
    best = {k: (min if lo else max)(r[k] for r in rows) for k, _, _, lo in cols}
    head = "".join(f"<th>{h}</th>" for _, h, _, _ in cols)
    body = []
    for r in rows:
        cells = []
        for k, _, d, _ in cols:
            sd = r.get(k + "_sd") if k in ("grid_px", "psnr") and r["seeds"] > 1 else None
            cells.append(f"<td>{fmt(r[k], d, best[k], sd)}</td>")
        cls = ' class="ours"' if r["role"] == "Proposed" else ""
        body.append(f'<tr{cls}><td class="name">{html.escape(r["model"])}</td><td class="role">{ROLE[r["role"]]}</td>'
                    f'{"".join(cells)}<td>{r["seeds"]}</td></tr>')
    charts = [("grid_px", "Grid error", "pixels, lower is better", 2, True),
              ("psnr", "PSNR, median", "dB, higher is better", 2, False),
              ("cpu_ms", "CPU latency", "milliseconds per image, lower is better", 2, True),
              ("params_m", "Parameters", "millions, lower is better", 2, True)]
    ch = "".join(f'<div class="chart"><p class="ct">{t}</p><p class="cs">{s}</p>{bars(rows, k, s, d, lo, width=150, label_w=125, bar_h=24)}</div>'
                 for k, t, s, d, lo in charts)
    return f"""<section class="slide">
  <header><p class="kicker">Lens estimation</p><h1>Baselines versus our model</h1>
  <p class="sub">Fisheye Dataset test set, {n:,} images · mean ± standard deviation over seeds</p></header>
  <table><thead><tr><th>Model</th><th>Role</th>{head}<th>Seeds</th></tr></thead><tbody>{"".join(body)}</tbody></table>
  <div class="charts">{ch}</div>
  <p class="note">CPU latency: batch size 1, median of 5 × 30 runs on the same CPU, including the
  {u["polar_unwrap_ms"]:.2f} ms angle–radius resampling for our model. T4 latency: batch size 1, FP32.</p>
</section>"""


def slide_detectors(det, lane):
    y = det["YOLO26n"]
    a = y["rows"]["all"]
    fps = y.get("pipeline_fps") or {}
    classes = ["pedestrian", "bicycle", "motorcycle", "vehicle"]
    cls_rows = [{"model": c, "role": "Proposed", "v": y["rows"][c]["map50"]} for c in classes]
    bz = lane["BézierLaneNet-ResNet18"]
    t = bz["test"]
    ds = [{"model": k, "role": "Proposed", "v": v} for k, v in t["per_dataset"].items()]
    return f"""<section class="slide">
  <header><p class="kicker">Detection on flat images</p><h1>Lane and vehicle models used in the pipeline</h1>
  <p class="sub">Test sets of the cleaned flat-image datasets · trained on flat images only</p></header>
  <div class="two">
    <div class="panel">
      <h2>BezierLaneNet (ResNet-18)</h2>
      <div class="kpis">
        <div><b>{t["f1"]:.3f}</b><span>F1, test</span></div>
        <div><b>{t["precision"]:.3f}</b><span>precision</span></div>
        <div><b>{t["recall"]:.3f}</b><span>recall</span></div>
        <div><b>{bz["params_m"]:.2f}</b><span>parameters (millions)</span></div>
      </div>
      <p class="ct">F1 per source dataset</p><p class="cs">{t["n_test"]:,} test images</p>
      {bars(ds, "v", "", 3, False, width=470, label_w=140)}
    </div>
    <div class="panel">
      <h2>YOLO26n (vehicles and road users)</h2>
      <div class="kpis">
        <div><b>{a["map50"]:.3f}</b><span>mAP50</span></div>
        <div><b>{a["map50_95"]:.3f}</b><span>mAP50–95</span></div>
        <div><b>{a["precision"]:.3f}</b><span>precision</span></div>
        <div><b>{a["recall"]:.3f}</b><span>recall</span></div>
      </div>
      <p class="ct">mAP50 per class</p><p class="cs">{a["images"]:,} test images, {a["boxes"]:,} boxes</p>
      {bars(cls_rows, "v", "", 3, False, width=470, label_w=140)}
      <p class="note">{y["params_m"]:.2f} million parameters, {y["gflops"]:.1f} GFLOPs per 640 × 640 image.
      {f'Full pipeline on a Kaggle T4 GPU: {fps["end_to_end_fps"]:.1f} frames per second ({fps["model_only_fps"]:.1f} for the models alone).' if fps else ""}</p>
    </div>
  </div>
</section>"""


CSS = """
:root { --ink:#1F2A33; --muted:#5B6770; --line:#D9E1DD; --green:#1E6B52; --green-bg:#E7F4EE; --bg:#FFFFFF; }
* { box-sizing:border-box; }
html, body { margin:0; background:#E9EEEC; color:var(--ink); font-family:"Segoe UI", Calibri, Arial, sans-serif; }
body { padding:24px 16px; display:flex; flex-direction:column; align-items:center; gap:24px; }
.slide { width:1600px; height:900px; background:var(--bg); padding:56px 72px; position:relative; overflow:hidden;
  box-shadow:0 2px 16px rgba(0,0,0,.12); transform-origin:top center; }
.kicker { margin:0; font-size:20px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--green); }
h1 { margin:6px 0 4px; font-size:44px; line-height:1.15; }
.sub { margin:0 0 26px; font-size:20px; color:var(--muted); }
table { width:100%; border-collapse:collapse; font-size:20px; font-variant-numeric:tabular-nums; }
th { text-align:right; font-weight:600; color:var(--muted); font-size:18px; padding:8px 10px; border-bottom:2px solid var(--line); }
th:first-child, th:nth-child(2) { text-align:left; }
td { text-align:right; padding:10px; border-bottom:1px solid var(--line); }
td.name, td.role { text-align:left; white-space:nowrap; } td.role { color:var(--muted); }
tr.ours td { background:var(--green-bg); } tr.ours td.name { font-weight:700; color:var(--green); }
.sd { color:var(--muted); font-size:17px; font-weight:400; }
.charts { display:grid; grid-template-columns:repeat(4, 1fr); gap:28px; margin-top:30px; }
.ct { margin:0; font-size:20px; font-weight:700; } .cs { margin:2px 0 10px; font-size:18px; color:var(--muted); }
svg text { font-size:18px; fill:var(--ink); font-variant-numeric:tabular-nums; }
svg text.ours { font-weight:700; fill:var(--green); } svg text.best { font-weight:700; }
.note { position:absolute; left:72px; right:72px; bottom:36px; margin:0; font-size:18px; color:var(--muted); }
.panel .note { position:static; margin-top:14px; }
.two { display:grid; grid-template-columns:1fr 1fr; gap:48px; }
h2 { margin:0 0 16px; font-size:28px; }
.kpis { display:grid; grid-template-columns:repeat(4, 1fr); gap:12px; margin-bottom:26px; }
.kpis div { background:var(--green-bg); border-radius:8px; padding:14px 16px; }
.kpis b { display:block; font-size:34px; color:var(--green); font-variant-numeric:tabular-nums; }
.kpis span { font-size:18px; color:var(--muted); }
@media print { body { background:#fff; padding:0; gap:0; } .slide { box-shadow:none; page-break-after:always; transform:none !important; } }
@page { size:1600px 900px; margin:0; }
"""

FIT = """<script>
function fit(){var s=Math.min(1,(window.innerWidth-32)/1600);document.querySelectorAll('.slide').forEach(function(e){
e.style.transform='scale('+s+')';e.style.marginBottom=(900*(s-1))+'px';});}
addEventListener('resize',fit);fit();</script>"""


def main():
    u, det, lane = M.undistortion(), M.detection(), M.lane()
    if not (u and det and lane):
        sys.exit("run files missing: see Pipeline/dashboard_metrics.py for the paths")
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>Model Comparison</title><style>{CSS}</style></head><body>"
            f"{slide_lens(u)}{slide_detectors(det, lane)}{FIT}</body></html>")
    OUT.write_text(page, encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
