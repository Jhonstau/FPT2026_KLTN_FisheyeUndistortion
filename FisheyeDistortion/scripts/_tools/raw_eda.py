"""
EDA of the raw v3 sources (before any distortion) plus a local gallery to browse every picture.

Sources: the panoramas that go into the Kaggle dataset (Poly Haven, Poly Haven extra from OpenPano,
ambientCG, HDRMaps) and the local flat-photo samples (BDD100K, IDD, Mapillary; Kaggle holds ~24k more).
Per image: size, brightness, saturation, sharpness (Laplacian variance at 1024 px wide), and line count
(straight segments found by a probabilistic Hough transform: a rough measure of how much geometry the
scene gives the model to read the bending from).

Writes out/raw_eda/{summary.txt, raw_stats.csv, raw_eda.png} and out/raw_eda/gallery.html with
thumbnails (open it in a browser; click a picture for the full image, filter by source, sort by any measure).

Usage
-----
    python raw_eda.py
"""

import html
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "media"
OUT = ROOT / "out" / "raw_eda"
SOURCES = [("panorama: Poly Haven", "pano", MEDIA / "pano_dl"),
           ("panorama: Poly Haven extra", "pano", MEDIA / "pano_ph_extra"),
           ("panorama: ambientCG", "pano", MEDIA / "pano_acg"),
           ("panorama: HDRMaps", "pano", MEDIA / "pano_hdrmaps"),
           ("flat: BDD100K", "flat", MEDIA / "flat_dl" / "flat_samples" / "bdd100k"),
           ("flat: IDD", "flat", MEDIA / "flat_dl" / "flat_samples" / "idd"),
           ("flat: Mapillary", "flat", MEDIA / "flat_dl" / "flat_samples" / "mapillary")]
COL = ["#2a78d6", "#6250d6", "#1baf7a", "#008300", "#eb6834", "#eda100", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def measure(path: Path, kind: str):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    if kind == "pano":                                  # the band a fisheye actually uses: horizon +-60 deg
        img = img[int(h * 30 / 180):int(h * 150 / 180)]
    s = 1024 / img.shape[1]
    small = cv2.resize(img, (1024, max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60, minLineLength=40, maxLineGap=4)
    return dict(width=w, height=h, short_side=min(w, h) if kind == "flat" else h,
                brightness=float(hsv[..., 2].mean()), saturation=float(hsv[..., 1].mean()),
                sharpness=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                lines=0 if lines is None else int(len(lines)))


def thumb(path: Path, kind: str, dst: Path):
    img = cv2.imread(str(path))
    tw = 480 if kind == "pano" else 300
    th = int(img.shape[0] * tw / img.shape[1])
    cv2.imwrite(str(dst), cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plots(df):
    names = [n for n, _, _ in SOURCES if n in set(df.source)]
    cols = [("brightness", "brightness (0-255)"), ("saturation", "saturation (0-255)"),
            ("sharpness", "sharpness (log10 Laplacian variance)"), ("lines", "straight segments found")]
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.2, 1, 1, 1, 1]))
    cnt = df.source.value_counts().reindex(names)
    axes[0].barh(range(len(names)), cnt.values, color=COL[:len(names)], height=0.6)
    axes[0].set_yticks(range(len(names)), names, fontsize=8)
    axes[0].invert_yaxis()
    for i, v in enumerate(cnt.values):
        axes[0].text(v, i, f" {v}", va="center", fontsize=8, color=INK)
    style(axes[0], "images per source (flat: local sample only)")
    for ax, (c, t) in zip(axes[1:], cols):
        data = [np.log10(df.loc[df.source == n, c] + 1) if c == "sharpness" else df.loc[df.source == n, c] for n in names]
        bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False)
        for patch, col in zip(bp["boxes"], COL):
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
            patch.set_edgecolor(col)
        for m in bp["medians"]:
            m.set_color(INK)
        ax.set_yticks(range(1, len(names) + 1), [""] * len(names))
        ax.invert_yaxis()
        style(ax, t)
    fig.tight_layout()
    fig.savefig(OUT / "raw_eda.png", dpi=120, facecolor=SURF)
    plt.close(fig)


GALLERY = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Raw Source Gallery</title>
<style>
:root{--bg:#fcfcfb;--fg:#0b0b0b;--mut:#52514e;--card:#f0efec;--acc:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--fg:#f0efec;--mut:#c3c2b7;--card:#2a2a28;--acc:#3987e5}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);padding:12px 16px;border-bottom:1px solid var(--card);z-index:2}
h1{font-size:18px;margin:0 0 8px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
select,input{background:var(--card);color:var(--fg);border:0;border-radius:6px;padding:6px 8px;font:inherit}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px;padding:16px}
.c{background:var(--card);border-radius:8px;overflow:hidden;cursor:pointer}
.c img{width:100%;display:block;aspect-ratio:2/1;object-fit:cover}
.c.flat img{aspect-ratio:16/9}
.m{padding:6px 8px;font-size:12px;color:var(--mut);line-height:1.4}
.m b{color:var(--fg);font-weight:600;word-break:break-all}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.92);display:none;flex-direction:column;align-items:center;justify-content:center;z-index:5;padding:16px}
#lb img{max-width:100%;max-height:85vh}
#lb div{color:#ddd;margin-top:8px;font-size:13px;text-align:center}
#n{color:var(--mut)}
</style></head><body>
<header><h1>Raw sources before distortion</h1><div class="bar">
<select id="src"><option value="">all sources</option></select>
<select id="sort"><option value="name">sort: name</option><option value="sharpness">sort: sharpness (low first)</option>
<option value="lines">sort: straight segments (low first)</option><option value="brightness">sort: brightness</option>
<option value="saturation">sort: saturation</option><option value="short_side">sort: resolution</option></select>
<input id="q" placeholder="search file name"><span id="n"></span></div></header>
<div class="grid" id="g"></div>
<div id="lb"><img id="lbi" alt=""><div id="lbt"></div><div>click or Esc to close, arrow keys for next / previous</div></div>
<script>
const D=__DATA__;let view=[],cur=-1;
const g=document.getElementById('g'),src=document.getElementById('src'),srt=document.getElementById('sort'),q=document.getElementById('q');
[...new Set(D.map(d=>d.source))].forEach(s=>{const o=document.createElement('option');o.value=s;o.textContent=s;src.appendChild(o)});
function meta(d){return `<b>${d.file}</b><br>${d.source} · ${d.width}×${d.height}<br>sharp ${Math.round(d.sharpness)} · lines ${d.lines} · bright ${Math.round(d.brightness)} · sat ${Math.round(d.saturation)}`}
function draw(){const s=src.value,k=srt.value,t=q.value.toLowerCase();
view=D.filter(d=>(!s||d.source==s)&&(!t||d.file.toLowerCase().includes(t)));
view.sort((a,b)=>k=='name'?a.file.localeCompare(b.file):a[k]-b[k]);
g.innerHTML=view.map((d,i)=>`<div class="c ${d.kind}" data-i="${i}"><img loading="lazy" src="${d.thumb}" alt=""><div class="m">${meta(d)}</div></div>`).join('');
document.getElementById('n').textContent=view.length+' images'}
function open_(i){cur=(i+view.length)%view.length;const d=view[cur];document.getElementById('lbi').src=d.full;document.getElementById('lbt').innerHTML=meta(d);document.getElementById('lb').style.display='flex'}
g.onclick=e=>{const c=e.target.closest('.c');if(c)open_(+c.dataset.i)};
document.getElementById('lb').onclick=()=>{document.getElementById('lb').style.display='none';cur=-1};
document.onkeydown=e=>{if(cur<0)return;if(e.key=='Escape')document.getElementById('lb').click();if(e.key=='ArrowRight')open_(cur+1);if(e.key=='ArrowLeft')open_(cur-1)};
[src,srt].forEach(x=>x.onchange=draw);q.oninput=draw;draw();
</script></body></html>"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thumbs").mkdir(exist_ok=True)
    rows = []
    for name, kind, d in SOURCES:
        if not d.exists():
            continue
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.stem.endswith("_mask"))
        for f in files:
            t = OUT / "thumbs" / f"{d.name}__{f.stem}.jpg"
            if not t.exists():
                thumb(f, kind, t)
            rows.append(dict(source=name, kind=kind, file=f.name, path=str(f),
                             thumb="thumbs/" + t.name, full=Path(os.path.relpath(f, OUT)).as_posix(),
                             **measure(f, kind)))
        print(f"{name}: {len(files)}", flush=True)
    df = pd.DataFrame(rows)
    df.drop(columns=["thumb", "full"]).to_csv(OUT / "raw_stats.csv", index=False)
    plots(df)
    g = df.groupby("source", sort=False).agg(images=("file", "size"), short_side_median=("short_side", "median"),
                                             brightness=("brightness", "median"), saturation=("saturation", "median"),
                                             sharpness=("sharpness", "median"), lines=("lines", "median"))
    (OUT / "summary.txt").write_text(g.round(0).to_string(), encoding="utf-8")
    print(g.round(0).to_string())
    data = df[["source", "kind", "file", "thumb", "full", "width", "height", "short_side",
               "brightness", "saturation", "sharpness", "lines"]].to_dict("records")
    (OUT / "gallery.html").write_text(GALLERY.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    print(f"[OK] {OUT / 'gallery.html'}")


if __name__ == "__main__":
    main()
