"""System figures (architecture and sequence diagram): deployment architecture and the sequence of one session.

    .venv/Scripts/python.exe docs/architecture/system_figures.py   # writes docs/architecture/figures/*.png

Block names follow docker-compose.yml, Pipeline/dashboard.py and Pipeline/dashboard_engine.py.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Calibri", "font.size": 10})

INK, MUTED = "#1F2A33", "#5B6770"
BLUE, BLUE_BG = "#1F4E8C", "#EAF1FB"
GREEN, GREEN_BG = "#1E6B52", "#E7F4EE"
ORANGE, ORANGE_BG = "#B35C00", "#FFF1E0"
GREY_BG = "#F2F4F5"


def box(ax, x, y, w, h, title, lines=(), edge=BLUE, fill=BLUE_BG, title_size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.3, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=edge)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.62 - i * 0.34, ln, ha="center", va="top", fontsize=9, color=INK)


def group(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                linewidth=1.0, edgecolor="#9AA5AD", facecolor=GREY_BG, linestyle=(0, (4, 3))))
    ax.text(x + 0.15, y + h - 0.12, label, ha="left", va="top", fontsize=9, color=MUTED, fontweight="bold")


def arrow(ax, p, q, label="", color=INK, both=False, label_dx=0.0, label_dy=0.12, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=11, linewidth=1.1,
                                 color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + label_dx, (p[1] + q[1]) / 2 + label_dy, label, ha="center", va="bottom",
                fontsize=8.5, color=MUTED)


def architecture():
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 10)
    ax.axis("off")

    box(ax, 0.3, 6.6, 3.0, 2.2, "Web browser", ["HTML, CSS, JavaScript page", "Live, Saved frames,", "Model comparison"],
        edge=GREEN, fill=GREEN_BG)
    box(ax, 0.3, 3.4, 3.0, 2.0, "Video sources", ["sample video, uploaded file,", "USB camera, RTSP stream"],
        edge=GREEN, fill=GREEN_BG)

    group(ax, 4.1, 0.5, 7.4, 9.0, "dashboard container (port 8501)")
    box(ax, 4.5, 7.1, 6.6, 1.8, "HTTP server (waitress) and REST API (Flask)",
        ["/api/state, /api/open, /api/control, /api/feedback, /api/history", "/stream (MJPEG), /metrics, /api/docs"])
    box(ax, 4.5, 3.0, 6.6, 3.6, "Processing engine (background thread)", [], edge=ORANGE, fill=ORANGE_BG)
    sub = [("Lens estimation", "our model, once per video"), ("Undistortion", "cv2.remap, every frame"),
           ("Detection", "YOLO26n, BezierLaneNet"), ("Tracking and warnings", "OC-SORT, rule module")]
    for i, (t, s) in enumerate(sub):
        xx = 4.75 + (i % 2) * 3.2
        yy = 4.75 - (i // 2) * 1.45
        ax.add_patch(FancyBboxPatch((xx, yy), 2.95, 1.15, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    linewidth=0.9, edgecolor=ORANGE, facecolor="white"))
        ax.text(xx + 1.475, yy + 0.8, t, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(xx + 1.475, yy + 0.38, s, ha="center", va="center", fontsize=8.5, color=MUTED)
    box(ax, 4.5, 0.9, 3.15, 1.6, "Model checkpoints", ["mounted read-only"], edge=MUTED, fill="white")
    box(ax, 7.95, 0.9, 3.15, 1.6, "File storage (volume)", ["feedback.jsonl, frames,", "logs, recordings"],
        edge=MUTED, fill="white")

    group(ax, 12.2, 0.5, 4.0, 9.0, "monitoring containers")
    box(ax, 12.5, 5.6, 3.4, 2.4, "Prometheus", ["port 9090", "scrapes /metrics every 5 s", "keeps 15 days"])
    box(ax, 12.5, 1.6, 3.4, 2.4, "Grafana", ["port 3000", "Fisheye ADAS dashboard"])

    arrow(ax, (3.3, 7.95), (4.5, 7.95), both=True)
    ax.text(3.9, 7.8, "HTTP: JSON,\nMJPEG video", ha="center", va="top", fontsize=8.5, color=MUTED)
    arrow(ax, (3.3, 4.4), (4.5, 4.4), "frames")
    arrow(ax, (7.8, 7.1), (7.8, 6.6), "", both=True)
    ax.text(7.95, 6.85, "state, controls, streams", fontsize=8.5, color=MUTED, va="center")
    arrow(ax, (6.07, 2.5), (6.07, 3.0), "")
    arrow(ax, (9.5, 3.0), (9.5, 2.5), "")
    arrow(ax, (12.5, 7.5), (11.1, 7.5))
    ax.text(11.8, 7.6, "GET\n/metrics", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    arrow(ax, (14.2, 4.0), (14.2, 5.6), "PromQL", label_dx=0.45, label_dy=-0.1)
    fig.tight_layout()
    fig.savefig(OUT / "system_architecture.png", dpi=220)
    plt.close(fig)


def sequence():
    actors = ["User", "Web page", "REST API", "Processing engine", "Models", "Prometheus"]
    xs = [1.0, 3.3, 5.7, 8.3, 10.9, 13.3]
    steps = [  # (from, to, label, dashed=return)
        (0, 1, "choose a source, press Open", False),
        (1, 2, "POST /api/open {kind, spec}", False),
        (2, 3, "open the video, start the thread", False),
        (2, 1, "200 OK", True),
        (3, 4, "our model on 40 sampled frames", False),
        (4, 3, "12 radii per frame; median curve, 8 lens parameters", True),
        (3, 3, "build the undistortion map once", False),
        ("loop", "for every frame"),
        (3, 3, "read the frame, cv2.remap", False),
        (3, 4, "YOLO26n and BezierLaneNet on the flat image", False),
        (4, 3, "boxes and lanes", True),
        (3, 3, "OC-SORT tracking, warning rules", False),
        (1, 2, "GET /api/state (every 250 ms), GET /stream", False),
        (2, 1, "state JSON, annotated MJPEG frames", True),
        ("end",),
        (0, 1, "press Save frame, enter the correct answer", False),
        (1, 2, "POST /api/feedback", False),
        (2, 2, "append to feedback.jsonl, save JPEG", False),
        (5, 2, "GET /metrics (every 5 s)", False),
    ]
    n = len(steps)
    fig, ax = plt.subplots(figsize=(11.5, 0.42 * n + 1.6))
    top = n * 0.55 + 0.6
    ax.set_xlim(0, 14.4)
    ax.set_ylim(-0.3, top + 0.9)
    ax.axis("off")
    for x, a in zip(xs, actors):
        ax.add_patch(FancyBboxPatch((x - 0.95, top), 1.9, 0.62, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    linewidth=1.2, edgecolor=BLUE, facecolor=BLUE_BG))
        ax.text(x, top + 0.31, a, ha="center", va="center", fontsize=10, fontweight="bold", color=BLUE)
        ax.plot([x, x], [0, top], color="#9AA5AD", linewidth=0.9, linestyle=(0, (4, 3)))
    y = top - 0.5
    loop_top = None
    for s in steps:
        if s[0] == "loop":
            loop_top = y + 0.25
            ax.text(xs[1] - 1.0, y + 0.05, "loop: " + s[1], fontsize=8.5, color=ORANGE, fontweight="bold")
            y -= 0.45
            continue
        if s[0] == "end":
            ax.add_patch(FancyBboxPatch((xs[1] - 1.1, y + 0.15), xs[4] - xs[1] + 2.0, loop_top - y - 0.15,
                                        boxstyle="round,pad=0.0,rounding_size=0.05", linewidth=1.0,
                                        edgecolor=ORANGE, facecolor="none"))
            y -= 0.35
            continue
        a, b, label, ret = s
        if a == b:
            x = xs[a]
            ax.add_patch(FancyArrowPatch((x, y + 0.1), (x, y - 0.15), arrowstyle="-|>", mutation_scale=10,
                                         linewidth=1.0, color=INK, connectionstyle="arc3,rad=-1.6"))
            ax.text(x + 0.42, y - 0.02, label, fontsize=8.5, color=INK, va="center")
        else:
            ax.add_patch(FancyArrowPatch((xs[a], y), (xs[b], y), arrowstyle="-|>", mutation_scale=10,
                                         linewidth=1.0, color=MUTED if ret else INK,
                                         linestyle=(0, (4, 2)) if ret else "-"))
            ax.text((xs[a] + xs[b]) / 2, y + 0.06, label, ha="center", va="bottom", fontsize=8.5,
                    color=MUTED if ret else INK)
        y -= 0.55
    fig.tight_layout()
    fig.savefig(OUT / "sequence_diagram.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    sequence()
    print("written to", OUT)
