"""Report figures: architecture charts (block name + output size only) for the five networks of the report.

Output sizes are channels x height x width, taken from forward hooks on the real models
(our model 1x512x256 polar input, TinyCNN / TinyViT-5M 224x224, BezierLaneNet 288x800, YOLO26n 640x640).

    .venv/Scripts/python FisheyeDistortion/scripts/_tools/report_architecture_charts.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "models" / "kout" / "architecture"
X = "×"

BW, BH = 2.8, 0.72        # box size (inches)
PITCH_Y, PITCH_X = 0.98, 3.4
INK, FILL, IO_FILL = "#1f2937", "#eef2f7", "#ffffff"


def dims(*v):
    return f" {X} ".join(f"{x:,}" for x in v)


def chart(columns, path, links=(), titles=None, extra=None, bus=None):
    """columns: list of (direction, [ (name, size, is_io), ... ], row0). direction 'down' or 'up'.
    Boxes of a column are chained by arrows; consecutive columns are joined last box -> first box.
    links: extra arrows ((col, i), (col, j)). extra: list of (col, row, name, size, is_io) free boxes.
    bus: ([free box indices], free box index): lines from the right side of the sources down a common
    vertical line into the right side of the target (all in one column)."""
    pos = {}
    rows_max = 0
    for c, (direction, boxes, row0) in enumerate(columns):
        for i, _ in enumerate(boxes):
            r = row0 + i if direction == "down" else row0 + len(boxes) - 1 - i
            pos[(c, i)] = (c * PITCH_X, -r * PITCH_Y)
            rows_max = max(rows_max, r)
    free = {}
    for k, (c, r, *_rest) in enumerate(extra or []):
        free[k] = (c * PITCH_X, -r * PITCH_Y)
        rows_max = max(rows_max, r)

    ncol = max(len(columns), 1 + max((e[0] for e in (extra or [])), default=0))
    W = (ncol - 1) * PITCH_X + BW + 0.3 + (0.35 if bus else 0)
    H = rows_max * PITCH_Y + BH + 0.3 + (0.4 if titles else 0)
    fig = plt.figure(figsize=(W, H), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-BW / 2 - 0.15, W - BW / 2 - 0.15)
    top = BH / 2 + 0.15 + (0.4 if titles else 0)
    ax.set_ylim(top - H, top)
    ax.axis("off")

    def box(xy, name, size, io):
        x, y = xy
        ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.07",
                                    fc=IO_FILL if io else FILL, ec=INK, lw=1.1))
        ax.text(x, y + 0.15, name, ha="center", va="center", fontsize=12, color=INK)
        ax.text(x, y - 0.16, size, ha="center", va="center", fontsize=12, color=INK)

    def arrow(a, b):
        (x0, y0), (x1, y1) = a, b
        if abs(x0 - x1) < 1e-6:                        # vertical
            s = 1 if y1 > y0 else -1
            p0, p1 = (x0, y0 + s * BH / 2), (x1, y1 - s * BH / 2)
        elif abs(y0 - y1) < 1e-6:                      # horizontal
            s = 1 if x1 > x0 else -1
            p0, p1 = (x0 + s * BW / 2, y0), (x1 - s * BW / 2, y1)
        else:                                          # right then vertical-into-side: elbow
            s = 1 if x1 > x0 else -1
            xm = (x0 + s * BW / 2 + x1 - s * BW / 2) / 2
            ax.plot([x0 + s * BW / 2, xm, xm], [y0, y0, y1], color=INK, lw=1.1)
            p0, p1 = (xm, y1), (x1 - s * BW / 2, y1)
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1,
                                                          mutation_scale=11, shrinkA=0, shrinkB=1))

    for c, (_d, boxes, _r0) in enumerate(columns):
        for i, (name, size, io) in enumerate(boxes):
            box(pos[(c, i)], name, size, io)
            if i:
                arrow(pos[(c, i - 1)], pos[(c, i)])
        if c:
            arrow(pos[(c - 1, len(columns[c - 1][1]) - 1)], pos[(c, 0)])
    for k, (c, r, name, size, io) in enumerate(extra or []):
        box(free[k], name, size, io)
    for a, b in links:
        pa = pos[a] if a[0] != "x" else free[a[1]]
        pb = pos[b] if b[0] != "x" else free[b[1]]
        arrow(pa, pb)
    if bus:
        srcs, dst = bus
        xd, yd = free[dst]
        xl = xd + BW / 2 + 0.25
        for s in srcs:
            xs, ys = free[s]
            ax.plot([xs + BW / 2, xl], [ys, ys], color=INK, lw=1.1)
        ax.plot([xl, xl], [max(free[s][1] for s in srcs), yd], color=INK, lw=1.1)
        ax.annotate("", xy=(xd + BW / 2, yd), xytext=(xl, yd),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=11, shrinkA=0, shrinkB=1))
    if titles:
        for c, t in enumerate(titles):
            if t:
                ax.text(c * PITCH_X, top - 0.22, t, ha="center", va="center", fontsize=13,
                        fontweight="bold", color=INK)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / path, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / path)


def our_model():
    col1 = [("Fisheye frame", dims(3, 640, 640), True),
            ("Angle–radius resampling", dims(1, 512, 256), False),
            ("Convolution", dims(16, 256, 256), False)] + \
           [(f"Depthwise separable block {i}", s, False) for i, s in
            enumerate([dims(24, 128, 256), dims(32, 64, 128), dims(48, 32, 128),
                       dims(64, 16, 64), dims(96, 8, 64), dims(96, 8, 64)], 1)]
    col2 = [("Mean and maximum over angle", dims(192, 64), False),
            ("One-dimensional convolution 1", dims(96, 64), False),
            ("One-dimensional convolution 2", dims(96, 32), False),
            ("One-dimensional convolution 3", dims(64, 16), False)]
    col3 = [("Linear layer 1", dims(128), False),
            ("Linear layer 2", "12 radii", True)]
    chart([("down", col1, 0), ("up", col2, 5), ("down", col3, 5)], "our_model.png",
          titles=["Feature extractor", "Radial part", "Fully connected head"])


def tinycnn():
    col1 = [("Input image", dims(3, 224, 224), True),
            ("Convolution", dims(32, 112, 112), False)] + \
           [(f"Depthwise separable block {i}", s, False) for i, s in
            enumerate([dims(72, 56, 56), dims(72, 56, 56), dims(144, 28, 28), dims(144, 28, 28)], 1)]
    col2 = [(f"Depthwise separable block {i}", s, False) for i, s in
            enumerate([dims(240, 14, 14), dims(240, 14, 14), dims(384, 7, 7)], 5)] + \
           [("Average pooling", dims(384, 4, 4), False),
            ("Linear layer", "8 parameters", True)]
    chart([("down", col1, 0), ("up", col2, 1)], "tinycnn.png")


def tinyvit5m():
    col1 = [("Input image", dims(3, 224, 224), True),
            ("Patch embedding", dims(64, 56, 56), False),
            ("Stage 1: 2 convolution blocks", dims(64, 56, 56), False),
            ("Stage 2: 2 transformer blocks", dims(128, 28, 28), False)]
    col2 = [("Stage 3: 6 transformer blocks", dims(160, 14, 14), False),
            ("Stage 4: 2 transformer blocks", dims(320, 7, 7), False),
            ("Global average pooling", dims(320), False),
            ("Linear layer", "8 parameters", True)]
    chart([("down", col1, 0), ("up", col2, 0)], "tinyvit5m.png")


def bezierlanenet():
    col1 = [("Input image", dims(3, 288, 800), True),
            ("ResNet-18 stem", dims(64, 72, 200), False),
            ("ResNet-18 stage 1", dims(64, 72, 200), False),
            ("ResNet-18 stage 2", dims(128, 36, 100), False),
            ("ResNet-18 stage 3", dims(256, 18, 50), False)]
    col2 = [("Dilated block 1", dims(256, 18, 50), False),
            ("Dilated block 2", dims(256, 18, 50), False),
            ("Feature flip fusion", dims(256, 18, 50), False),
            ("Column pooling", dims(256, 50), False),
            ("One-dimensional convolutions", dims(256, 50), False)]
    extra = [(2, 0, "Existence scores", dims(1, 50), True),
             (2, 1, "Control points", dims(50, 4, 2), True)]
    chart([("down", col1, 0), ("up", col2, 0)], "bezierlanenet.png",
          links=[((1, 4), ("x", 0)), ((1, 4), ("x", 1))], extra=extra,
          titles=["Backbone", "Head", ""])


def yolo26n():
    a = [("Input image", dims(3, 640, 640), True),
         ("0 · Conv", dims(16, 320, 320), False),
         ("1 · Conv", dims(32, 160, 160), False),
         ("2 · C3k2", dims(64, 160, 160), False),
         ("3 · Conv", dims(64, 80, 80), False),
         ("4 · C3k2", dims(128, 80, 80), False),
         ("5 · Conv", dims(128, 40, 40), False),
         ("6 · C3k2", dims(128, 40, 40), False),
         ("7 · Conv", dims(256, 20, 20), False),
         ("8 · C3k2", dims(256, 20, 20), False),
         ("9 · SPPF", dims(256, 20, 20), False),
         ("10 · C2PSA", dims(256, 20, 20), False)]
    b = [("11 · Upsample", dims(256, 40, 40), False),
         ("12 · Concat with 6", dims(384, 40, 40), False),
         ("13 · C3k2", dims(128, 40, 40), False),
         ("14 · Upsample", dims(128, 80, 80), False),
         ("15 · Concat with 4", dims(256, 80, 80), False),
         ("16 · C3k2", dims(64, 80, 80), False),
         ("17 · Conv", dims(64, 40, 40), False),
         ("18 · Concat with 13", dims(192, 40, 40), False),
         ("19 · C3k2", dims(128, 40, 40), False),
         ("20 · Conv", dims(128, 20, 20), False),
         ("21 · Concat with 10", dims(384, 20, 20), False),
         ("22 · C3k2", dims(256, 20, 20), False)]
    # column b runs upward: box i sits on row 11 - i, so 16 -> row 6, 19 -> row 3, 22 -> row 0
    extra = [(2, 6, "23 · Detect, 80 × 80", dims(8, 80, 80), False),
             (2, 3, "23 · Detect, 40 × 40", dims(8, 40, 40), False),
             (2, 0, "23 · Detect, 20 × 20", dims(8, 20, 20), False),
             (2, 9, "Boxes and class scores", dims(8, 8400), True)]
    chart([("down", a, 0), ("up", b, 0)], "yolo26n.png",
          links=[((1, 5), ("x", 0)), ((1, 8), ("x", 1)), ((1, 11), ("x", 2))],
          extra=extra, bus=([0, 1, 2], 3), titles=["Backbone", "Neck", "Head"])


if __name__ == "__main__":
    our_model()
    tinycnn()
    tinyvit5m()
    bezierlanenet()
    yolo26n()
