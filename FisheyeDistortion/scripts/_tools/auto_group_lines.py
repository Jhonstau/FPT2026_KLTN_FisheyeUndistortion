"""
Auto-assign parallel groups to marked lines (line_marker JSON), so the calibration can fix the zoom.

Each line's great-circle plane (under a first calibration) contains the line's 3D direction. Vertical
lines all contain the up direction; lines along the road all contain the road direction. So a line
is "vertical" (group 1) when its plane holds the up direction and not the road direction, and
"along road" (group 2) the other way round. A line whose plane holds both (e.g. a lane line straight
below the camera, or a pole straight ahead) fits either and is left ungrouped, as is a line that
holds neither (across the road, or not straight). Image direction alone cannot tell these apart: a
lane line ahead also runs top to bottom in the image.

The up direction is shared by all frames (the camera is fixed to the vehicle); the road direction is
refitted per frame (the road turns), falling back to the shared one.

Usage
-----
    python auto_group_lines.py --marks "../../../lines_x.json" --calib ../../config/calib_street_m2.json \
        --video "../../../Street Video 1_rot20ccw_h264.mp4" --out "../../../lines_x_grouped.json"
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib_lines as C   # noqa: E402

GROUP_NAMES = {0: "none", 1: "vertical", 2: "along road"}
COLORS = {0: (150, 150, 150), 1: (224, 143, 74), 2: (46, 163, 224)}   # BGR: grey, blue, amber


def smallest_vec(n):
    return np.linalg.eigh(n.T @ n)[1][:, 0]


def dominant_dirs(normals, tol_deg):
    """The two directions shared by the most line planes (candidates: crossings of every pair of
    planes), the second roughly perpendicular to the first. The camera can be tilted far from level
    (this street camera looks well upward), so up and road are found from the lines, not assumed."""
    s = np.sin(np.radians(tol_deg))
    cand = [np.cross(a, b) for i, a in enumerate(normals) for b in normals[i + 1:]]
    cand = np.array([v / np.linalg.norm(v) for v in cand if np.linalg.norm(v) > 1e-6])
    hits = np.abs(cand @ normals.T) < s                                  # (candidates, lines)
    v1 = cand[hits.sum(1).argmax()]
    rest = ~hits[hits.sum(1).argmax()]
    perp = np.abs(cand @ v1) < np.sin(np.radians(25))
    score2 = np.where(perp, (hits & rest).sum(1), -1)
    v2 = cand[score2.argmax()]
    # up: the one pointing most towards the top of the image (image y points down)
    up, road = (v1, v2) if abs(v1[1]) > abs(v2[1]) else (v2, v1)
    return (up if up[1] < 0 else -up), (road if road[2] > 0 else -road)


def assign(normals, frames, tol_deg=4.0, sep_deg=8.0, iters=5):
    """normals (n, 3), frames (n,) -> groups (n,), up (3,), road per frame {frame: (3,)}."""
    up, road0 = dominant_dirs(normals, tol_deg)
    road = {f: road0 for f in np.unique(frames)}
    groups = np.zeros(len(normals), int)
    for _ in range(iters):
        a_up = np.degrees(np.arcsin(np.clip(np.abs(normals @ up), 0, 1)))
        a_rd = np.degrees(np.arcsin(np.clip(np.abs(np.einsum("ij,ij->i", normals, np.array([road[f] for f in frames]))), 0, 1)))
        groups = np.where((a_up < tol_deg) & (a_rd > sep_deg), 1, np.where((a_rd < tol_deg) & (a_up > sep_deg), 2, 0))
        if (groups == 1).sum() >= 2:
            u = smallest_vec(normals[groups == 1]); up = u if u @ up > 0 else -u
        g2 = groups == 2
        if g2.sum() >= 2:
            r = smallest_vec(normals[g2]); road0 = r if r[2] > 0 else -r
        for f in road:
            m = g2 & (frames == f)
            r = smallest_vec(normals[m]) if m.sum() >= 3 else road0   # 2 lines always fit exactly
            road[f] = r if r[2] > 0 else -r
    return groups, up, road, a_up, a_rd


def contact_sheet(video, lines, groups, path, size=460):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for fr in sorted({l["frame"] for l in lines}):
        cap.set(cv2.CAP_PROP_POS_MSEC, fr)
        ok, img = cap.read()
        if not ok:
            continue
        for l, g in zip(lines, groups):
            if l["frame"] == fr:
                pts = np.round(np.array(l["points"])).astype(np.int32)
                cv2.polylines(img, [pts], False, COLORS[g], 5, cv2.LINE_AA)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"{fr / 1000:.2f} s", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    cols = 5
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.putText(sheet, "blue = vertical, amber = along road, grey = no group", (10, sheet.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True, help="first calibration (zoom not fixed is fine)")
    ap.add_argument("--video", type=Path, help="draws a contact sheet of the groups next to --out")
    ap.add_argument("--tol", type=float, default=4.0, help="deg: plane must hold the direction within this")
    ap.add_argument("--sep", type=float, default=8.0, help="deg: and miss the other direction by at least this")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    m = json.loads(a.marks.read_text(encoding="utf-8"))
    cal = json.loads(a.calib.read_text(encoding="utf-8"))["calibration"]
    c = {"k": np.array([cal["k1"], cal["k2"], cal["k3"], cal["k4"]]), "fx": cal["fx"], "fy": cal["fy"], "cx": cal["cx"], "cy": cal["cy"]}
    lines = m["lines"]
    normals = C.line_normals(C.to_batch([l["points"] for l in lines]), c)
    frames = np.array([l["frame"] for l in lines])
    groups, up, road, a_up, a_rd = assign(normals, frames, a.tol, a.sep)

    r0 = np.mean([road[f] for f in road], 0); r0 /= np.linalg.norm(r0)
    print(f"up {np.round(up, 3)}, road (mean) {np.round(r0, 3)}, angle between {np.degrees(np.arccos(abs(up @ r0))):.1f} deg (90 if right); "
          f"camera looks {np.degrees(np.arcsin(-up[2])):+.1f} deg above level, roll {np.degrees(np.arctan2(up[0], -up[1])):+.1f} deg")
    for i, (l, g) in enumerate(zip(lines, groups)):
        print(f"  line {i + 1:2d}  {l['frame'] / 1000:7.2f} s  off up {a_up[i]:5.1f} deg  off road {a_rd[i]:5.1f} deg  -> {GROUP_NAMES[g]}")
    print("per frame (vertical / along road):", {f"{f / 1000:.0f}s": (int(((groups == 1) & (frames == f)).sum()), int(((groups == 2) & (frames == f)).sum())) for f in np.unique(frames)})

    for l, g in zip(lines, groups):
        l["group"] = int(g)
    m["calibration"] = None
    m["note"] = f"groups assigned by auto_group_lines.py from {a.calib.name}"
    a.out.write_text(json.dumps(m, indent=1), encoding="utf-8")
    if a.video:
        sheet = a.out.with_suffix(".groups.jpg")
        contact_sheet(a.video, lines, groups, sheet)
        print("contact sheet:", sheet)


if __name__ == "__main__":
    main()
