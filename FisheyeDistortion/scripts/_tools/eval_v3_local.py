"""
Every v3 model on one common benchmark, run locally (CPU is fine, ~10 min per DINOv2 model).

Test sets
- v3 C test (6,017 squares) = B test (all 2,520 flat) + every panorama test square (3,497). A test = those
  3,497 panoramas + 756 of the flat. Scored once, reported as A test, B test, flat and pano.
- v3 D test (4,480) = the same 2,520 flat + 1,960 squares from 76 panoramas of set v2. Its 21 v3 test
  panoramas are re-rendered here; a few others share a place with A / C train or val panoramas. "D test,
  unseen places" drops those: no model trained or early-stopped on any of its scenes, so it is the one
  benchmark every v3 model can be compared on.
- WoodScape (500 real fisheye frames, v1 test). v1 stored them squashed 1280 x 966 -> 640 x 640. Here they
  are un-squashed to 640 x 483 and padded black to 640 x 640 (aspect kept, labels moved with them):
    "WoodScape (image centre)": symmetric padding; the true principal point is a few px off centre, as on
        any real camera, and every v3 model assumes (320, 320).
    "WoodScape (true centre)":  padding shifted so the true principal point lands on (320, 320).
  The gap between the two is the cost of the fixed-centre assumption.
  No v1-trained model is scored here: v1 train holds WoodScape frames from the same cameras and videos.

Per (model, set): grid px (scripts/curv_loss.py), PSNR / SSIM of the undistorted image against the
ground-truth undistortion (scripts/_tools/image_metrics.py protocol: 640 px, 90 deg pinhole).
Predictions and image scores are cached per model, so a new checkpoint only costs its own run.

Usage
-----
    python scripts/_tools/eval_v3_local.py --data D:/kltn_tmp/eval_data
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
ROOT = SCRIPTS.parent
for _p in (SCRIPTS, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from image_metrics import content_mask, output_K, score, undistort_maps, warp, MIN_VALID  # noqa: E402

# torch and the models load only in the main process: on Windows every scoring worker re-imports this
# module, and 20 workers each holding torch ran the machine out of RAM.
torch = timm = model_polar = grid_px = DinoRegressor = TinyCNN = TF = None


def import_heavy():
    global torch, timm, model_polar, grid_px, DinoRegressor, TinyCNN, TF
    import timm as _timm
    import torch as _torch
    from torchvision import transforms
    import model_polar as _mp
    from curv_loss import grid_px as _gp
    from model_dino import DinoRegressor as _dr
    from model_tiny import TinyCNN as _tc
    torch, timm, model_polar, grid_px, DinoRegressor, TinyCNN = _torch, _timm, _mp, _gp, _dr, _tc
    TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

C = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
KOUT = ROOT / "models" / "kout"
OUT = KOUT / "fisheye-v3-eval2"
SIZE, FOV = 640, 90.0
WS_SRC = (1280, 966)                       # WoodScape native size
WS_H = round(SIZE * WS_SRC[1] / WS_SRC[0])  # 483: un-squashed height at 640 wide

# name -> (kind, kernel dir, norm stats tag)
MODELS = {
    "DINOv2 run_2 (v3 A dataset)": ("dino", "fisheye-dinov2-s14-v3-a", "A"),
    "DINOv2 run_3 (v3 B dataset)": ("dino", "fisheye-dinov2-s14-v3-b", "B"),
    "TinyViT-21M run_2 (v3 C dataset)": ("tinyvit", "fisheye-tinyvit-21m-v3-c", "C"),
    "Polar run_1 (v3 A dataset)": ("polar", "fisheye-polar-w1-v3a", None),
    "Polar run_2 (v3 C dataset)": ("polar", "fisheye-polar-w1-v3c", None),
    "Polar run_3 (v3 C dataset, width 2)": ("polar", "fisheye-polar-w2-v3c", None),
    "DINOv2 run_4 (v3 D dataset)": ("dino", "fisheye-dinov2-s14-v3-d", "D"),
    "TinyViT-21M run_3 (v3 D dataset)": ("tinyvit", "fisheye-tinyvit-21m-v3-d", "D"),
    "Polar run_5 (v3 D dataset)": ("polar", "fisheye-polar-w1-v3d", None),
    "Polar run_6 (v3 D dataset, seed 1)": ("polar", "fisheye-polar-w1-v3d-seed1", None),
    "Polar run_7 (v3 D dataset, seed 2)": ("polar", "fisheye-polar-w1-v3d-seed2", None),
    # baselines: original recipe (Huber on z-scored params), only the data changed
    "TinyViT-5M run_2 (v3 D dataset)": ("tinyvit", "fisheye-tinyvit-5m-v3-d", "D"),
    "TinyViT-5M run_3 (v3 D dataset, seed 1)": ("tinyvit", "fisheye-tinyvit-5m-v3-d-seed1", "D"),
    "TinyViT-5M run_4 (v3 D dataset, seed 2)": ("tinyvit", "fisheye-tinyvit-5m-v3-d-seed2", "D"),
    "TinyCNN-224 run_4 (v3 D dataset)": ("tinycnn", "fisheye-tinycnn-224-v3-d", "D"),
    "TinyCNN-224 run_5 (v3 D dataset, seed 1)": ("tinycnn", "fisheye-tinycnn-224-v3-d-seed1", "D"),
    "TinyCNN-224 run_6 (v3 D dataset, seed 2)": ("tinycnn", "fisheye-tinycnn-224-v3-d-seed2", "D"),
}
V1_ONLY = {"DINOv2 run_1 (v1 dataset)"}    # scored on WoodScape only (it fails on v3: 51 px)
NULL = "Null (C train mean lens)"
NULL_D = "Null (D train mean lens)"   # average lens of the official training set (report baseline)
NULLS = {NULL: "C", NULL_D: "D"}


def norm_stats(path):
    s = json.loads(Path(path).read_text())
    m = np.array([s[c]["mean"] for c in C], np.float64)
    sd = np.array([s[c]["std"] for c in C], np.float64)
    return m, np.where(sd < 1e-8, 1.0, sd)


TIME_WORDS = {"sunrise", "sunset", "morning", "afternoon", "evening", "night", "dusk", "dawn", "cloudy",
              "overcast", "clear", "sunny", "puresky", "noon", "midday"}


def place(source):
    """Panorama source -> location key: Poly Haven series (zwartkops_start_morning / _afternoon,
    docklands_01 / _02) share one; OpenPano op_NNN_* files are separate scenes and keep their name."""
    n = str(source).rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    if n.startswith("op_"):
        return n
    return "_".join([p for p in n.split("_") if not p.isdigit() and p not in TIME_WORDS][:2])


def load_model(kind, kdir):
    ck = KOUT / kdir / "best.pt"
    if not ck.exists():
        return None
    if kind == "polar":
        return model_polar.load(ck)
    c = torch.load(ck, map_location="cpu", weights_only=False)
    if kind == "dino":
        m = DinoRegressor(pretrained=False)
    elif kind == "tinycnn":
        m = TinyCNN(width=c["config"]["width"], img_size=c["config"]["img_size"])
    else:
        m = timm.create_model(c.get("model_name", "tiny_vit_21m_224.dist_in22k_ft_in1k"), pretrained=False,
                              num_classes=8)
    m.load_state_dict(c["model"])
    return m.eval()


# ---------- WoodScape: squashed v1 frame -> aspect-kept, padded 640 x 640 ----------
def ws_shift(lab_sq, true_centre):
    """Per frame (dx, dy) of the padded frame; y' = y * s + dy, x' = x + dx."""
    s = WS_H / SIZE
    if true_centre:
        return SIZE / 2 - lab_sq["cx"].to_numpy(), SIZE / 2 - lab_sq["cy"].to_numpy() * s
    n = len(lab_sq)
    return np.zeros(n), np.full(n, (SIZE - WS_H) // 2, np.float64)


def ws_params(p_sq, dx, dy):
    """KB params in the squashed frame -> the padded frame."""
    s = WS_H / SIZE
    p = p_sq.copy()
    p[:, 5] *= s
    p[:, 6] += dx
    p[:, 7] = p[:, 7] * s + dy
    return p


def ws_image(img_sq, dx, dy):
    small = cv2.resize(img_sq, (SIZE, WS_H), interpolation=cv2.INTER_LINEAR)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(small, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=0)


# ---------- sets ----------
def build_sets(data):
    lab_c = pd.read_csv(data / "C" / "test" / "labels.csv")
    sets = {"v3 C test": {"lab": lab_c, "img": [str(data / "C" / "test" / "images" / f) for f in lab_c["filename"]]}}
    if (data / "D" / "test" / "labels.csv").exists():
        lab_d = pd.read_csv(data / "D" / "test" / "labels.csv")
        sets["v3 D test"] = {"lab": lab_d, "img": [str(data / "D" / "test" / "images" / f) for f in lab_d["filename"]]}
    lab_sq = pd.read_csv(data / "woodscape" / "labels_v1_squashed.csv")
    have = [(data / "woodscape" / "images" / f).exists() for f in lab_sq["filename"]]
    lab_sq = lab_sq[have].reset_index(drop=True)
    for name, tc in (("WoodScape (image centre)", False), ("WoodScape (true centre)", True)):
        dx, dy = ws_shift(lab_sq, tc)
        lab = lab_sq.copy()
        lab[C] = ws_params(lab_sq[C].to_numpy(np.float64), dx, dy)
        sets[name] = {"lab": lab, "lab_sq": lab_sq, "dx": dx, "dy": dy,
                      "img": [str(data / "woodscape" / "images" / f) for f in lab_sq["filename"]]}
    return sets


def read_frame(S, i):
    img = cv2.imread(S["img"][i], cv2.IMREAD_COLOR)
    if "dx" in S:
        return img, ws_image(img, S["dx"][i], S["dy"][i])
    return img, img


# ---------- predictions ----------
def predict_set(S, todo, data, chunk=64):
    """todo: {name: (kind, model, stats)} -> {name: (N, 8) params in the set's frame}."""
    n = len(S["lab"]); out = {k: [] for k in todo}
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for a in range(0, n, chunk):
            frames = list(ex.map(lambda i: read_frame(S, i), range(a, min(a + chunk, n))))
            rgb = lambda im: Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            x_pad = torch.stack([TF(rgb(f[1])) for f in frames])
            x_sq = torch.stack([TF(rgb(f[0])) for f in frames]) if "dx" in S else x_pad
            x_pol = None
            for name, (kind, m, st) in todo.items():
                if kind == "polar":
                    if x_pol is None:
                        x_pol = model_polar.normalise(np.stack([model_polar.to_polar(f[1]) for f in frames]))
                    p = model_polar.coef_to_params(model_polar.predict_coef(m, x_pol).double()).numpy()
                else:
                    x = x_sq if name in V1_ONLY else x_pad
                    p = m(x).double().numpy() * st[1] + st[0]
                out[name].append(p)
            print(f"  {min(a + chunk, n)}/{n}", end="\r", flush=True)
    print()
    res = {k: np.concatenate(v) for k, v in out.items()}
    for k in V1_ONLY & set(res):
        if "dx" in S:
            res[k] = ws_params(res[k], S["dx"], S["dy"])
    return res


def psnr_job(task):
    path, dxy, true_p, arms = task
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if dxy is not None:
        img = ws_image(img, *dxy)
    Knew = output_K(SIZE, FOV)
    cm = content_mask(img)
    rm = undistort_maps(true_p, Knew, SIZE)
    ref, ref_valid = warp(img, rm), warp(cm, rm, nearest=True)
    out = {}
    for a, p in arms.items():
        try:
            m = undistort_maps(p, Knew, SIZE)
            valid = ref_valid & warp(cm, m, nearest=True)
            out[a] = score(warp(img, m), ref, valid) if valid.mean() >= MIN_VALID else (np.nan, np.nan)
        except cv2.error:
            out[a] = (np.nan, np.nan)
    return out


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/kltn_tmp/eval_data")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count()))
    ap.add_argument("--sets", default="", help="only score sets whose name contains this (report uses all caches)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N frames per set, nothing cached")
    args = ap.parse_args()
    data = Path(args.data)
    import_heavy()
    torch.set_num_threads(os.cpu_count())
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {t: norm_stats(data / t / "norm_stats.json") for t in ("A", "B", "C", "D")}
    stats["v1"] = norm_stats(data / "v1_norm_stats.json")
    sets = build_sets(data)
    cache_of = lambda sname: OUT / f"cache_{sname.split(' (')[0].replace(' ', '_')}_{'tc' if 'true' in sname else 'ic'}.pkl"

    for sname, S in sets.items():
        if args.sets not in sname:
            continue
        if args.limit:
            S["lab"] = S["lab"].iloc[:args.limit].reset_index(drop=True)
            S["img"] = S["img"][:args.limit]
            for k in ("dx", "dy"):
                if k in S: S[k] = S[k][:args.limit]
        lab = S["lab"]; T = lab[C].to_numpy(np.float64)
        cache = cache_of(sname)
        done = pd.read_pickle(cache) if cache.exists() and not args.limit else {}
        todo = {}
        for name, (kind, kdir, tag) in MODELS.items():
            if name in done or (name in V1_ONLY and "dx" not in S):
                continue
            m = load_model(kind, kdir)
            if m is not None:
                todo[name] = (kind, m, stats.get(tag))
        for nl in NULLS:
            if nl not in done:
                todo[nl] = None
        if not todo:
            print(sname, "cached"); continue
        print(f"{sname}: {len(lab)} frames, new arms: {list(todo)}")
        nets = {k: v for k, v in todo.items() if v is not None}
        pcache = cache.with_suffix(".preds.pkl")
        preds = pd.read_pickle(pcache) if pcache.exists() and not args.limit else {}
        preds = {k: v for k, v in preds.items() if k in nets}
        missing = {k: v for k, v in nets.items() if k not in preds}
        if missing:
            preds.update(predict_set(S, missing, data))
            if not args.limit:
                pd.to_pickle(preds, pcache)     # kept apart so a crash in scoring never costs the inference
        for nl, tag in NULLS.items():
            if nl in todo:
                preds[nl] = np.tile(stats[tag][0], (len(T), 1))
        tasks = [(S["img"][i], (S["dx"][i], S["dy"][i]) if "dx" in S else None, T[i],
                  {a: p[i] for a, p in preds.items()}) for i in range(len(T))]
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(psnr_job, tasks, chunksize=16))
        for a, P in preds.items():
            done[a] = {"pred": P, "grid_px": grid_px(torch.tensor(P), torch.tensor(T)).numpy(),
                       "psnr": np.array([r[a][0] for r in res]), "ssim": np.array([r[a][1] for r in res])}
        if not args.limit:
            pd.to_pickle(done, cache)
        S["done"] = done
    if args.limit:
        for sname, S in sets.items():
            for a, r in S.get("done", {}).items():
                print(f"{sname:26s} {a:38s} grid px {r['grid_px'].mean():7.2f}  PSNR {np.nanmedian(r['psnr']):5.1f}")
        return
    for sname in list(sets):
        if "done" not in sets[sname]:
            if not cache_of(sname).exists():
                del sets[sname]; continue
            sets[sname]["done"] = pd.read_pickle(cache_of(sname))
    if "v3 C test" not in sets:
        return

    # ---------- report ----------
    lab_c = sets["v3 C test"]["lab"]
    a_names = set(pd.read_csv(data / "A" / "labels_test.csv")["filename"])
    subsets = {"A test": lab_c["filename"].isin(a_names).to_numpy(), "B test": (lab_c["kind"] == "flat").to_numpy(),
               "flat": (lab_c["kind"] == "flat").to_numpy(), "pano": (lab_c["kind"] == "pano_square").to_numpy()}
    # panoramas whose same-place twin was in v3 train (build_pano_set_v2.py): their squares flatter v3 models
    leaked_csv = ROOT / "kaggle_upload" / "dataset_v3_panoramas_v2" / "leaked.csv"
    if leaked_csv.exists():
        leaked = set(pd.read_csv(leaked_csv)["file"])
        clean = ~lab_c["source"].astype(str).map(lambda s: s.rsplit("/", 1)[-1] in leaked).to_numpy()
        subsets["pano, no leaked places"] = subsets["pano"] & clean
        subsets["C test, no leaked places"] = clean
    rows, per_img = [], []
    order = list(MODELS) + list(NULLS)

    def summarise(name, test, r, mask):
        px, ps, ss = r["grid_px"][mask], r["psnr"][mask], r["ssim"][mask]
        return {"model": name, "test": test, "n": int(mask.sum()),
                "grid_px_mean": float(px.mean()), "grid_px_median": float(np.median(px)),
                "grid_px_p90": float(np.percentile(px, 90)),
                "psnr_median": float(np.nanmedian(ps)), "ssim_median": float(np.nanmedian(ss)),
                "failed": int(np.isnan(ps).sum())}

    done = sets["v3 C test"]["done"]
    for name in [n for n in order if n in done]:
        for test, mask in subsets.items():
            rows.append(summarise(name, test, done[name], mask))
        per_img.append(pd.DataFrame({"model": name, "test": "v3 C test", "filename": lab_c["filename"],
                                     "kind": lab_c["kind"], "grid_px": done[name]["grid_px"],
                                     "psnr": done[name]["psnr"], "ssim": done[name]["ssim"]}))
    if "v3 D test" in sets:
        lab_d, done = sets["v3 D test"]["lab"], sets["v3 D test"]["done"]
        # A and B train on C's panoramas (B none), so C train + val covers every place a v3 model has seen
        seen = set()
        for s in ("train", "val"):
            lc = pd.read_csv(data / "C" / f"labels_{s}.csv")
            seen |= set(lc.loc[lc["kind"] == "pano_square", "source"].map(place))
        is_pano = (lab_d["kind"] == "pano_square").to_numpy()
        fresh = ~is_pano | ~lab_d["source"].map(place).isin(seen).to_numpy()
        d_subsets = {"D test": np.ones(len(lab_d), bool), "D test, unseen places": fresh,
                     "D pano": is_pano, "D pano, unseen places": is_pano & fresh}
        for name in [n for n in order if n in done]:
            for test, mask in d_subsets.items():
                rows.append(summarise(name, test, done[name], mask))
            per_img.append(pd.DataFrame({"model": name, "test": "v3 D test", "filename": lab_d["filename"],
                                         "kind": lab_d["kind"], "unseen_place": fresh,
                                         "grid_px": done[name]["grid_px"],
                                         "psnr": done[name]["psnr"], "ssim": done[name]["ssim"]}))
    for sname in [s for s in ("WoodScape (image centre)", "WoodScape (true centre)") if s in sets]:
        S = sets[sname]; done = S["done"]
        for name in [n for n in order if n in done]:
            rows.append(summarise(name, sname, done[name], np.ones(len(S["lab"]), bool)))
            P = done[name]["pred"]
            per_img.append(pd.DataFrame({"model": name, "test": sname, "filename": S["lab"]["filename"],
                                         "kind": "woodscape", "grid_px": done[name]["grid_px"],
                                         "psnr": done[name]["psnr"], "ssim": done[name]["ssim"],
                                         "pred_f": P[:, 4], "pred_cx": P[:, 6], "pred_cy": P[:, 7]}))
    pd.concat(per_img).to_csv(OUT / "per_image.csv", index=False)
    df = pd.DataFrame(rows)
    lab_ws = sets.get("WoodScape (image centre)", {"lab": pd.DataFrame({"cx": [np.nan], "cy": [np.nan], "fx": [np.nan]})})["lab"]
    info = {"woodscape_n": len(lab_ws),
            "woodscape_centre_offset_px": {"mean": float(np.hypot(lab_ws["cx"] - 320, lab_ws["cy"] - 320).mean()),
                                           "max": float(np.hypot(lab_ws["cx"] - 320, lab_ws["cy"] - 320).max())},
            "woodscape_f_px": {"min": float(lab_ws["fx"].min()), "max": float(lab_ws["fx"].max())}}
    json.dump({"results": rows, "info": info}, open(OUT / "eval.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    for test in df["test"].unique():
        print("\n==", test)
        print(df[df.test == test].drop(columns="test").round(3).to_string(index=False))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
