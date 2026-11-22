"""Failure-case breakdown for the undistortion models, on the 2,500-frame test split.

A frame is a failure when the image undistorted with the predicted parameters has SSIM < FAIL_SSIM
against the same frame undistorted with the true parameters (out/image_metrics/per_image.csv).
Two tables per model:
  1. cause of each failure, one label per frame, checked in this order (errors in units of each
     parameter's training std, config/norm_stats.json; "large" = above the 90th percentile of the
     same error over the frames that did NOT fail):
       focal length wrong      mean fx/fy error large
       distortion wrong        else mean k1-k4 error large
       centre wrong            else mean cx/cy error large
       image-dependent         else: parameters about as good as in successful frames, yet the
                               image still scores low (content the metric is sensitive to)
     ("which group has the largest error" was tried first and rejected: k1-k4 is the largest
     group in 79 % of the successful frames too, so it separates nothing)
  2. what the failed frames have in common: share of failures with an attribute vs share of all
     test frames with it (lift > 1 = the attribute is over-represented among failures)

  python scripts/_tools/failure_breakdown.py          # writes out/failure_analysis/
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "failure_analysis"
FAIL_SSIM = 0.5
ARMS = {"TinyViT-21M": "tinyvit_21m", "TinyViT-11M": "tinyvit_11m", "TinyViT-5M": "tinyvit_5m",
        "TinyCNN-224": "tinycnn_224"}
GROUPS = {"radial distortion k1-k4": ["k1", "k2", "k3", "k4"],
          "focal length fx, fy": ["fx", "fy"],
          "image centre cx, cy": ["cx", "cy"]}


def attributes(t: pd.DataFrame, source: pd.Series) -> dict[str, pd.Series]:
    """Frame properties a reviewer can check, all from the true labels."""
    return {
        "source = WoodScape (real fisheye)": source == "woodscape",
        "source = BDD100K": source == "bdd100k",
        "source = KITTI": source == "kitti",
        "strong distortion |k1| > 0.25": t["k1"].abs() > 0.25,
        "short focal fx < 160 px (widest view)": t["fx"] < 160,
        "long focal fx > 300 px (narrowest view)": t["fx"] > 300,
        "stretched pixels |fx/fy - 1| > 0.3": (t["fx"] / t["fy"] - 1).abs() > 0.3,
        "centre off by > 25 px": np.hypot(t["cx"] - 320, t["cy"] - 320) > 25,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    std = json.load(open(ROOT / "config" / "norm_stats.json"))
    per_img = pd.read_csv(ROOT / "out" / "image_metrics" / "per_image.csv")
    report = {"failure_rule": f"SSIM < {FAIL_SSIM} vs ground-truth undistortion", "models": {}}
    lines = []
    for arm, folder in ARMS.items():
        p = pd.read_csv(ROOT / "models" / folder / "predictions.csv")
        cols = list(std)
        t = p[[f"true_{c}" for c in cols]].set_axis(cols, axis=1)
        e = pd.DataFrame({c: (p[f"pred_{c}"] - p[f"true_{c}"]).abs() / std[c]["std"] for c in cols})
        m = per_img[per_img["arm"] == arm].set_index("row").sort_index()
        assert len(m) == len(p), f"{arm}: per_image rows do not match predictions"
        fail = (m["ssim"] < FAIL_SSIM) | m["ssim"].isna()        # no overlap at all counts as failed
        n_fail = int(fail.sum())

        group_err = pd.DataFrame({g: e[c].mean(axis=1) for g, c in GROUPS.items()})
        cut = group_err[~fail.values].quantile(0.9)
        large = group_err[fail.values] > cut
        cause_of = np.select([large["focal length fx, fy"], large["radial distortion k1-k4"],
                              large["image centre cx, cy"]],
                             ["focal length wrong", "distortion wrong", "centre wrong"],
                             "image-dependent (parameters fine)")
        cause = pd.Series(cause_of).value_counts()
        err_fail, err_ok = group_err[fail.values].mean(), group_err[~fail.values].mean()
        attrs = attributes(t, m["source"].reset_index(drop=True))
        rows = []
        for name, mask in attrs.items():
            mask = mask.values
            in_fail = mask[fail.values].mean()
            in_all = mask.mean()
            rows.append({"attribute": name, "share_of_failures": round(100 * in_fail, 1),
                         "share_of_test": round(100 * in_all, 1),
                         "lift": round(in_fail / in_all, 2) if in_all else None,
                         "failure_rate_with": round(100 * fail.values[mask].mean(), 1) if mask.any() else None})
        attr_df = pd.DataFrame(rows).sort_values("lift", ascending=False)
        src_rate = (fail.groupby(m["source"]).mean() * 100).round(1).to_dict()

        report["models"][arm] = {
            "test_frames": len(p), "failures": n_fail,
            "failure_rate_pct": round(100 * n_fail / len(p), 1),
            "cause_pct": {k: round(100 * v / n_fail, 1) for k, v in cause.items()},
            "mean_error_std_units": {g: {"failed": round(err_fail[g], 3), "ok": round(err_ok[g], 3)}
                                     for g in GROUPS},
            "mean_error_by_source_std_units": {
                src: group_err[(m["source"] == src).values].mean().round(3).to_dict()
                for src in sorted(m["source"].unique())},
            "failure_rate_by_source_pct": src_rate,
            "attributes": attr_df.to_dict(orient="records"),
        }
        attr_df.to_csv(OUT / f"undistortion_{folder}_attributes.csv", index=False)
        lines += [f"== {arm}: {n_fail}/{len(p)} frames failed ({100 * n_fail / len(p):.1f}%)",
                  "mean error, failed vs ok frames (training-std units): " + ", ".join(
                      f"{g} {err_fail[g]:.2f} vs {err_ok[g]:.2f}" for g in GROUPS),
                  "cause:"]
        lines += [f"   {k:28s} {v:4d}  {100 * v / n_fail:5.1f}%" for k, v in cause.items()]
        lines += ["failure rate by source: " + ", ".join(f"{k} {v}%" for k, v in src_rate.items()),
                  attr_df.to_string(index=False), ""]
    (OUT / "undistortion_failures.json").write_text(json.dumps(report, indent=2))
    (OUT / "undistortion_failures.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
