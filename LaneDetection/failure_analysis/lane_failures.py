"""Failure-case breakdown for the lane models, from the test rows each run wrote to evals.csv.

A lane error is a missed lane (false negative, FN) or a predicted lane with no matching ground
truth (false positive, FP), counted by the run's own F1 evaluation at its chosen threshold.
For each group (curve class, source dataset) the report gives its share of all lane errors next
to its share of all ground-truth lanes (TP + FN): lift > 1 means the group causes more errors
than its size would suggest.

  python LaneDetection/failure_analysis/lane_failures.py     # writes LaneDetection/failure_analysis/out/
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
RUNS = {
    "BézierLaneNet-ResNet18 v2 (baseline)":
        REPO / "LaneDetection/LaneDetection_baseline/kaggle_upload/fetched/bezier-baseline-v2/runs/"
               "ResNet18_Bezier_baseline_v2/evals.csv",
    "YOLO26n-Bézier (Pipeline/models copy)": REPO / "Pipeline/models/YOLO26n_Bezier/evals.csv",
}
TOTAL = "TỔNG (micro)"


def breakdown(t: pd.DataFrame, key: str) -> pd.DataFrame:
    t = t.assign(errors=t["FP"] + t["FN"], gt_lanes=t["TP"] + t["FN"])
    out = t[[key, "TP", "FP", "FN", "errors", "gt_lanes", "F1"]].copy()
    out["share_of_errors"] = (100 * out["errors"] / out["errors"].sum()).round(1)
    out["share_of_gt_lanes"] = (100 * out["gt_lanes"] / out["gt_lanes"].sum()).round(1)
    out["lift"] = (out["share_of_errors"] / out["share_of_gt_lanes"]).round(2)
    out["missed_share_of_own_errors"] = (100 * out["FN"] / out["errors"]).round(1)
    out["F1"] = out["F1"].round(3)
    return out.sort_values("lift", ascending=False)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    report, lines = {}, []
    for name, csv in RUNS.items():
        d = pd.read_csv(csv)
        test = d[d["split"].str.startswith("test") & (d["epoch"] == d["epoch"].min())]
        overall = test[(test["split"] == "test") & (test["dataset"] == TOTAL) & test["category"].isna()].iloc[0]
        errs = overall["FP"] + overall["FN"]
        r = {"threshold": float(overall["thresh"]), "F1": round(overall["F1"], 3),
             "lane_errors": int(errs),
             "missed_lanes_pct_of_errors": round(100 * overall["FN"] / errs, 1),
             "false_lanes_pct_of_errors": round(100 * overall["FP"] / errs, 1)}
        lines += [f"== {name}  (threshold {r['threshold']}, F1 {r['F1']})",
                  f"lane errors {int(errs)}: missed {r['missed_lanes_pct_of_errors']}%, "
                  f"false {r['false_lanes_pct_of_errors']}%"]

        by_ds = breakdown(test[(test["split"] == "test") & (test["dataset"] != TOTAL)
                               & test["category"].isna()], "dataset")
        r["by_dataset"] = by_ds.to_dict(orient="records")
        lines += ["-- by source dataset", by_ds.to_string(index=False)]

        cls = test[test["split"].str.startswith("test/") & (test["dataset"] == TOTAL)]
        if len(cls):
            cls = cls.assign(curve_class=cls["split"].str.split("/").str[1])
            by_cls = breakdown(cls, "curve_class")
            r["by_curve_class"] = by_cls.to_dict(orient="records")
            lines += ["-- by curve class", by_cls.to_string(index=False)]

        cat = test[test["category"].notna()]
        if len(cat):
            r["culane_F1_by_condition"] = cat.set_index("category")["F1"].round(3).to_dict()
            lines += ["-- CULane F1 by condition (no counts logged, F1 only)",
                      ", ".join(f"{k} {v:.3f}" for k, v in r["culane_F1_by_condition"].items())]
        lines.append("")
        report[name] = r
    (OUT / "lane_failures.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "lane_failures.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
