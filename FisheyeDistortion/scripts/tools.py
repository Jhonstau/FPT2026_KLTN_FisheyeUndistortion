"""
Single entry point for every one-off utility in this project.

The twelve modules beside this file are the pipeline itself -- dataset/model definitions,
training, evaluation, inference, the classical baseline. Everything that is a *tool* (build the
dataset, regenerate a figure, rebuild the comparison table) lives in `_tools/` and is reached from here
(`sampler.py` and `distort.py` are libraries those tools import, not commands):

    python scripts/tools.py <command> [args...]
    python scripts/tools.py compare --plot
    python scripts/tools.py prep-flat --help

Each command forwards its remaining arguments straight to that tool's own argparse, so the
per-tool flags are unchanged -- see `<command> --help`.

Why a dispatcher and not one flat file: the tools collide on eight top-level names, and
OUT_SIZE / JPEG_QUALITY genuinely differ between process_flat and process_woodscape. Pasting
them into one namespace would silently change behaviour, which is exactly the bug class this
project already paid for once with norm_stats.json.
"""

import sys
from pathlib import Path

HERE = Path(__file__).parent
# Both dirs on the path: the tools import each other (distort -> sampler) *and* the core
# modules beside this file (figure_classical -> classical_calib, undistort).
for p in (HERE, HERE / "_tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# command -> (module in _tools, one-line help)
COMMANDS = {
    "compare":     ("compare_variants",   "rebuild models/comparison.json + the tradeoff figure"),
    "eda":         ("eda",                "dataset stats and config/norm_stats.json"),
    "organize":    ("organize",           "lay out the train/val/test split"),
    "prep-flat":   ("process_flat",       "build the BDD100K / KITTI half of the dataset"),
    "prep-wood":   ("process_woodscape",  "build the WoodScape (real fisheye) half"),
    "sweep":       ("sweep",              "visual parameter sweeps (1-D strip or 2-D grid)"),
    "sweep-legacy":("sweep_undistort",    "the original fx/k1 sweep"),
    "viz-params":  ("visualize_params",   "render what each KB parameter does"),
    "fig-classical": ("figure_classical", "the Canny+Hough baseline figures"),
    "outputs":     ("model_outputs",      "one uncropped full-field render per arm, each from "
                                          "its own prediction"),
    "image-metrics": ("image_metrics",    "PSNR / SSIM of each arm's undistorted test images "
                                          "against the ground-truth undistortion"),
}


def usage(code=0):
    print(__doc__.strip(), "\n\nCommands:")
    w = max(len(c) for c in COMMANDS)
    for c, (_, h) in COMMANDS.items():
        print(f"  {c:<{w}}  {h}")
    sys.exit(code)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        usage()
    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        print(f"unknown command: {cmd}\n", file=sys.stderr)
        usage(2)
    mod_name, _ = COMMANDS[cmd]
    mod = __import__(mod_name)
    # hand the tool a argv it recognises: its own name, then everything after the command
    sys.argv = [f"{Path(sys.argv[0]).name} {cmd}"] + sys.argv[2:]
    if not hasattr(mod, "main"):
        print(f"{mod_name} has no main(); run it directly from scripts/_tools/", file=sys.stderr)
        sys.exit(2)
    mod.main()


if __name__ == "__main__":
    main()
