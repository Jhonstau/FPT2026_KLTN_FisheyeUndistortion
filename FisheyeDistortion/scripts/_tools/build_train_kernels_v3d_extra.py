"""
More training kernels on dataset D (user, 2026-11-02): the two undistortion baselines and two more seeds of
Polar run_5.

  kernel_tinycnn224_v3D_acc2    TinyCNN-224 run_4, elegantcatfish   baseline recipe, 60 epochs
  kernel_tinyvit5m_v3D_acc2     TinyViT-5M run_2, elegantcatfish    baseline recipe, 15 epochs
  kernel_polar_v3D_seed1_acc3   Polar run_6, stayley                Polar run_5 with seed 1
  kernel_polar_v3D_seed2_acc3   Polar run_7, stayley                Polar run_5 with seed 2

  kernel_tinyvit5m_v3D_seed{1,2}_acc2    TinyViT-5M run_3 / run_4, elegantcatfish    seeds 1 / 2
  kernel_tinycnn224_v3D_seed{1,2}_acc3   TinyCNN-224 run_5 / run_6, stayley           seeds 1 / 2

The main account had used its 30 h weekly GPU quota, so the seeds run on the third account (stayley). It
cannot read the private A / B set, so the seed kernels score only the D test; eval_v3_local.py does the rest.

The baselines keep their original recipe (Huber loss on z-scored parameters, checkpoint on val norm loss,
original epochs, learning rate and patience); only the data changes. They are built from the TinyViT-21M run_3
notebook so they read D the same way and also report grid pixel error on val and test. The TinyCNN model cell
is copied from notebooks/phase2_tinycnn_224_train.ipynb.

Nothing is pushed here.

Usage
-----
    python build_train_kernels_v3d_extra.py
"""

import json

from build_gen_kernels import UPLOAD
from build_train_kernels_v3d import D_DATA, edit, write_meta

NOTEBOOKS = UPLOAD.parent / "notebooks"
SRC_FOLDER, SRC_NB = "kernel_tinyvit21m_v3D_acc2", "phase2_tinyvit_21m_curv_v3D_train.ipynb"

CONFIG_21M = """    variant    = "21m_curv_v3D",
    model_name = "tiny_vit_21m_224.dist_in22k_ft_in1k",
    img_size   = 224,
    batch      = 64,
    epochs     = 50,
    lr         = 1e-4,
    wd         = 0.05,
    warmup_epochs = 2,
    patience   = 50,
    num_workers = 2,
    seed       = 42,
    loss       = "curv","""

INTRO_TAIL = """
**Dataset:** v3 D (`dangnguyenminhduy/fisheye-v3-dataset-d`, folder `D/`): 50k flat + 20k panorama squares
from 612 panoramas, 60,946 train / 4,574 val / 4,480 test.

**Recipe:** the baseline's original recipe, only the data changed: Huber loss on z-scored parameters,
checkpoint on validation norm loss. Grid pixel error is reported on val and test for comparison with the
D runs of TinyViT-21M, DINOv2 and Polar.

> **Augmentation note:** only *photometric* augmentation is used. Geometric ops
> (flip/crop/rotate) would change the true intrinsics/distortion and corrupt labels.
"""


def tinycnn_model_cell():
    nb = json.loads((NOTEBOOKS / "phase2_tinycnn_224_train.ipynb").read_text(encoding="utf-8"))
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and "class TinyCNN" in "".join(c["source"])]
    assert len(hits) == 1
    return "".join(hits[0]["source"])


def baseline(title, model_line, config):
    nb = json.loads((UPLOAD / SRC_FOLDER / SRC_NB).read_text(encoding="utf-8"))
    cells = nb["cells"]
    cells[0]["source"] = (f"# Phase 2 — Fisheye Parameter Regression with {title}, v3 D (baseline)\n\n"
                          "**Goal:** predict the 8 Kannala-Brandt (KB) parameters `[k1,k2,k3,k4,fx,fy,cx,cy]` "
                          "from a single\n640×640 fisheye frame, then **straighten** the frame with `cv2.fisheye`."
                          f"\n\n**Model:** {model_line}\n" + INTRO_TAIL).splitlines(keepends=True)
    hits = 0
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and src.startswith("## 3. Model"):
            c["source"] = [f"## 3. Model ({title} → 8 outputs)"]
        if c["cell_type"] == "code" and "CONFIG = dict(" in src:
            c["source"] = edit(src, [(CONFIG_21M, config)]).splitlines(keepends=True)
            hits += 1
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    assert hits == 1
    return nb


ACCOUNTS = {"acc2": "elegantcatfish", "acc3": "stayley"}


def seeded(seed, folder, variant, slug, title, acc):
    """Seed 42 keeps the first run's names; other seeds get a _seed<N> / -seed<N> suffix."""
    if seed == 42:
        return f"{folder}_{acc}", variant, slug, title
    return f"{folder}_seed{seed}_{acc}", f"{variant}_seed{seed}", f"{slug}-seed{seed}", f"{title} Seed{seed}"


def save_notebook(nb, folder, nb_name, slug, title, acc):
    d = UPLOAD / folder
    d.mkdir(exist_ok=True)
    (d / nb_name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    write_meta(folder, {
        "id": f"{ACCOUNTS[acc]}/{slug}", "title": title, "code_file": nb_name, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": [], "dataset_sources": [], "kernel_sources": [D_DATA],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"})


def tinyvit5m(seed=42, acc="acc2"):
    folder, variant, slug, title = seeded(seed, "kernel_tinyvit5m_v3D", "5m_v3D", "fisheye-tinyvit-5m-v3-d",
                                          "Fisheye TinyViT-5M v3 D", acc)
    nb = baseline("TinyViT-5M",
                  "`tiny_vit_5m_224.dist_in22k_ft_in1k` (timm), 5.1M params, 224×224 input, 8-dim regression head.",
                  f"""    variant    = "{variant}",
    model_name = "tiny_vit_5m_224.dist_in22k_ft_in1k",
    img_size   = 224,
    batch      = 64,
    epochs     = 15,
    lr         = 1e-4,
    wd         = 0.05,
    warmup_epochs = 2,
    patience   = 6,
    num_workers = 2,
    seed       = {seed},
    loss       = "huber",""")
    save_notebook(nb, folder, "phase2_tinyvit_5m_v3D_train.ipynb", slug, title, acc)


def tinycnn224(seed=42, acc="acc2"):
    folder, variant, slug, title = seeded(seed, "kernel_tinycnn224_v3D", "tinycnn224_v3D",
                                          "fisheye-tinycnn-224-v3-d", "Fisheye TinyCNN-224 v3 D", acc)
    nb = baseline("TinyCNN-224",
                  "TinyCNN — conv-only (depthwise-separable), width 1.5, 0.29M params, 224×224 input, "
                  "8-dim regression head, trained from scratch.",
                  f"""    variant    = "{variant}",
    model_name = "tinycnn",
    width      = 1.5,
    img_size   = 224,
    batch      = 64,
    epochs     = 60,
    lr         = 3e-4,
    wd         = 0.05,
    warmup_epochs = 2,
    patience   = 12,
    num_workers = 2,
    seed       = {seed},
    loss       = "huber",""")
    hits = 0
    for c in nb["cells"]:
        if c["cell_type"] == "code" and "timm.create_model(CONFIG[\"model_name\"]" in "".join(c["source"]):
            c["source"] = tinycnn_model_cell().splitlines(keepends=True)
            hits += 1
    assert hits == 1
    save_notebook(nb, folder, "phase2_tinycnn_224_v3D_train.ipynb", slug, title, acc)


def polar_seed(seed):
    folder = f"kernel_polar_v3D_seed{seed}_acc3"
    src = (UPLOAD / "kernel_polar_v3D" / "kernel_polar.py").read_text(encoding="utf-8")
    src = edit(src, [
        ("# PolarCurveNet on fisheye v3 D (612 panorama scenes), least-squares layer in fp32:",
         f"# PolarCurveNet on fisheye v3 D (612 panorama scenes), least-squares layer in fp32, seed {seed}"
         " (repeat of Polar run_5, seed 42):"),
        ('variant="polar_w1_v3D",', f'variant="polar_w1_v3D_seed{seed}",'),
        ("seed=42,", f"seed={seed},"),
        ('EXTRA_TESTS = [t for t in ("A", "B") if t != CONFIG["data_subdir"]]   # same test sets as the A / B runs',
         "EXTRA_TESTS = []   # the A / B set is private to the main account: scored locally by eval_v3_local.py"),
    ])
    d = UPLOAD / folder
    d.mkdir(exist_ok=True)
    (d / "kernel_polar.py").write_text(src, encoding="utf-8", newline="\n")
    meta = json.loads((UPLOAD / "kernel_polar_v3D" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(id=f"stayley/fisheye-polar-w1-v3d-seed{seed}", title=f"Fisheye Polar W1 v3D Seed{seed}",
                kernel_sources=[D_DATA], machine_shape="NvidiaTeslaT4")
    write_meta(folder, meta)


def main():
    tinycnn224()
    tinyvit5m()
    polar_seed(1)
    polar_seed(2)
    for seed in (1, 2):
        tinyvit5m(seed, "acc2")
        tinycnn224(seed, "acc3")
    print("wrote kernel_tinycnn224_v3D_acc2, kernel_tinyvit5m_v3D_acc2, kernel_polar_v3D_seed{1,2}_acc3, "
          "kernel_tinyvit5m_v3D_seed{1,2}_acc2, kernel_tinycnn224_v3D_seed{1,2}_acc3")


if __name__ == "__main__":
    main()
