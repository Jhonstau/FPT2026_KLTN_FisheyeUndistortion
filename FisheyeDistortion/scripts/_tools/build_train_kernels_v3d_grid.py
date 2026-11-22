"""
Undistortion baselines retrained on grid error (user, 2026-11-18).

The first baseline runs (build_train_kernels_v3d_extra.py) trained on a Huber loss over z-scored parameters and
picked their checkpoint on the validation Huber loss, while our model trains on, and is picked by, grid error.
These kernels remove that difference: same notebooks, data, epochs, learning rate, patience and seeds, but the
loss is the grid pixel error alone and the checkpoint is chosen on validation grid error.

  kernel_tinyvit5m_grid_v3D[_seed1|_seed2]_main   TinyViT-5M,  dangnguyenminhduy, 15 epochs, patience 6
  kernel_tinycnn224_grid_v3D[_seed1|_seed2]_acc2  TinyCNN-224, elegantcatfish,    60 epochs, patience 12

Nothing is pushed here.

Usage
-----
    python build_train_kernels_v3d_grid.py
"""

import build_train_kernels_v3d_extra as ex
from build_train_kernels_v3d import edit

ex.ACCOUNTS["main"] = "dangnguyenminhduy"

ex.INTRO_TAIL = """
**Dataset:** v3 D (`dangnguyenminhduy/fisheye-v3-dataset-d`, folder `D/`): 50k flat + 20k panorama squares
from 612 panoramas, 60,946 train / 4,574 val / 4,480 test.

**Recipe:** the baseline's epochs, learning rate, patience and seed, but trained on **grid pixel error alone**
(the loss of our model) and checkpointed on validation grid error, so the comparison differs only in the
network and its output, not in the loss.

> **Augmentation note:** only *photometric* augmentation is used. Geometric ops
> (flip/crop/rotate) would change the true intrinsics/distortion and corrupt labels.
"""

OLD_LOSS = '''def compute_loss(out, y):
    if CONFIG["loss"] == "curv":
        return curv_loss(out, y, _MEAN_T, _STD_T)[0]
    return F.smooth_l1_loss(out.float(), y.float())

# checkpoint selection follows the training objective
SELECT = "grid_px" if CONFIG["loss"] == "curv" else "norm_loss"'''

NEW_LOSS = '''def compute_loss(out, y):
    if CONFIG["loss"] == "grid":       # grid pixel error alone, as for our model
        return grid_px(out.float() * _STD_T + _MEAN_T, y.float() * _STD_T + _MEAN_T).mean() / PIX_SCALE
    if CONFIG["loss"] == "curv":
        return curv_loss(out, y, _MEAN_T, _STD_T)[0]
    return F.smooth_l1_loss(out.float(), y.float())

# checkpoint selection follows the training objective
SELECT = "grid_px" if CONFIG["loss"] in ("curv", "grid") else "norm_loss"'''


def patch(folder, nb_name):
    path = ex.UPLOAD / folder / nb_name
    nb = ex.json.loads(path.read_text(encoding="utf-8"))
    hits = 0
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code":
            continue
        if OLD_LOSS in src:
            src = edit(src, [(OLD_LOSS, NEW_LOSS)]); hits += 1
        if 'loss       = "huber",' in src:
            src = edit(src, [('loss       = "huber",', 'loss       = "grid",')]); hits += 1
        c["source"] = src.splitlines(keepends=True)
    assert hits == 2, (folder, hits)
    path.write_text(ex.json.dumps(nb, indent=1), encoding="utf-8")


def build(kind, seed, acc):
    if kind == "tinyvit5m":
        folder, variant, slug, title = ex.seeded(seed, "kernel_tinyvit5m_grid_v3D", "5m_grid_v3D",
                                                 "fisheye-tinyvit-5m-grid-v3-d", "Fisheye TinyViT-5M Grid v3 D", acc)
        nb_name = "phase2_tinyvit_5m_grid_v3D_train.ipynb"
    else:
        folder, variant, slug, title = ex.seeded(seed, "kernel_tinycnn224_grid_v3D", "tinycnn224_grid_v3D",
                                                 "fisheye-tinycnn-224-grid-v3-d", "Fisheye TinyCNN-224 Grid v3 D", acc)
        nb_name = "phase2_tinycnn_224_grid_v3D_train.ipynb"
    # reuse the original builders, then rename and switch the loss
    orig_save = ex.save_notebook
    ex.save_notebook = lambda nb, _f, _n, _s, _t, _a: orig_save(nb, folder, nb_name, slug, title, acc)
    try:
        (ex.tinyvit5m if kind == "tinyvit5m" else ex.tinycnn224)(seed, acc)
    finally:
        ex.save_notebook = orig_save
    nb_path = ex.UPLOAD / folder / nb_name
    nb = ex.json.loads(nb_path.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            s = "".join(c["source"])
            if "CONFIG = dict(" in s:
                old_variant = [ln for ln in s.splitlines() if ln.strip().startswith("variant")][0]
                s = s.replace(old_variant, f'    variant    = "{variant}",')
                c["source"] = s.splitlines(keepends=True)
    nb_path.write_text(ex.json.dumps(nb, indent=1), encoding="utf-8")
    patch(folder, nb_name)
    return folder, slug


def main():
    out = []
    for seed in (42, 1, 2):
        out.append(build("tinyvit5m", seed, "main"))
        out.append(build("tinycnn224", seed, "acc2"))
    for f, s in out:
        print(f"{f:45s} {s}")


if __name__ == "__main__":
    main()
