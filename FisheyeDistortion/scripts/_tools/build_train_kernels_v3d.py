"""
Training kernels on dataset D (user, 2026-11-01: Polar, TinyViT and DINOv2 on D; the C runs dropped for
overfitting). Each is the latest kernel of its family with only the data and the schedule changed:

  kernel_polar_v3D            Polar width 1, main account       fp32 least squares (ls_fp32), 150 epochs
  kernel_tinyvit21m_v3D_acc2  TinyViT-21M, elegantcatfish        50 epochs
  kernel_dinov2s14_v3D_acc2   DINOv2-S/14, elegantcatfish        50 epochs

Schedule: the cosine runs over all epochs and early stopping is off (patience = epochs; the best val epoch
is still the checkpoint). TinyViT run_2 stopped at epoch 24 of a 100-epoch cosine, its learning rate still
at 87% of the peak, so it never got the low-rate phase. Polar run_2 peaked at its last epoch (120).
Epoch counts fit Kaggle's 12 h: ~7 min / epoch for TinyViT and DINOv2 and ~3 min for Polar on D's ~61k.

Nothing is pushed here.

Usage
-----
    python build_train_kernels_v3d.py
"""

import json

from build_gen_kernels import UPLOAD

D_DATA = "dangnguyenminhduy/fisheye-v3-dataset-d"
AB_DATA = "dangnguyenminhduy/fisheye-v3-dataset"      # A / B test sets, scored by the Polar kernel too


def edit(text, pairs):
    for a, b in pairs:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    return text


def write_meta(folder, meta):
    (UPLOAD / folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def polar():
    src = (UPLOAD / "kernel_polar_v3C_ls32" / "kernel_polar.py").read_text(encoding="utf-8")
    src = edit(src, [
        ("# PolarCurveNet on fisheye v3 C, least-squares layer in fp32 (Polar run_4; otherwise as run_2):",
         "# PolarCurveNet on fisheye v3 D (612 panorama scenes), least-squares layer in fp32:"),
        ('variant="polar_w1_v3C_ls32", width=1.0, ls_fp32=True, data_subdir="C",',
         'variant="polar_w1_v3D", width=1.0, ls_fp32=True, data_subdir="D",'),
        ("epochs=120, batch=128, lr=2e-3, wd=0.02, warmup_epochs=2, patience=20,",
         "epochs=150, batch=128, lr=2e-3, wd=0.02, warmup_epochs=2, patience=150,"),
    ])
    d = UPLOAD / "kernel_polar_v3D"
    d.mkdir(exist_ok=True)
    (d / "kernel_polar.py").write_text(src, encoding="utf-8", newline="\n")
    write_meta("kernel_polar_v3D", {
        "id": "dangnguyenminhduy/fisheye-polar-w1-v3d", "title": "Fisheye Polar W1 v3D", "code_file": "kernel_polar.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "keywords": [], "dataset_sources": [], "kernel_sources": [D_DATA, AB_DATA],
        "competition_sources": [], "model_sources": []})


def notebook(src_folder, src_nb, folder, nb_name, slug, title, pairs):
    nb = json.loads((UPLOAD / src_folder / src_nb).read_text(encoding="utf-8"))
    hits = 0
    for c in nb["cells"]:
        if c["cell_type"] == "code" and "CONFIG = dict(" in "".join(c["source"]):
            c["source"] = edit("".join(c["source"]), pairs).splitlines(keepends=True)
            hits += 1
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    assert hits == 1
    d = UPLOAD / folder
    d.mkdir(exist_ok=True)
    (d / nb_name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    write_meta(folder, {
        "id": f"elegantcatfish/{slug}", "title": title, "code_file": nb_name, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": [], "dataset_sources": [], "kernel_sources": [D_DATA],
        "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"})


def main():
    polar()
    notebook("kernel_tinyvit21m_curv_v3C_acc2", "phase2_tinyvit_21m_curv_v3C_train.ipynb",
             "kernel_tinyvit21m_v3D_acc2", "phase2_tinyvit_21m_curv_v3D_train.ipynb",
             "fisheye-tinyvit-21m-v3-d", "Fisheye TinyViT-21M v3 D",
             [('variant    = "21m_curv_v3C"', 'variant    = "21m_curv_v3D"'),
              ("epochs     = 100", "epochs     = 50"), ("patience   = 12", "patience   = 50"),
              ('data_subdir= "C"', 'data_subdir= "D"')])
    notebook("kernel_dinov2s14_v3A", "phase2_dinov2_s14_v3A_train.ipynb",
             "kernel_dinov2s14_v3D_acc2", "phase2_dinov2_s14_v3D_train.ipynb",
             "fisheye-dinov2-s14-v3-d", "Fisheye DINOv2 S14 v3 D",
             [('variant    = "dino_s14_v3A"', 'variant    = "dino_s14_v3D"'),
              ("epochs     = 100", "epochs     = 50"), ("patience   = 12", "patience   = 50"),
              ('data_subdir= "A"', 'data_subdir= "D"')])
    print("wrote kernel_polar_v3D, kernel_tinyvit21m_v3D_acc2, kernel_dinov2s14_v3D_acc2")


if __name__ == "__main__":
    main()
