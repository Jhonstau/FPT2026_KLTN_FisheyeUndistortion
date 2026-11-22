"""
Kernels for dataset D: C's 50k flat images (reused output of fisheye-v3-gen-flat) + 20k panorama squares
from panorama set v2 (612 panoramas in 536 location groups instead of 147; build_pano_set_v2.py).

C overfits: 35k squares from only 147 panoramas (~240 per scene). D: ~33 squares per scene. Panorama splits are pinned per
location group in panorama_sources.csv (gen_v3.pinned_splits); the C test panoramas stay in test.

  kernel_gen_v3_pano_v2   20k squares from dataset fisheye-v3-panoramas-v2 (CPU)
  kernel_v3d_assemble     gen-flat + gen-pano-v2 -> D/<split>.zip, labels_<split>.csv, norm_stats.json

Nothing is pushed here. To run (main account):
    kaggle kernels push -p kaggle_upload/kernel_gen_v3_pano_v2
    kaggle kernels push -p kaggle_upload/kernel_v3d_assemble          (after the generator finishes)

Usage
-----
    python build_gen_kernels_v3d.py
"""

import json

from build_gen_kernels import UPLOAD, write_kernel

OWNER = "dangnguyenminhduy"
N_PANO = 20000                       # user, 2026-11-01: 20k squares from 612 panoramas (~33 per scene)


def write_assemble_d():
    src = (UPLOAD / "kernel_v3c_assemble" / "kernel_v3c_assemble.py").read_text(encoding="utf-8")
    head = ("# Dataset D: every flat image of fisheye-v3-gen-flat (as in C) + every panorama square of\n"
            "# fisheye-v3-gen-pano-v2 (612 panoramas, splits pinned per location group). Written by\n"
            "# scripts/_tools/build_gen_kernels_v3d.py from kernel_v3c_assemble.py.\n")
    body = src.replace('Path("/kaggle/working/C")', 'Path("/kaggle/working/D")').replace('print("C", split', 'print("D", split')
    assert body != src
    d = UPLOAD / "kernel_v3d_assemble"
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernel_v3d_assemble.py").write_text(head + body, encoding="utf-8")
    meta = {"id": f"{OWNER}/fisheye-v3-dataset-d", "title": "Fisheye v3 Dataset D", "code_file": "kernel_v3d_assemble.py",
            "language": "python", "kernel_type": "script", "enable_gpu": False, "enable_tpu": False,
            "is_private": False,   # public like C: TinyViT / DINOv2 on D train on the second account
            "enable_internet": False, "keywords": [], "dataset_sources": [],
            "kernel_sources": [f"{OWNER}/fisheye-v3-gen-flat", f"{OWNER}/fisheye-v3-gen-pano-v2"],
            "competition_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {d}")


def main():
    write_kernel("kernel_gen_v3_pano_v2", OWNER, "fisheye-v3-gen-pano-v2", "Fisheye v3 Gen Pano v2",
                 "pano", "pb", 303, N_PANO, [f"{OWNER}/fisheye-v3-panoramas-v2"])
    write_assemble_d()


if __name__ == "__main__":
    main()
