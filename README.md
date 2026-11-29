# Learning Fisheye Lens Parameters for Image Undistortion in a Driver Warning Pipeline

FPT University capstone project, group GFA26AI05. A fisheye dashcam frame is undistorted with lens parameters that a
small network predicts from the image itself. Two detectors trained only on flat images then run on
the undistorted frame, one for lanes and one for road users, and a rule-based module raises forward-collision and
lane-departure warnings.

## Models

| Part | Model | Role | Parameters | Test result |
|---|---|---|---|---|
| Lens estimation | MobileViTv2 | proposed | 2.48 M | grid error 5.13 pixels, PSNR 22.44 dB, SSIM 0.746 |
| Lens estimation | Inception-V3 | baseline | 21.80 M | grid error 6.14 pixels, PSNR 21.94 dB, SSIM 0.736 |
| Lens estimation | TinyCNN | baseline | 0.29 M | grid error 9.05 pixels, PSNR 20.71 dB, SSIM 0.717 |
| Lens estimation | MobileViTv2 without attention | ablation | 1.84 M | grid error 5.40 pixels, PSNR 22.22 dB, SSIM 0.741 |
| Lane detection | BezierLaneNet, ResNet-18 | pipeline | 4.25 M | F1 0.845 (TuSimple, CULane, CurveLanes) |
| Road users | YOLO26n | pipeline | 2.38 M | mAP50 0.630, mAP50-95 0.391 |

Lens results are on the test split of the synthetic fisheye dataset (4,480 images). The ablation model is MobileViTv2
with the self-attention of its 9 transformer blocks removed and every other setting unchanged; it is not offered in
the dashboard.

## Repository layout

| Path | Contents |
|---|---|
| `src/undistortion/` | lens models (`lens_estimator.py`, `tinycnn.py`), undistortion, grid loss, image metrics, `evaluate.py`; `train/` training code (`train_<model>`); `data/` synthetic fisheye dataset generation |
| `src/lane_detection/` | BezierLaneNet (`model/bezierlanenet.py`), lane data preparation (`data/`), training notebook (`train/`) |
| `src/object_detection/` | detection dataset building (`data/`), YOLO26n training (`train/`) |
| `src/pipeline/` | end-to-end pipeline (`pipeline.py`, `app.py`), warning module (`warning/`), web dashboard and REST API (`dashboard.py`, `dashboard_static/`) |
| `models/<model>/` | checkpoint `<model>.pt` (downloaded, not in git) and result files: `metrics_<model>.json`, `history_<model>.csv`, `train_<model>.log`, figures |
| `configs/` | training configuration of every model (`train_<model>.json` / `.yaml`), label statistics of the dataset (`label_stats.json`), YOLO26n data file |
| `tests/` | unit, API and model tests (`pytest`), load test (`tests/load/`) |
| `docker/`, `docker-compose.yml`, `docker-compose.gpu.yml` | dashboard image, Prometheus and Grafana configuration |
| `docs/` | architecture figures, evidence (test and load-test reports, screenshots) |
| `scripts/` | download and upload of the checkpoints (GitHub release) |

## 1. Get the checkpoints

The checkpoints are attached to the GitHub release `models-v1`:
https://github.com/Jhonstau/FPT2026_KLTN_FisheyeUndistortion/releases/tag/models-v1

```bash
python scripts/download_models.py        # -> models/MobileViTv2/MobileViTv2.pt, models/InceptionV3/InceptionV3.pt, ...
```

The script needs only the Python standard library and checks every file against its SHA-256 hash. The files can
also be downloaded by hand from the release page and put in `models/<name>/<name>.pt`.

| Model | File |
|---|---|
| MobileViTv2 (lens, proposed, used by the pipeline) | `models/MobileViTv2/MobileViTv2.pt` |
| Inception-V3 (lens, baseline) | `models/InceptionV3/InceptionV3.pt` |
| TinyCNN (lens, baseline) | `models/TinyCNN/TinyCNN.pt` |
| MobileViTv2 without attention (lens, ablation) | `models/MobileViTv2_NoAttention/MobileViTv2_NoAttention.pt` |
| BezierLaneNet ResNet-18 (lanes) | `models/BezierLaneNet/BezierLaneNet.pt` |
| YOLO26n (road users) | `models/YOLO26n/YOLO26n.pt` |

## 2. Run with Docker (dashboard, Prometheus, Grafana)

Needs Docker with Compose v2 and the checkpoints in `models/`. Copy a fisheye video to `media/sample.mp4` for the
**Open sample video** button.

```bash
docker compose up -d --build                                                    # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build    # NVIDIA GPU
docker compose ps                     # the dashboard turns "healthy" once the models are loaded
docker compose down
```

| Service | URL | Notes |
|---|---|---|
| Dashboard | http://localhost:8501 | |
| Swagger API docs | http://localhost:8501/api/docs | OpenAPI 3 description at `/api/openapi.json` (`src/pipeline/dashboard_static/openapi.json`) |
| Prometheus | http://localhost:9090 | scrapes the dashboard's `/metrics` every 5 s |
| Grafana | http://localhost:3000 | dashboard "Fisheye ADAS"; viewing needs no login, editing uses `admin` / `admin` |

The image (`docker/Dockerfile`) holds the code and libraries only; `models/` and `media/` are mounted read-only, so a
missing checkpoint is reported on the page and by `/api/health` (HTTP 503). The CD workflow also publishes the image as
`ghcr.io/jhonstau/fpt2026_kltn_fisheyeundistortion/dashboard:latest`.

### Main API routes

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/state` | full engine state |
| GET | `/api/health` | 200 when the models are loaded, 503 while loading or after an error |
| POST | `/api/open` | `{"kind": "sample" \| "file" \| "camera" \| "url", "spec": "..."}` |
| POST | `/api/upload` | multipart `file`: a video or an image |
| POST | `/api/control` | change settings, e.g. `{"lens_model": "InceptionV3", "precision": "fp16"}` |
| POST | `/api/feedback` | save the frame on screen with ground truth |
| GET / POST / DELETE | `/api/history[/<id>]` | saved frames |
| GET | `/metrics` | Prometheus metrics |
| GET | `/stream/{fisheye,undistorted,source}` | MJPEG video streams |

## 3. Run without Docker

Python 3.11 or 3.12. Install PyTorch for your machine first, then the rest:

```bash
python -m venv .venv
.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
.venv/Scripts/pip install -r docker/requirements-dashboard.txt
.venv/Scripts/pip install pytest scikit-image locust ruff

.venv/Scripts/python.exe src/pipeline/dashboard.py                              # dashboard at http://127.0.0.1:8501
.venv/Scripts/python.exe src/pipeline/app.py media/sample.mp4 outputs/out.mp4   # pipeline on one video
```

(On Linux and macOS use `.venv/bin/`.) The lens model is chosen in the dashboard settings or with
`Pipeline(fisheye_model="MobileViTv2" | "InceptionV3" | "TinyCNN")`.

## 4. Tests

```bash
python -m pytest                    # everything; model tests need the checkpoints
python -m pytest -m "not slow"      # what CI runs: no checkpoints, no GPU
python tests/load/run_load_test.py --users 10,50,100,200,400 --time 45s    # with the dashboard running
```

| File | Covers |
|---|---|
| `tests/test_risk_assessment.py` | warning rules |
| `tests/test_lens_models.py` | lens curve least-squares layer, TinyCNN shape and size, the four lens checkpoints |
| `tests/test_extras.py` | feedback store, Prometheus format |
| `tests/test_api.py` | every HTTP endpoint with a stub engine; every route documented in `openapi.json` |
| `tests/test_inference.py` | lane and vehicle checkpoints, FP16 against FP32 |

Last run: `docs/evidence/test-report.txt`. Load test: `docs/evidence/load_test.md`.

## 5. Reproducing the results

### Dataset

The processed synthetic fisheye dataset (70,000 images, 640 x 640, train 60,946 / dev 4,574 / test 4,480, with
`labels.csv` per split and `norm_stats.json`) is the public output of the Kaggle notebook
https://www.kaggle.com/code/dangnguyenminhduy/fisheye-v3-dataset-d. Download it with
`kaggle kernels output dangnguyenminhduy/fisheye-v3-dataset-d -p <dataset>`.

It was generated from public sources: BDD100K, IDD and Mapillary Vistas (flat road images), Poly Haven and OpenPano
panoramas (CC0). To rebuild it:

| Step | Script (`src/undistortion/data/`) |
|---|---|
| Panoramas | `fetch_polyhaven.py`, `extract_openpano.py`, `build_pano_set_v2.py`; every panorama's split is pinned in `panorama_sources.csv` |
| Synthetic fisheye images | `gen_v3.py` (shards, split by a hash of the source file name; one sample is made by `synth_v3.py`) |
| Merge shards | `assemble_v3.py` (writes `labels.csv` per split and `norm_stats.json`, the same as `configs/label_stats.json`) |

### Training

All models were trained on Kaggle (NVIDIA Tesla T4), seed 42. The configuration of every run is in
`configs/train_<model>`; the code reads the dataset from `/kaggle/input`.

| Model | Code | Configuration |
|---|---|---|
| MobileViTv2 | `src/undistortion/train/train_MobileViTv2.py` | `configs/train_MobileViTv2.json` |
| Inception-V3 | `src/undistortion/train/train_InceptionV3.ipynb` | `configs/train_InceptionV3.json` |
| TinyCNN | `src/undistortion/train/train_TinyCNN.ipynb` | `configs/train_TinyCNN.json` |
| MobileViTv2 without attention | `src/undistortion/train/train_MobileViTv2_NoAttention.py` | `configs/train_MobileViTv2_NoAttention.json` |
| BezierLaneNet | `src/lane_detection/data/prep_*.ipynb`, then `src/lane_detection/train/train_BezierLaneNet.ipynb` | `configs/train_BezierLaneNet.json` |
| YOLO26n | `src/object_detection/data/objdet_raw.ipynb`, `objdet_dataset_build.ipynb`, then `src/object_detection/train/train_YOLO26n.ipynb` | `configs/train_YOLO26n.yaml`, `configs/data_YOLO26n.yaml` |

### Evaluation of the lens models

```bash
python src/undistortion/evaluate.py --data <dataset>/test
```

Predicts every test image with the four lens checkpoints and writes `outputs/evaluation/summary.csv` (parameters, mean and
median grid error, median PSNR and SSIM, parameter MAE) and one CSV per model.

The training logs and per-epoch histories behind the report's figures are in `models/<model>/`.

## Data and licence notes

The code is under the MIT licence in `LICENSE`. The datasets keep their own licences and are used for research only.
The team's street video is not published (it may show faces and licence plates); use your own fisheye video as
`media/sample.mp4`. The warning system is a research prototype, not a driving aid.
