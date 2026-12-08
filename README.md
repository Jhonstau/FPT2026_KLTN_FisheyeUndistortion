# Learning Fisheye Lens Parameters for Image Undistortion in a Driver Warning Pipeline

FPT University capstone project, group GFA26AI05. A fisheye dashcam frame is undistorted with lens parameters that a
small network predicts from the image itself. Two detectors trained only on flat images then run on
the undistorted frame, one for lanes and one for road users, and a rule-based module raises forward-collision and
lane-departure warnings.

## Models

| Part | Model | Role | Parameters | Test result |
|---|---|---|---|---|
| Lens estimation | Our Model | ours, used by the pipeline | 4.00 M | grid error 5.31 pixels, PSNR 23.64 dB, SSIM 0.729 |
| Lens estimation | TinyCNN | baseline | 0.22 M | grid error 7.86 pixels, PSNR 22.19 dB, SSIM 0.706 |
| Lens estimation | SingleNet | baseline | 59.80 M | grid error 9.14 pixels, PSNR 23.09 dB, SSIM 0.722 |
| Lens estimation | Ablation: No Attention | ablation | 2.30 M | grid error 5.61 pixels, PSNR 23.46 dB, SSIM 0.725 |
| Lens estimation | Ablation: Baseline Loss | ablation | 4.00 M | grid error 5.00 pixels, PSNR 23.80 dB, SSIM 0.731 |
| Lens estimation | Ablation: No Attention + Baseline Loss | ablation | 2.30 M | grid error 5.32 pixels, PSNR 23.62 dB, SSIM 0.729 |
| Lane detection | BezierLaneNet, ResNet-18 | pipeline | 4.25 M | F1 0.845 (TuSimple, CULane, CurveLanes) |
| Road users | YOLO26n run_2 | pipeline (dashboard default) | 2.38 M | mAP50 0.458, mAP50-95 0.262 (611 test images) |
| Road users | YOLO26n run_1 | pipeline | 2.38 M | mAP50 0.630, mAP50-95 0.391 (2,998 test images) |

Lens results are the mean over the 4,480 test images of the synthetic fisheye dataset, for the seed-42 checkpoint
of each model (Our Model and TinyCNN were trained with 3 seeds; the files here are seed 42). Our Model is
MobileViTv2-0.75 with attention pooling, trained with our loss (L1 grid error + 0.2 x Smooth L1 on the parameters).
"No Attention" removes the backbone self-attention and replaces the attention pooling by the mean of the tokens;
"Baseline Loss" trains with grid pixels / 10 + 0.3 x Smooth L1 on the parameters instead of our loss; the third
ablation does both. Everything else is the same as Our Model. All six lens models can be chosen in the
dashboard (Lens model). The two YOLO26n runs have the same architecture and classes but different data splits, so
their scores are not directly comparable; the dashboard can switch between them (Vehicle detector).

## Repository layout

| Path | Contents |
|---|---|
| `src/undistortion/` | lens models (`lens_estimator.py`, `our_model.py`, `tinycnn.py`, `singlenet.py`), undistortion, re-aimed views for the detectors (`virtual_view.py`), grid loss, image metrics, `evaluate.py`; `train/` training code (`train_<model>`); `data/` synthetic fisheye dataset generation |
| `src/lane_detection/` | BezierLaneNet (`model/bezierlanenet.py`), lane data preparation (`data/`), training notebook (`train/`) |
| `src/object_detection/` | detection dataset building (`data/`, including the run_2 image list `dataset_YOLO26n_run2.csv`), YOLO26n training (`train/`) |
| `src/pipeline/` | end-to-end pipeline (`pipeline.py`, `app.py`), warning module (`warning/`), web dashboard and REST API (`dashboard.py`, `dashboard_static/`), camera delay test (`measure_camera_delay.py`) |
| `models/<model>/` | checkpoint `<model>.pt` (also on the GitHub release; `SingleNet.pt` only there) and result files: `metrics_<model>.json`, `history_<model>.csv`, `train_<model>.log`, figures |
| `configs/` | training configuration of every model (`train_<model>.json` / `.yaml`), label statistics of the dataset (`label_stats.json`), YOLO26n data file |
| `tests/` | unit, API and model tests (`pytest`), load test (`tests/load/`) |
| `docker/`, `docker-compose.yml`, `docker-compose.gpu.yml` | dashboard image, Prometheus and Grafana configuration |
| `docs/` | architecture figures, evidence (test and load-test reports, screenshots) |
| `scripts/` | download and upload of the checkpoints (GitHub release) |

## 1. Get the checkpoints

The checkpoints are attached to the GitHub release `models-v2`:
https://github.com/Jhonstau/FPT2026_KLTN_FisheyeUndistortion/releases/tag/models-v2

```bash
python scripts/download_models.py        # -> models/OurModel/OurModel.pt, models/SingleNet/SingleNet.pt, ...
```

All of them except `SingleNet.pt` are also in git. `SingleNet.pt` (240 MB) is over GitHub's 100 MB file limit,
so it is only on the release; without it the dashboard simply leaves SingleNet out of the lens model menu.

The script needs only the Python standard library and checks every file against its SHA-256 hash. The files can
also be downloaded by hand from the release page and put in `models/<name>/<name>.pt`.

| Model | File |
|---|---|
| Our Model (lens, used by the pipeline) | `models/OurModel/OurModel.pt` |
| TinyCNN (lens, baseline) | `models/TinyCNN/TinyCNN.pt` |
| SingleNet (lens, baseline) | `models/SingleNet/SingleNet.pt` |
| Ablation: No Attention (lens) | `models/OurModel_NoAttention/OurModel_NoAttention.pt` |
| Ablation: Baseline Loss (lens) | `models/OurModel_BaselineLoss/OurModel_BaselineLoss.pt` |
| Ablation: No Attention + Baseline Loss (lens) | `models/OurModel_NoAttention_BaselineLoss/OurModel_NoAttention_BaselineLoss.pt` |
| BezierLaneNet ResNet-18 (lanes) | `models/BezierLaneNet/BezierLaneNet.pt` |
| YOLO26n run_2 (road users, dashboard default) | `models/YOLO26n_run2/YOLO26n_run2.pt` |
| YOLO26n run_1 (road users) | `models/YOLO26n/YOLO26n.pt` |

## 2. Run with Docker (dashboard, Prometheus, Grafana)

Needs Docker with Compose v2 and the checkpoints in `models/`. Copy a fisheye video to `media/sample.mp4` for the
**Open sample video** button. If `media/sample.mp4` is missing, any video named `sample_video` in `media/`
(`sample_video.mov`, `sample_video.mkv`, ...) is used instead; it is looked up again on every request, so a file
dropped in while the dashboard runs is picked up without a restart.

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
| POST | `/api/control` | change settings, e.g. `{"lens_model": "SingleNet", "detector": "yolo26n_run1", "detector_view": "square", "precision": "fp16"}` |
| POST | `/api/feedback` | save the frame on screen with ground truth |
| GET / POST / DELETE | `/api/history[/<id>]` | saved frames |
| GET | `/metrics` | Prometheus metrics, including `dashboard_delay_ms` (delay per stage from camera to warning) |
| GET / POST | `/api/arrivals`, `/api/camera_delay` | camera-to-laptop delay test (`src/pipeline/measure_camera_delay.py`) |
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
.venv/Scripts/python.exe src/pipeline/app.py                                    # the sample video (see above)
```

(On Linux and macOS use `.venv/bin/`.) The lens model is chosen in the dashboard settings or with
`Pipeline(fisheye_model="OurModel" | "TinyCNN" | "SingleNet" | "OurModel_NoAttention" | ...)`.

In the dashboard the undistorted branch is framed in one of two ways (setting "Undistorted framing"): **Re-aimed**
(default) points a virtual camera along the driving direction, found once per video from optical flow, and gives the
lane detector an 800 x 288 view and the vehicle detector a 640 x 360 view of the whole frame; **Square** undistorts
the centre square with the camera's own aim and cuts the top. The detectors themselves are never retrained.

## 4. Tests

```bash
python -m pytest                    # everything; model tests need the checkpoints
python -m pytest -m "not slow"      # what CI runs: no checkpoints, no GPU
python tests/load/run_load_test.py --users 10,50,100,200,400 --time 45s    # with the dashboard running
```

| File | Covers |
|---|---|
| `tests/test_risk_assessment.py` | warning rules |
| `tests/test_lens_models.py` | lens curve least-squares layer, TinyCNN and Our Model shapes and sizes, the six lens checkpoints |
| `tests/test_extras.py` | feedback store, Prometheus format |
| `tests/test_api.py` | every HTTP endpoint with a stub engine; every route documented in `openapi.json` |
| `tests/test_inference.py` | lane and vehicle checkpoints, FP16 against FP32, sample video lookup |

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

All models were trained on Kaggle (NVIDIA Tesla T4; SingleNet on a Tesla P100), seed 42. The configuration of every run is in
`configs/train_<model>`; the code reads the dataset from `/kaggle/input`.

| Model | Code | Configuration |
|---|---|---|
| Our Model | `src/undistortion/train/train_OurModel.py` | `configs/train_OurModel.json` |
| TinyCNN | `src/undistortion/train/train_TinyCNN.ipynb` | `configs/train_TinyCNN.json` |
| SingleNet | `src/undistortion/train/train_SingleNet.ipynb` | `configs/train_SingleNet.json` |
| Ablation: No Attention | `src/undistortion/train/train_OurModel_NoAttention.py` | `configs/train_OurModel_NoAttention.json` |
| Ablation: Baseline Loss | `src/undistortion/train/train_OurModel_BaselineLoss.py` | `configs/train_OurModel_BaselineLoss.json` |
| Ablation: No Attention + Baseline Loss | `src/undistortion/train/train_OurModel_NoAttention_BaselineLoss.py` | `configs/train_OurModel_NoAttention_BaselineLoss.json` |
| BezierLaneNet | `src/lane_detection/data/prep_*.ipynb`, then `src/lane_detection/train/train_BezierLaneNet.ipynb` | `configs/train_BezierLaneNet.json` |
| YOLO26n run_1 | `src/object_detection/data/objdet_raw.ipynb`, `objdet_dataset_build.ipynb`, then `src/object_detection/train/train_YOLO26n.ipynb` | `configs/train_YOLO26n.yaml`, `configs/data_YOLO26n.yaml` |
| YOLO26n run_2 | `src/object_detection/train/train_YOLO26n_run2.ipynb` (builds the YOLO folders from `src/object_detection/data/dataset_YOLO26n_run2.csv`; best checkpoint = highest Dev recall) | `configs/train_YOLO26n_run2.yaml` |

### Evaluation of the lens models

```bash
python src/undistortion/evaluate.py --data <dataset>/test
```

Predicts every test image with the six lens checkpoints and writes `outputs/evaluation/summary.csv` (parameters, mean
grid error, mean PSNR and SSIM, parameter MAE) and one CSV per model.

The training logs and per-epoch histories behind the report's figures are in `models/<model>/`.

## Data and licence notes

The code is under the MIT licence in `LICENSE`. The datasets keep their own licences and are used for research only.
The team's street video is not published (it may show faces and licence plates); use your own fisheye video as
`media/sample.mp4` or `media/sample_video.<extension>`. The warning system is a research prototype, not a driving aid.
