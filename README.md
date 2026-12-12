# Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System using Fisheye Camera for Driver Assistance

FPT University capstone project, group GFA26AI05, project code FA26AI70.

| | |
|---|---|
| Team | Nguyen Ke Thinh, Dang Nguyen Minh Duy, Nguyen Ngoc Bao Phuc |
| Supervisors | Nguyen Xuan Huy, Nguyen Quoc Trung |

This project provides a pipeline to un-distort video in real time from a fisheye camera into flat images, and then
pass the un-distorted images to detection models that are trained solely on flat images. Around the un-distortion
model it builds a simple driver-assistance pipeline: an object detection model, a lane detection model and a
rule-based module that gives collision and lane-departure warnings. The pipeline receives the un-distorted frames and
returns them alongside its own predictions.

Instead of adapting the models to the camera, the project adapts the camera's images to the models: a lightweight
network estimates the lens parameters directly from the images, so fisheye frames can be un-distorted without
retraining the detectors and without manual calibration.

## Models

| Part | Model | Role | Parameters |
|---|---|---|---|
| Lens estimation | Our Model | proposed model | 3.99 M |
| Lens estimation | TinyCNN | baseline | 0.21 M |
| Lens estimation | SingleNet | baseline | 59.79 M |
| Lens estimation | Ablation: No Attention | ablation | 2.30 M |
| Lens estimation | Ablation: Baseline Loss | ablation | 3.99 M |
| Lens estimation | Ablation: No Attention + Baseline Loss | ablation | 2.30 M |
| Lane detection | BezierLaneNet, ResNet-18 | pipeline | 4.10 M |
| Road users | YOLO26n | pipeline | 2.37 M |

## Repository layout

| Path | Contents |
|---|---|
| `src/undistortion/` | lens models (`lens_estimator.py`, `our_model.py`, `tinycnn.py`, `singlenet.py`), undistortion, re-aimed views for the detectors (`virtual_view.py`), image metrics, `evaluate.py`, real-camera check (`real_camera_calibration.py`); `train/` training code (`train_<model>`); `data/` synthetic fisheye dataset generation |
| `src/lane_detection/` | BezierLaneNet (`model/bezierlanenet.py`), lane data preparation (`data/`), training notebook (`train/`) |
| `src/object_detection/` | detection dataset building (`data/`, including the image list `dataset_YOLO26n_run2.csv`), YOLO26n training (`train/`) |
| `src/pipeline/` | end-to-end pipeline (`pipeline.py`, `app.py`), warning module (`warning/`), web dashboard and REST API (`dashboard.py`, `dashboard_static/`), camera delay test (`measure_camera_delay.py`), speed benchmark (`benchmark_speed.py`), one video per lens model (`run_lens_models.py`) |
| `models/<model>/` | lens models: checkpoints `<model>_seed1.pt`, `_seed2.pt`, `_seed3.pt` (SingleNet's are on Google Drive, see section 1) and per seed `metrics_`, `history_`, `train_` (Kaggle log), `predictions_`, `image_metrics_` and `training_curves_<model>_seed<seed>`; detectors: `<model>.pt` and result files |
| `configs/` | training configuration of every model (`train_<model>.json` / `.yaml`), label statistics of the dataset (`label_stats.json`) |
| `tests/` | unit, API and model tests (`pytest`), load test (`tests/load/`) |
| `docker/`, `docker-compose.yml`, `docker-compose.gpu.yml` | dashboard image, Prometheus and Grafana configuration |
| `docs/` | architecture figures, evidence (test and load-test reports, screenshots) |
| `figures/` | notebook that draws the report's result figures (`metric_figures.ipynb`), the figures (`images/`) and the result files behind them (`results/`) |
| `scripts/` | checkpoint download (`download_models.py`) |

## 1. Get the checkpoints

Every lens model was trained with seeds 1, 2 and 3, so it has three checkpoints, `models/<name>/<name>_seed<seed>.pt`.
The dashboard, the pipeline and the tools use seed 1 (`DEFAULT_SEED` in `src/undistortion/lens_estimator.py`);
`evaluate.py` scores all three. All checkpoints are in git except SingleNet's: at 240 MB each they are over GitHub's
100 MB file limit, so they are on Google Drive, with their result files:
https://drive.google.com/drive/folders/1OGvYD3lUD6IsKXm0P0TufgKms67xhIz8

```bash
python scripts/download_models.py                       # every missing checkpoint
python scripts/download_models.py --models SingleNet    # only the three SingleNet checkpoints
```

The script needs only the Python standard library and checks every file against its SHA-256 hash. The SingleNet
checkpoints can also be downloaded by hand from the Drive folder into `models/SingleNet/`. Without them the
dashboard simply leaves SingleNet out of the lens model menu.

| Model | Files |
|---|---|
| Our Model (lens, used by the pipeline) | `models/OurModel/OurModel_seed{1,2,3}.pt` |
| TinyCNN (lens, baseline) | `models/TinyCNN/TinyCNN_seed{1,2,3}.pt` |
| SingleNet (lens, baseline) | `models/SingleNet/SingleNet_seed{1,2,3}.pt` (Google Drive) |
| Ablation: No Attention (lens) | `models/OurModel_NoAttention/OurModel_NoAttention_seed{1,2,3}.pt` |
| Ablation: Baseline Loss (lens) | `models/OurModel_BaselineLoss/OurModel_BaselineLoss_seed{1,2,3}.pt` |
| Ablation: No Attention + Baseline Loss (lens) | `models/OurModel_NoAttention_BaselineLoss/OurModel_NoAttention_BaselineLoss_seed{1,2,3}.pt` |
| BezierLaneNet ResNet-18 (lanes) | `models/BezierLaneNet/BezierLaneNet.pt` |
| YOLO26n (road users) | `models/YOLO26n_run2/YOLO26n_run2.pt` |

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
| POST | `/api/control` | change settings, e.g. `{"lens_model": "SingleNet", "detector_view": "square", "precision": "fp16"}` |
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

### Datasets

All of them are on Kaggle. The two image lists (lanes and road users) are CSV files that point into the public
image datasets; attach the CSV and its image datasets to the Kaggle notebook as inputs.

| Model | Data | Link |
|---|---|---|
| Lens models | synthetic fisheye dataset (70,000 images, 640 x 640, train 60,946 / dev 4,574 / test 4,480, with `labels.csv` per split and `norm_stats.json`); notebook output | https://www.kaggle.com/code/dangnguyenminhduy/fisheye-v3-dataset-d |
| Lens models | panoramas the fisheye images are rendered from (only needed to rebuild the dataset) | https://www.kaggle.com/datasets/dangnguyenminhduy/fisheye-v3-panoramas-v2 |
| BezierLaneNet | lane image list and labels, `cleaned_laneDataset.csv` (TuSimple, CULane, CurveLanes) | https://www.kaggle.com/datasets/dangnguyenminhduy/bezier-baseline-csv |
| BezierLaneNet | TuSimple images | https://www.kaggle.com/datasets/manideep1108/tusimple |
| BezierLaneNet | CULane images | https://www.kaggle.com/datasets/manideep1108/culane |
| BezierLaneNet | CurveLanes images | https://www.kaggle.com/datasets/bnyadmohammed/curvelanes |
| YOLO26n | road-user image list and boxes, `dataset_ObjDetect.csv` (61,225 images; the same file is in git as `src/object_detection/data/dataset_YOLO26n_run2.csv`) | https://www.kaggle.com/datasets/dangnguyenminhduy/yolo26n-run2-code |
| YOLO26n | BDD100K images | https://www.kaggle.com/datasets/awsaf49/bdd100k-dataset |
| YOLO26n | IDD images | https://www.kaggle.com/datasets/redzapdos123/indian-driving-dataset-detections-yolov11 |
| YOLO26n | Mapillary Vistas images | https://www.kaggle.com/datasets/kaggleprollc/mapillary-vistas-image-data-collection |

The fisheye dataset is a notebook output: download it with
`kaggle kernels output dangnguyenminhduy/fisheye-v3-dataset-d -p <dataset>`. The others download with
`kaggle datasets download <owner>/<name> -p <folder> --unzip`. The lane notebooks run in order: the three
`src/lane_detection/data/prep_*.ipynb` (one per lane dataset, each with `bezier-baseline-csv` and its image dataset
attached), then `src/lane_detection/train/train_BezierLaneNet.ipynb` with the three prep notebooks' outputs attached.

The fisheye dataset was generated from public sources: BDD100K, IDD and Mapillary Vistas (flat road images), Poly Haven and OpenPano
panoramas (CC0). To rebuild it:

| Step | Script (`src/undistortion/data/`) |
|---|---|
| Panoramas | `fetch_polyhaven.py`, `extract_openpano.py`, `build_pano_set_v2.py`; every panorama's split is pinned in `panorama_sources.csv` |
| Synthetic fisheye images | `gen_v3.py` (shards, split by a hash of the source file name; one sample is made by `synth_v3.py`) |
| Merge shards | `assemble_v3.py` (writes `labels.csv` per split and `norm_stats.json`, the same as `configs/label_stats.json`) |

### Training

All models were trained on Kaggle (NVIDIA Tesla T4). The six lens models were each trained with seeds 1, 2 and 3:
the training scripts read the seed from the `FISH_SEED` environment variable (default 1), and nothing else differs
between the seeds. Every lens model keeps the epoch with the best mean Dev PSNR, and early stopping counts epochs
without a better Dev PSNR. The configuration of every run is in `configs/train_<model>`; the code reads the dataset
from `/kaggle/input`.

| Model | Code | Configuration |
|---|---|---|
| Our Model | `src/undistortion/train/train_OurModel.py` | `configs/train_OurModel.json` |
| TinyCNN | `src/undistortion/train/train_TinyCNN.py` | `configs/train_TinyCNN.json` |
| SingleNet | `src/undistortion/train/train_SingleNet.py` | `configs/train_SingleNet.json` |
| Ablation: No Attention | `src/undistortion/train/train_OurModel_NoAttention.py` | `configs/train_OurModel_NoAttention.json` |
| Ablation: Baseline Loss | `src/undistortion/train/train_OurModel_BaselineLoss.py` | `configs/train_OurModel_BaselineLoss.json` |
| Ablation: No Attention + Baseline Loss | `src/undistortion/train/train_OurModel_NoAttention_BaselineLoss.py` | `configs/train_OurModel_NoAttention_BaselineLoss.json` |
| BezierLaneNet | `src/lane_detection/data/prep_*.ipynb`, then `src/lane_detection/train/train_BezierLaneNet.ipynb` | `configs/train_BezierLaneNet.json` |
| YOLO26n | `src/object_detection/train/train_YOLO26n_run2.ipynb` (builds the YOLO folders from `src/object_detection/data/dataset_YOLO26n_run2.csv`; best checkpoint = highest Dev recall) | `configs/train_YOLO26n_run2.yaml` |

### Evaluation of the lens models

```bash
python src/undistortion/evaluate.py --data <dataset>/test
```

Predicts every test image with the six lens models, each with seeds 1, 2 and 3, and writes
`outputs/evaluation/summary.csv` (one row per model and seed: parameters, mean PSNR and SSIM, parameter MAE),
`outputs/evaluation/summary_mean.csv` (the mean of the three seeds per model) and one CSV per model and seed.
`--seeds 1` scores one seed only.

The training logs and per-epoch histories behind the report's figures are in `models/<model>/`.

## 6. Tools

| Tool | What it does | Command | Output |
|---|---|---|---|
| Camera delay test | times the delay from the live camera to the laptop with screen flashes; open the camera in the dashboard and point it at the screen first | `python src/pipeline/measure_camera_delay.py` | median delay in ms, stored in the dashboard per camera (first part of the delay bar, also in Grafana) |
| Lens evaluation | parameter MAE, PSNR and SSIM of the lens models on the test split, per seed and as the mean of the seeds (see section 5) | `python src/undistortion/evaluate.py --data <dataset>/test [--models OurModel] [--seeds 1] [--limit 500]` | `outputs/evaluation/summary.csv`, `summary_mean.csv`, `<name>_seed<seed>_test.csv` |
| Real-camera lens check | calibrates a real fisheye camera with a checkerboard, then scores each lens model against it; three steps: `capture` (live preview, saves board views; `--screen` shows the board on this screen), `calibrate`, `compare` | `python src/undistortion/real_camera_calibration.py capture --url <stream URL>`, then `calibrate --session <folder>`, then `compare --session <folder>` | `outputs/real_camera/<session>/`: `calibration.json`, `compare.csv` (pose-only reprojection error, line straightness per model), `figures/` |
| Speed benchmark | parameters, latency (mean and standard deviation, batch 1) and memory of the lens models, undistortion remap, both detectors and one full frame, on CPU and GPU (FP32, FP16) | `python src/pipeline/benchmark_speed.py [--parts lens,remap,detectors,frame] [--devices cpu,cuda] [--runs 100] [--onnx]` | table on screen, `outputs/benchmark/speed.csv` |
| One video per lens model | runs the full pipeline once per lens model on the same clip | `python src/pipeline/run_lens_models.py [--video <video>] [--start 60 --duration 120] [--models OurModel,TinyCNN]` | `outputs/lens_models/<video>_<model>.mp4` and `_camera.json` |
| Warning demo | runs the warning module on a simulated road, no models needed | `python demo_synthetic.py drift` or `lane_change`, from `src/pipeline/warning/` | `risk_<scenario>.mp4`, `risk_<scenario>.jsonl` |
| Load test | Locust load test of the dashboard API at several user counts; the dashboard must be running | `python tests/load/run_load_test.py --users 10,50,100,200 --time 60s` | `outputs/loadtest/summary.md` |
| System figures | deployment architecture and session sequence diagrams | `python docs/architecture/system_figures.py` | `docs/architecture/figures/*.png` |
| Checkpoints | downloads missing checkpoints (from GitHub; SingleNet's from Google Drive) and checks their SHA-256 hashes | `python scripts/download_models.py [--models SingleNet] [--force]` | `models/<name>/<name>_seed<seed>.pt`, `models/<name>/<name>.pt` |

## Data and licence notes

The code is under the MIT licence in `LICENSE`. The datasets keep their own licences and are used for research only.
The team's street video is not published (it may show faces and licence plates); use your own fisheye video as
`media/sample.mp4` or `media/sample_video.<extension>`. The warning system is a research prototype, not a driving aid.
