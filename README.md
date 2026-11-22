# Learning Fisheye Lens Parameters for Image Undistortion in a Driver Warning Pipeline

FPT University capstone project, group GFA26AI05. A fisheye dashcam frame is undistorted with lens parameters that a
small network predicts from the image itself (no checkerboard), then two detectors trained only on flat images run
on it, one for lanes and one for road users, and a rule-based module raises forward-collision and lane-departure
warnings. The detectors are never retrained on fisheye images.

```
fisheye video ─► our lens model on 40 frames ─► median lens curve ─► Kannala–Brandt parameters ─► undistortion map (once)
              └► cv2.remap every frame ─► YOLO26n (road users) + BezierLaneNet ResNet-18 (lanes) ─► OC-SORT ─► warnings
```

| Part | Model | Main result (test set) | Size |
|---|---|---|---|
| Lens estimation | Our model (`PolarCurveNet` in the code) | grid error 4.67 pixels, PSNR 22.64 dB | 0.33 million parameters, 2.4 ms on a T4 |
| Lane detection | BezierLaneNet, ResNet-18 | F1 0.845 (TuSimple + CULane + CurveLanes) | 4.25 million parameters |
| Road users | YOLO26n | mAP50 0.630, mAP50-95 0.391 | 2.38 million parameters |
| Full pipeline | | 26.4 frames per second end to end on a T4, 34.4 on an RTX 4060 Laptop GPU | |

The report, slides and other hand-over files are in [`deliverables/`](deliverables/).

## Repository layout

| Path | Contents |
|---|---|
| `Pipeline/` | end-to-end pipeline (`pipeline.py`), warning module (`warning/`), web dashboard (`dashboard.py`, `dashboard_static/`), inference benchmark (`benchmark_optimization.py`) |
| `FisheyeDistortion/` | synthetic fisheye dataset generation, our lens model and the baselines, training kernels, evaluation; checkpoints and result files in `models/kout/` |
| `LaneDetection/` | lane data preparation notebooks, BezierLaneNet (`model/baseline_model.py`), training kernel, the run used by the pipeline |
| `ObjectDetection/` | detection dataset building (BDD100K, IDD, Mapillary Vistas), YOLO26n training, the run used |
| `tests/` | unit, API and inference tests (`pytest`), load test (`tests/load/`) |
| `docker/`, `docker-compose.yml`, `docker-compose.gpu.yml` | dashboard image, Prometheus and Grafana configuration |
| `.github/workflows/` | CI (lint and tests on every push) and CD (build, push to ghcr.io, smoke test, optional deploy) |
| `docs/` | evidence (test, load-test and benchmark reports, screenshots), architecture figures, model comparison slides |
| `deliverables/` | report (PDF, DOCX), slides (PPTX, PDF), demo video |
| `CHECKPOINTS.md` | the eight checkpoints, their paths, sizes and hashes |

## Setup

Python 3.11 or 3.12. Install PyTorch for your machine first (CUDA build for a GPU), then the rest:

```bash
python -m venv .venv
.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
.venv/Scripts/pip install -r docker/requirements-dashboard.txt
.venv/Scripts/pip install pytest locust onnx onnxruntime ruff          # tests, load test, benchmark, lint
```

(On Linux and macOS use `.venv/bin/` instead of `.venv/Scripts/`.) Training and dataset generation need the extra
packages in `FisheyeDistortion/requirements.txt`.

Checkpoints: see [`CHECKPOINTS.md`](CHECKPOINTS.md). Each file must sit at the path listed there.

## Run with Docker (dashboard, Prometheus, Grafana)

Needs Docker with Compose v2 and the checkpoints in place. Copy a fisheye video to `media/sample.mp4` for the
**Open sample video** button.

```bash
docker compose up -d --build                                                    # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build    # NVIDIA GPU
docker compose ps                     # the dashboard turns "healthy" once the models are loaded
docker compose down                   # stop (saved frames, metrics history and Grafana settings stay in volumes)
```

| Service | URL | Notes |
|---|---|---|
| Dashboard | http://localhost:8501 | API documentation (Swagger UI) at http://localhost:8501/api/docs |
| Prometheus | http://localhost:9090 | scrapes the dashboard's `/metrics` every 5 s, keeps 15 days |
| Grafana | http://localhost:3000 | dashboard "Fisheye ADAS" opens as the home page; viewing needs no login, editing uses `admin` / `admin` (set `GRAFANA_ADMIN_PASSWORD` to change it) |

The image (`docker/Dockerfile`) holds the code and libraries only. The checkpoints, training logs and sample video are
mounted read-only from this folder, so a missing file is reported on the page and by `/api/health` (HTTP 503)
instead of breaking the build. Measured on 2026-11-12: CPU image 3.2 GB, GPU image 10.8 GB; the sample video runs at
4.5 frames per second on the CPU and 20.2 on an RTX 4060 Laptop GPU (side by side, FP32). Stream URLs (RTSP, HTTP)
work from the container; a USB camera needs Linux (`devices: ["/dev/video0:/dev/video0"]` on the dashboard service).

The CD workflow publishes the same image as `ghcr.io/<owner>/<repository>/dashboard:latest`; to run it instead of
building, set `DASHBOARD_IMAGE` to that name and use `docker compose up -d --no-build`.

## Run the dashboard without Docker

```bash
.venv/Scripts/python.exe Pipeline/dashboard.py                    # opens http://127.0.0.1:8501
.venv/Scripts/python.exe Pipeline/dashboard.py --open sample --device cpu --host 0.0.0.0 --port 8600
```

- **Live**: open the sample video (`media/sample.mp4`, or the path in `DASHBOARD_SAMPLE_VIDEO`), a file, an
  uploaded video or image, a camera or a stream URL. The lens is estimated once, then the detectors run on the
  fisheye frame, the undistorted frame or both side by side. All settings sit behind the gear button on the player
  (input, speed, pacing, FP32 / FP16, lens model, thresholds, warnings, turn signal, vehicle width); the statistics
  are folded under the video (**...more**).
- **Save frame** stores the frame on screen with what the models predicted and, optionally, the correct answer
  (warning level, lane count, vehicle count) as ground truth. **Saved frames** lists, edits and deletes them;
  **Record** saves the processed video.
- Keys: `Space`/`K` play, `1` `2` `3` input, `W` warnings, `T` theatre, `F` full screen.

Runs on [waitress](https://docs.pylonsproject.org/projects/waitress/) by default (`--server flask` for the Flask
development server).

### HTTP API

Interactive documentation at `/api/docs`; the OpenAPI 3 description is `Pipeline/dashboard_static/openapi.json`,
served at `/api/openapi.json` (a test checks that every route is in it).

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/state` | full engine state (polled by the page; one snapshot per 100 ms shared by all clients) |
| GET | `/api/health` | 200 when the models are loaded, 503 while loading or after an error |
| POST | `/api/open` | `{"kind": "sample" \| "file" \| "camera" \| "url", "spec": "..."}` |
| POST | `/api/upload` | multipart `file`: a video or an image |
| POST | `/api/control` | change settings, e.g. `{"view": "undistorted", "precision": "fp16"}` |
| POST | `/api/seek`, `/api/recalibrate`, `/api/record`, `/api/reset_stats` | transport and session |
| POST | `/api/feedback` | save the frame on screen: `{"note": "", "truth": {"level": "SAFE", "lanes": 2, "vehicles": 3}}` |
| GET / POST / DELETE | `/api/history[/<id>]` | list, edit (note, ground truth), delete saved frames |
| GET | `/metrics` | Prometheus metrics (requests, latency per endpoint, frames per second, stage times, warning counts, CPU, RAM, GPU) |
| GET | `/stream/{fisheye,undistorted,source}` | MJPEG video streams |
| GET | `/download/{log.csv,segments.csv,history.json}` | exports |

Saved frames are stored as plain files under `Pipeline/outputs/dashboard/feedback/` (`feedback.jsonl`, one JSON
record per saved frame, plus the JPEG frames); no database server is needed.

### Monitoring

`docker compose up` starts Prometheus and Grafana already connected (configuration in `docker/prometheus/` and
`docker/grafana/`). The Grafana dashboard shows the processing rate, latency per stage, detections and warnings,
requests per second, mean and slowest response time and error responses per endpoint, CPU, memory, GPU use and
GPU memory, and saved predictions by rating. Without Docker, point any Prometheus at `http://127.0.0.1:8501/metrics`.

## Tests

```bash
.venv/Scripts/python.exe -m pytest                  # everything (29 tests); inference tests need the checkpoints
.venv/Scripts/python.exe -m pytest -m "not slow"    # what CI runs: no checkpoints, no GPU
```

| File | Covers |
|---|---|
| `tests/test_risk_assessment.py` | warning rules: empty road, approaching car in path, static car, car two lanes away, lane drift, turn signal |
| `tests/test_lens_curve.py` | our lens model: least-squares layer, monotone output, angle–radius resampling, parameter count |
| `tests/test_extras.py` | feedback store, Prometheus format, CPU reading across server threads |
| `tests/test_api.py` | every HTTP endpoint with a stub engine; every route documented in `openapi.json` |
| `tests/test_inference.py` | real checkpoints: output structure, ResNet-18 lane model, threshold 0.8, FP16 against FP32 |

Last full run: 29 passed (`docs/evidence/test-report.txt`).

## Load test

With the dashboard running and a video playing:

```bash
.venv/Scripts/python.exe tests/load/run_load_test.py --users 10,50,100,200,400 --time 45s
```

Result on an RTX 4060 laptop (load generator on the same machine): 0 % failures up to 400 concurrent viewers,
1,307 requests per second, 95th percentile 53 ms at 400 viewers (`docs/evidence/load_test.md`).

## Inference optimisation benchmark

```bash
.venv/Scripts/python.exe Pipeline/benchmark_optimization.py        # writes Pipeline/outputs/benchmark/optimization.md
```

FP32 against FP16 (GPU), ONNX Runtime FP32 and INT8 (CPU): latency, memory and the effect on accuracy. Last run:
`docs/evidence/optimization_benchmark.md` (ONNX Runtime cuts our model's CPU latency from 5.96 to 2.42 ms with the
same accuracy; FP16 halves GPU memory).

## Reproducing the results

The datasets are not in this repository (size and licences). They are rebuilt from the public sources: BDD100K,
IDD and Mapillary Vistas (flat images and detection boxes), Poly Haven and OpenPano panoramas (CC0), TuSimple, CULane
and CurveLanes (lanes), WoodScape (real fisheye evaluation). Training ran on Kaggle (NVIDIA Tesla T4), with seeds 42,
1 and 2.

| Step | How |
|---|---|
| Panoramas | `FisheyeDistortion/scripts/_tools/fetch_polyhaven.py`, `extract_openpano.py`, `build_pano_set_v2.py`; splits pinned in `FisheyeDistortion/kaggle_upload/dataset_v3_panoramas_v2/panorama_sources.csv` |
| Synthetic fisheye dataset (70,000 images) | `FisheyeDistortion/scripts/_tools/synth_v3.py` (one sample), `gen_v3.py` (shards, split by source hash), `build_gen_kernels_v3d.py` (Kaggle kernels), `assemble_v3.py` (merge, `norm_stats.json`) |
| Train our lens model and the baselines | Kaggle kernels from `FisheyeDistortion/scripts/_tools/build_train_kernels_v3d*.py` (`FisheyeDistortion/kernels/kernel_polar.py` for our model) |
| Lens estimation table (grid error, PSNR) | `FisheyeDistortion/scripts/_tools/eval_v3_local.py --data <test set>` |
| CPU latency of the lens models | `FisheyeDistortion/scripts/_tools/bench_cpu_all.py` |
| WoodScape-like stress test | `FisheyeDistortion/scripts/_tools/stress_test.py` |
| Lane data and BezierLaneNet | preparation notebooks `LaneDetection/LaneDetection_baseline/kaggle_upload/prep_*/`, training kernel and push script `LaneDetection/LaneDetection_baseline/build_kaggle_bezier.py` |
| Detection data and YOLO26n | `ObjectDetection/build_kaggle_raw_csv.py` (raw table), `ObjectDetection/kaggle_upload/kernel_objdet/` (cleaning), `ObjectDetection/build_kaggle_yolo26n.py` (training) |
| Pipeline on a video | `Pipeline/app.py` (set the video path at the top) or the dashboard |
| Model comparison slides | `docs/slides/make_comparison_slide.py` (reads the result files in this folder) |

## Data and licence notes

The code is under the licence in `LICENSE`. The datasets keep their own licences and are used for research only.
The team's street video is not published (it may show faces and licence plates); use your own fisheye video as
`media/sample.mp4`. The warning system is a research prototype, not a driving aid.
