# Dashboard image for the fisheye driving-assistance pipeline (src/pipeline/dashboard.py).
#
# The image holds the code and the Python libraries only. Model checkpoints (*.pt) and the sample video are not in
# git, so docker-compose.yml mounts them read-only from the repository folder at run time.
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t fisheye-adas-dashboard .                       # CPU
#   docker build -f docker/Dockerfile -t fisheye-adas-dashboard:gpu \
#       --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 .            # NVIDIA GPU
# Normally started through docker-compose.yml (dashboard + Prometheus + Grafana).

FROM python:3.12-slim

# CPU wheels by default; the GPU image passes a CUDA index (docker-compose.gpu.yml)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

# OpenCV runtime libraries (ultralytics also pulls the GUI build of OpenCV, which needs libGL)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch first, so ultralytics / boxmot / timm do not pull the default build
RUN pip install --index-url ${TORCH_INDEX_URL} torch==2.14.1 torchvision==0.29.1

COPY docker/requirements-dashboard.txt /tmp/requirements-dashboard.txt
RUN pip install -r /tmp/requirements-dashboard.txt \
    # keep a single, headless OpenCV (ultralytics installs opencv-python next to it)
    && pip uninstall -y opencv-python \
    && pip install --force-reinstall --no-deps opencv-python-headless==4.10.0.84

# code + small result files only (see .dockerignore)
COPY . /app

RUN mkdir -p /app/.cache /app/outputs /app/media /app/models

EXPOSE 8501

# 503 while the models load or when a checkpoint is missing, 200 once the engine is ready
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/api/health')" || exit 1

CMD ["python", "src/pipeline/dashboard.py", "--host", "0.0.0.0", "--port", "8501", "--no-browser"]
