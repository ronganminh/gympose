# Moi truong chay video-factory: Python + thu vien ghim cung + FFmpeg + Ollama.
# KHONG chua code repo (job tu checkout), model AI (actions/cache), video hay token.
FROM python:3.11-slim-bookworm
LABEL org.opencontainers.image.source=https://github.com/ronganminh/gympose
ARG OLLAMA_VERSION=0.40.22
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git xz-utils zstd procps fontconfig fonts-dejavu-core libgl1 libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz -o /tmp/ff.tar.xz \
 && mkdir /tmp/ff && tar -xf /tmp/ff.tar.xz -C /tmp/ff --strip-components=1 \
 && install -m755 /tmp/ff/bin/ffmpeg /tmp/ff/bin/ffprobe /usr/local/bin/ && rm -rf /tmp/ff*
# May GitHub khong co GPU -> bo thu vien CUDA/ROCm/Vulkan cho nhe
RUN curl -fsSL --retry 3 https://github.com/ollama/ollama/releases/download/v${OLLAMA_VERSION}/ollama-linux-amd64.tar.zst -o /tmp/o.tar.zst \
 && tar --zstd -xf /tmp/o.tar.zst -C /usr && rm /tmp/o.tar.zst \
 && rm -rf /usr/lib/ollama/*cuda* /usr/lib/ollama/*rocm* /usr/lib/ollama/*vulkan* /usr/lib/ollama/mlx*
COPY requirements.lock /opt/requirements.lock
RUN pip install --no-cache-dir -r /opt/requirements.lock
# OpenCV 5 bo bo do mat Haar (CascadeClassifier) khoi ban thuong -> thay bang ban contrib CUNG phien ban
# (back_photos.py can de loai pose nhin thang bi YOLO nham la quay lung)
RUN pip uninstall -y opencv-python opencv-python-headless \
 && pip install --no-cache-dir opencv-contrib-python-headless==5.1.0.95 \
 && python -c "import cv2; c=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml'); assert not c.empty(); print('haar ok', cv2.__version__)"
RUN ffmpeg -version | head -1 && ollama --version \
 && python -c "import cv2, torch, sklearn, ultralytics, faster_whisper, gdown, scenedetect; print(cv2.__version__, torch.__version__, ultralytics.__version__)"
