FROM python:3.13-slim

# Libraries needed by OpenCV and MediaPipe (which loads PortAudio even for images)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN chown app:app /app

# CPU-only PyTorch keeps the image much smaller
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER app
ENV PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_BACKEND=openvino \
    ALLOWED_MODELS=yolov8n.pt \
    PORT=7860

# Download the models now, so the container starts without fetching anything
COPY --chown=app:app models.py .
RUN python models.py

COPY --chown=app:app . .

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=4)"

# Settings are in gunicorn.conf.py
CMD ["gunicorn", "app:app"]
