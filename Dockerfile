FROM python:3.11-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first (much smaller ~200MB vs ~2GB)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
RUN pip install --no-cache-dir flask==3.1.0 gunicorn==23.0.0 opencv-python-headless==4.11.0.86 numpy==2.2.3 easyocr==1.7.2

COPY vision_server.py .

# Pre-download EasyOCR model during build (so it doesn't download at runtime)
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"

EXPOSE 10000

CMD ["gunicorn", "vision_server:app", "--bind", "0.0.0.0:10000", "--timeout", "120", "--workers", "1"]
