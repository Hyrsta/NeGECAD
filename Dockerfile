# Training and evaluation environment of the paper: Python 3.10, torch 2.3.0 + CUDA 12.1 and the
# prebuilt PyTorch3D wheel that requirements.txt pins.
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git wget \
        libgl1-mesa-glx libosmesa6 libglu1-mesa libxrender1 libxext6 libsm6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/negecad
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --no-deps -r requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu121

COPY . .
RUN pip install --no-cache-dir --no-deps -e .
