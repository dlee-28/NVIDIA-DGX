# NVIDIA NGC PyTorch base image — prebuilt with CUDA, cuDNN, NCCL, and
# PyTorch tuned for DGX A100 nodes.
FROM nvcr.io/nvidia/pytorch:24.05-py3

WORKDIR /workspace

# System deps for OpenCV / image IO
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /workspace/data /workspace/checkpoints /workspace/assets

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace \
    NCCL_DEBUG=WARN \
    OMP_NUM_THREADS=4

ENTRYPOINT ["/bin/bash"]
