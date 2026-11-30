FROM docker.io/nvidia/cuda:12.8.1-base-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
RUN apt-get update -q && apt-get install -y -q --no-install-recommends ffmpeg python3 python3-pip ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip3 install -q --no-cache-dir daft pyarrow pandas numpy huggingface_hub opencv-python-headless
WORKDIR /work
