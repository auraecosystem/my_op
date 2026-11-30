# CPU development/build image for the TensorFlow custom-op examples.
# The CUDA example is intentionally excluded: it requires a matching CUDA,
# cuDNN, TensorFlow, and host-driver toolchain.
FROM python:3.10-slim-bookworm

ARG TF_VERSION=2.15.1
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace/my_op

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      make \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install "tensorflow-cpu==${TF_VERSION}"

COPY . .

# Build and execute the CPU ZeroOut custom-op test during image creation.
# TensorFlow 2.15 uses the C++17 toolchain; the legacy Makefile default remains
# C++11 for users building against older TensorFlow releases.
RUN make TF_CXX_STANDARD=c++17 zero_out_test

CMD ["bash"]
