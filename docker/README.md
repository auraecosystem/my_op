# CPU Docker image

This image provides a reproducible Linux build environment for the repository's
TensorFlow CPU custom-op example. It installs TensorFlow CPU, compiles the
`ZeroOut` C++ custom op, and runs its test during `docker build`.

The image deliberately targets **CPU only**. It does not claim to build or run
the CUDA `TimeTwo` kernel. CUDA builds require a compatible combination of
TensorFlow, CUDA toolkit, cuDNN, compiler, and host NVIDIA driver; those versions
must be selected together rather than inferred from the host.

## Build

From the repository root:

```bash
docker build --build-arg TF_VERSION=2.15.1 -t aura-my-op:tf2.15-cpu .
```

The Docker build fails if the custom-op compilation or its test fails.

## Run an interactive development container

```bash
docker run --rm -it aura-my-op:tf2.15-cpu
```

## Re-run the CPU custom-op test

```bash
docker run --rm aura-my-op:tf2.15-cpu \
  make TF_CXX_STANDARD=c++17 zero_out_test
```

## Choose another TensorFlow version

```bash
docker build --build-arg TF_VERSION=2.16.2 \
  -t aura-my-op:tf2.16-cpu .
```

A different TensorFlow release is a build input, not a compatibility guarantee.
Run the full build and test for every version you intend to support.

## Scope and limitations

- Python 3.10 on Debian Bookworm.
- TensorFlow CPU package only.
- Builds and tests `tensorflow_zero_out`.
- Does not compile the legacy CUDA custom op.
- Does not publish a wheel or push an image to a registry.
- The container image is a development/build environment, not a production
  inference server.

The Makefile's default C++ standard remains C++11 for compatibility with older
TensorFlow installations. The Docker build explicitly selects C++17 for the
TensorFlow 2.15 toolchain.
