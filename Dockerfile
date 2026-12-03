# btcpuzzle.info client v2 - Docker image (NVIDIA GPUs; for example vast.ai).
#
#   docker build -t btcpuzzle .
#   docker run --gpus all -e USERTOKEN="..." -e PUZZLE=71 btcpuzzle
#   docker run --gpus all -e USERTOKEN="..." btcpuzzle --puzzle 135 --devices 0,1
#   docker run --gpus all btcpuzzle selftest
#
# The environment variables are those of the v1 image (PUZZLE, USERTOKEN,
# WORKERNAME, APISHARE, PUBKEY, TELEGRAM_TOKEN, TELEGRAM_CHATID, CUSTOM_RANGE,
# SAVE_KEY, CLOUDSEARCH_MODE) plus GPU_MODE, DEVICES / GPU_INDEX, BACKEND,
# CPU_THREADS and API_URL. Arguments after the image name go to the client.
#
# One container drives every GPU it sees (worker names get a g0, g1, ...
# suffix per GPU); v1 started one process per GPU.
#
# Kangaroo puzzles keep a checkpoint in /data (the working directory). Keep
# /data across restarts (a volume, or the instance disk on vast.ai) so that a
# restart resumes the same kangaroos.

# -------- build --------
# CUDA 12.8 is the newest that builds machine code for both GTX 10xx (Pascal)
# and RTX 50xx (Blackwell, sm_120); the kernel is embedded in the binary, so
# the runtime image needs only the NVIDIA driver.
FROM nvidia/cuda:12.8.1-devel-ubuntu20.04@sha256:30c856f86af19ad8779e1658c79ce233ed7c8b34ec19a03b347a5e904b8f8284 AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config \
 && rm -rf /var/lib/apt/lists/*
ARG RUST_TOOLCHAIN=1.100.0
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain ${RUST_TOOLCHAIN}
ENV PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH

# Official builds pass the build hash (see README). The operator key comes
# from crates/client/operator.pub; BTCPUZZLE_OPERATOR_KEY overrides it for tests.
ARG BTCPUZZLE_BUILD_HASH=""
ARG BTCPUZZLE_OPERATOR_KEY=""
ENV BTCPUZZLE_BUILD_HASH=$BTCPUZZLE_BUILD_HASH \
    BTCPUZZLE_OPERATOR_KEY=$BTCPUZZLE_OPERATOR_KEY

WORKDIR /src
COPY . .
RUN cargo build --release -p btcpuzzle \
 && cp target/release/btcpuzzle /btcpuzzle

# -------- runtime --------
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
# The OpenCL loader plus NVIDIA's ICD entry: OpenCL is the fallback when the
# embedded CUDA kernel cannot start (on NVIDIA cards range and kangaroo run
# through CUDA). The NVIDIA container runtime mounts the driver libraries.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ocl-icd-libopencl1 ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /etc/OpenCL/vendors \
 && echo "libnvidia-opencl.so.1" > /etc/OpenCL/vendors/nvidia.icd
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Empty values are ignored (pool.conf in /data, if any, then applies; the
# puzzle defaults to 71 as in v1).
ENV PUZZLE="" \
    USERTOKEN="" \
    WORKERNAME="" \
    APISHARE="" \
    PUBKEY="" \
    TELEGRAM_TOKEN="" \
    TELEGRAM_CHATID="" \
    CUSTOM_RANGE="" \
    SAVE_KEY="" \
    CLOUDSEARCH_MODE="false"

COPY --from=build /btcpuzzle /usr/local/bin/btcpuzzle
# v1 paths: cloud instances and user templates run `bash /app/btcpuzzle.sh`
# (Vast.ai onstart), and custom scripts may call /app/btcpuzzle with v1 flags.
COPY docker/btcpuzzle.sh /app/btcpuzzle.sh
RUN chmod +x /app/btcpuzzle.sh \
 && ln -s /usr/local/bin/btcpuzzle /app/btcpuzzle
WORKDIR /data
# Arguments after the image name still go to the client (passed through).
ENTRYPOINT ["/app/btcpuzzle.sh"]
