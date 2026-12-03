# Build environment for the Linux x64 release.
#
# CUDA 12.8 targets GTX 10xx (Pascal) up to RTX 50xx (Blackwell) cards, and Ubuntu 20.04 (glibc
# 2.31) keeps the binaries runnable on older distributions. OpenCL needs no
# build dependency (the library is loaded at run time).
FROM nvidia/cuda:12.8.1-devel-ubuntu20.04@sha256:30c856f86af19ad8779e1658c79ce233ed7c8b34ec19a03b347a5e904b8f8284

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config \
 && rm -rf /var/lib/apt/lists/*

ARG RUST_TOOLCHAIN=1.100.0
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain ${RUST_TOOLCHAIN}
ENV PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH

WORKDIR /src
