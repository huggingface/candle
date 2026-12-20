# Candle development container for Vulkan and CUDA.
#
# Base image: ubuntu 26.04 LTS ("resolute") with the CUDA 13.5.1 development
# toolkit (docker.io/nvidia/cuda:13.5.1-devel-ubuntu26.04). The CUDA base matches the
# Ubuntu 26.04 release used by ubuntu:latest and provides nvcc, CUDA headers
# and development libraries for building candle with `--features cuda`.
#
# This image supports both Candle GPU backends:
#   - Vulkan: loader, tools, Mesa ICDs (AMD, Intel, llvmpipe), validation
#     layers, plus GL/X11 runtime libs needed by the NVIDIA Vulkan ICD. On an
#     NVIDIA host, nvidia-container-toolkit/CDI injects the host NVIDIA driver
#     libraries and Vulkan ICD into the container; on AMD/Intel hosts the Mesa
#     ICDs are used.
#   - CUDA: the CUDA 13.5.1 development toolkit is in the image (nvcc, CUDART,
#     cuBLAS/cuBLASLt, cuRAND, NVRTC, driver stubs). The NVIDIA kernel driver
#     and libcuda.so are provided by the host at runtime via
#     nvidia-container-toolkit/CDI (`--gpus all`), so running CUDA code requires
#     an NVIDIA host.
#
# CUDARC_CUDA_VERSION=13040 is set because the workspace's cudarc 0.19.10
# only knows CUDA toolkits through 13.4; CUDA 13.5 is ABI-compatible with the
# cuda/cublas/cublasLt/curand/nvrtc libraries cudarc links. Remove it when
# cudarc supports CUDA 13.5.
#
# The Slang shader compiler (slangc) is not preinstalled: candle's
# `candle-vulkan-kernels` crate builds it from source as part of the cargo
# build, via its `shader-slang-dev` build dependency, so the image only
# needs the C/C++ toolchain, cmake, and git.
#
# The image is multi-stage: a "builder" compiles vkpeak and the Rust
# profiling tools from source, and only the resulting binaries are copied
# into the final image, so the toolchains and build trees do not bloat it.
#
# Build with .devops/build-dev.sh, run with .devops/run-dev.sh.

# ---------------------------------------------------------------------------
# Stage 1: builder. Compiles everything that is built from source.
# ---------------------------------------------------------------------------
FROM docker.io/nvidia/cuda:13.5.1-devel-ubuntu26.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

# Build tools, Vulkan headers, and glslang (glslangValidator) for the
# vkpeak/ncnn shader compilation.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    ca-certificates \
    pkg-config \
    git \
    wget \
    python3 \
    libncurses-dev \
    libxml2-dev \
    libvulkan-dev \
    glslang-tools \
    && rm -rf /var/lib/apt/lists/*

# vkpeak, the Vulkan compute peak-throughput benchmark, built from source
# (with its ncnn submodule, which compiles ncnn's Vulkan shaders via
# glslangValidator). The resulting binary links ncnn statically.
RUN git clone --depth 1 --recurse-submodules --shallow-submodules \
        https://github.com/nihui/vkpeak.git /tmp/vkpeak \
    && cmake -S /tmp/vkpeak -B /tmp/vkpeak/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /tmp/vkpeak/build -j "$(nproc)" \
    && cp /tmp/vkpeak/build/vkpeak /usr/local/bin/vkpeak \
    && rm -rf /tmp/vkpeak

# Rust toolchain, used here only to compile the profiling/benchmark tools.
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
# sh.rustup.rs is the installer script; plain rustup.rs serves an HTML
# landing page and cannot be piped to a shell.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
# Install to a private root so only the binaries are copied into the final
# image (and the Rust toolchain itself is not).
RUN cargo install --root /usr/local/cargo-tools flamegraph samply hyperfine

# ---------------------------------------------------------------------------
# Stage 2: final image. Runtime dependencies + Rust + CUDA toolkit, plus the
# binaries built in stage 1.
# ---------------------------------------------------------------------------
FROM docker.io/nvidia/cuda:13.5.1-devel-ubuntu26.04

LABEL org.opencontainers.image.title="candle-dev" \
      org.opencontainers.image.description="Candle development container (Vulkan and CUDA)"

ENV DEBIAN_FRONTEND=noninteractive

# CUDA environment: expose the toolkit on PATH and provide CUDA_HOME/CUDA_PATH
# for cudarc and cudaforge. CUDARC_CUDA_VERSION=13040 works around cudarc
# 0.19.10 not recognizing CUDA 13.5 yet (13.4 is ABI-compatible for the libs
# it links); see the header comment.
ENV CUDA_HOME=/usr/local/cuda \
    CUDA_PATH=/usr/local/cuda \
    CUDARC_CUDA_VERSION=13040 \
    PATH=/usr/local/cuda/bin:${PATH}
RUN printf '%s\n' /usr/local/cuda/lib64 > /etc/ld.so.conf.d/cuda.conf && ldconfig

# 1. Core build tools and the CUDA development components needed by Candle's
# CUDA backend. The base image already provides the CUDA 13.5.1 development
# toolkit; these packages are listed explicitly so the image does not depend
# on the exact contents of the base tag.
# The -dev packages are used instead of the versioned runtime libraries
# (libncurses-dev pulls in the libtinfo6 runtime, libxml2-dev pulls in
# libxml2-16 on 26.04) so the image does not depend on the exact
# versioned runtime package names.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    ca-certificates \
    pkg-config \
    git \
    wget \
    python3 \
    libncurses-dev \
    libxml2-dev \
    cuda-nvcc-13-5 \
    cuda-cudart-dev-13-5 \
    cuda-nvrtc-dev-13-5 \
    cuda-driver-dev-13-5 \
    libcublas-dev-13-5 \
    libcurand-dev-13-5 \
    && rm -rf /var/lib/apt/lists/*

# 2. Vulkan loader, tools, Mesa ICD drivers (AMD, Intel, software), and
# validation layers. (libvulkan-dev pulls in the libvulkan1 loader.) The GL/X11
# runtime libraries are required by the host's NVIDIA Vulkan ICD
# (libGLX_nvidia.so) when it is injected by nvidia-container-toolkit/CDI; the
# Mesa ICDs do not need them.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libvulkan-dev \
    vulkan-tools \
    mesa-vulkan-drivers \
    vulkan-validationlayers \
    libegl1 \
    libgl1 \
    libglx0 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 3. Debugging and profiling tools. (RenderDoc is intentionally omitted:
# it is not packaged for Ubuntu 26.04, and its value is the qrenderdoc GUI,
# which is unusable in a headless container; apitrace and spirv-tools cover
# tracing and SPIR-V inspection.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    spirv-tools \
    apitrace \
    gdb \
    && rm -rf /var/lib/apt/lists/*

# 4. Rust toolchain (needed to build candle with the Vulkan or CUDA backend
# inside the container).
# The rustup installer adds the current stable; the build then switches the
# default to a pinned toolchain matching the host development machine, so
# the container's lint behavior (and the zero-warnings battery gate)
# matches the host's. Bump RUST_VERSION when the host toolchain is updated.
ARG RUST_VERSION=1.100.0
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    && rustup toolchain install "${RUST_VERSION}" --default \
    && rustup toolchain uninstall stable

# 5. Copy the source-built artifacts from the builder stage.
COPY --from=builder /usr/local/bin/vkpeak /usr/local/bin/
COPY --from=builder /usr/local/cargo-tools/bin/ /usr/local/bin/

# Marker for anyone inspecting the container.
RUN printf '%s\n' \
    'candle-dev: Candle development container (Vulkan and CUDA).' \
    'Vulkan: loader/Mesa ICDs in image; on NVIDIA hosts the host driver and NVIDIA Vulkan ICD are injected via nvidia-container-toolkit/CDI.' \
    'CUDA: CUDA 13.5.1 toolkit in image; the NVIDIA driver/libcuda and GPU devices are provided by the host via nvidia-container-toolkit/CDI (--gpus all).' \
    > /etc/candle-container-role

WORKDIR /mnt/workspace
CMD ["/bin/bash"]
