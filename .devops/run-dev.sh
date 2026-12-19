#!/bin/sh
# Run the candle Vulkan and CUDA development container.
#
# The image contains both the Vulkan toolchain (loader, validation layers,
# Mesa ICDs) and the CUDA 13.5.1 development toolkit (nvcc, CUDART, cuBLAS,
# cuRAND, NVRTC). On an NVIDIA host, `--gpus all` / CDI provides the host
# NVIDIA driver, CUDA driver API (libcuda.so) and NVIDIA Vulkan ICD, so both
# Vulkan and CUDA Candle code can run. On a Mesa/AMD/Intel host the container
# still supports Vulkan/CPU development and can compile CUDA code, but CUDA
# execution requires an NVIDIA GPU.
#
# Usage:
#   .devops/run-dev.sh                     # interactive shell
#   .devops/run-dev.sh -- cargo test ...   # run a command instead
#
# The candle checkout is mounted at /mnt/workspace. It is located
# automatically (the parent directory of this script), so the script works
# from anywhere and for any checkout location; override with CANDLE_DIR. The
# host's GPU is passed through (--device /dev/dri for Mesa GPUs, or
# --gpus all via CDI when the NVIDIA driver is loaded), and the host's
# Hugging Face cache is mounted so models (and the HF token) do not have to
# be re-downloaded inside the container.
#
# SYS_PTRACE and PERFMON are granted so the debugging and profiling tools in
# the image (gdb, samply, flamegraph) can inspect the processes they launch.
#
# Environment variables set on the host are forwarded into the container:
#   CANDLE_BACKEND          example backend selection (cpu, cuda, metal, vulkan)
#   CANDLE_VULKAN_TEST_GPU  vulkan device index for the test suite
#   CANDLE_VULKAN_SLANG_OPT slangc optimization override for shader builds
#   MESA_VK_DEVICE_SELECT   select the host GPU for Vulkan (PCI id or name)
#   CUDA_VISIBLE_DEVICES    select the GPU(s) visible to CUDA
#   CUDA_COMPUTE_CAP        CUDA compute capability for cudaforge when
#                           nvidia-smi is unavailable (e.g. 120 for sm_120)
#   HF_TOKEN                Hugging Face access token
set -eu

IMAGE=${CANDLE_DEV_IMAGE:-candle-dev}

# Locate the candle checkout: the parent of this script's directory,
# resolved to an absolute path so the mount is correct no matter where the
# script is invoked from or where the checkout lives.
# shellcheck disable=SC1007 # CDPATH= is a temporary empty assignment prefix
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# SCRIPT_DIR is absolute, so the ".." path is absolute and CDPATH is not
# consulted; no CDPATH= prefix is needed here.
CANDLE_DIR=${CANDLE_DIR:-$(cd -- "$SCRIPT_DIR/.." && pwd)}

if [ ! -d "$CANDLE_DIR" ]; then
    echo "error: candle checkout not found at $CANDLE_DIR (set CANDLE_DIR)" >&2
    exit 1
fi

# Allow a leading "--" to separate script options from the container
# command.
if [ "${1:-}" = "--" ]; then
    shift
fi

# MESA_VK_DEVICE_SELECT selects the host GPU that Vulkan uses (vendor:
# device PCI id or device name). When the caller is not a login shell the
# variable may be unset even though /etc/environment defines it; fall
# back to that value so the container's device ordering matches the
# host's.
if [ -z "${MESA_VK_DEVICE_SELECT:-}" ] && [ -r /etc/environment ]; then
    MESA_VK_DEVICE_SELECT=$(sed -n 's/^MESA_VK_DEVICE_SELECT=//p' /etc/environment | tail -n 1)
fi

# Forward selected host environment variables when set.
ENV_ARGS=""
for name in CANDLE_BACKEND CANDLE_VULKAN_TEST_GPU CANDLE_VULKAN_SLANG_OPT MESA_VK_DEVICE_SELECT CUDA_VISIBLE_DEVICES CUDA_COMPUTE_CAP HF_TOKEN; do
    # shellcheck disable=SC2087 # fixed list of variable names
    eval "value=\${$name:-}"
    if [ -n "$value" ]; then
        ENV_ARGS="${ENV_ARGS} -e ${name}=${value}"
    fi
done

# Mount the host's Hugging Face cache when present.
HF_MOUNT=""
HF_CACHE=${HOME}/.cache/huggingface
if [ -d "$HF_CACHE" ]; then
    HF_MOUNT="--volume ${HF_CACHE}:/root/.cache/huggingface"
fi

# Allocate a TTY only when attached to one, so the script also works
# piped or from automation.
TTY_FLAG="-i"
if [ -t 0 ] && [ -t 1 ]; then
    TTY_FLAG="-it"
fi

# GPU passthrough: with the NVIDIA driver loaded, the host's /dev/dri nodes
# do not cover the proprietary driver; use the container runtime's GPU
# support instead (Podman via CDI, Docker via the nvidia runtime). This
# exposes the NVIDIA driver, libcuda (CUDA driver API) and Vulkan ICD, so both
# the CUDA and Vulkan backends can run in the container. On a Mesa host pass
# the DRM devices directly (Vulkan only; no NVIDIA GPU/driver for CUDA).
GPU_ARGS="--device /dev/dri"
if [ -e /dev/nvidiactl ] && [ -e /dev/nvidia0 ]; then
    GPU_ARGS="--gpus all"
fi

# shellcheck disable=SC2086
docker run ${TTY_FLAG} --rm \
    ${GPU_ARGS} \
    --cap-add=SYS_PTRACE \
    --cap-add=PERFMON \
    --volume "${CANDLE_DIR}:/mnt/workspace" \
    ${HF_MOUNT} \
    ${ENV_ARGS} \
    "$IMAGE" "$@"