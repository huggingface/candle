#!/bin/sh
# Build the candle Vulkan and CUDA development container image.
#
# Usage: .devops/build-dev.sh
#
# The image is tagged candle-dev (override with CANDLE_DEV_IMAGE). The
# Dockerfile (.devops/Dockerfile) builds from
# docker.io/nvidia/cuda:13.5.1-devel-ubuntu26.04 (Ubuntu 26.04 + CUDA 13.5.1 devel) and
# includes both Vulkan and CUDA development toolchains.
# The Dockerfile copies nothing from the repository, so the build context is
# this directory only; the checkout (including target/) is not sent to the
# container engine.
set -eu

# shellcheck disable=SC1007 # CDPATH= is a temporary empty assignment prefix
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
IMAGE=${CANDLE_DEV_IMAGE:-candle-dev}

docker build -f "$SCRIPT_DIR/Dockerfile" -t "$IMAGE" "$SCRIPT_DIR"
