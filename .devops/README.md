# Candle development container (Vulkan and CUDA)

A container for building, testing, and debugging candle with the **Vulkan**
and **CUDA** backends. The container provides the full toolchain (Rust,
Vulkan loader and Mesa Vulkan drivers, and the CUDA 13.5.1 development
toolkit) plus the debugging and profiling tools for the Rust code and the
compiled SPIR-V, so the full test suite and the examples can run without any
host-side Vulkan/CUDA/Rust setup beyond `docker`.

- **Vulkan** works with Mesa drivers (AMD/Intel/llvmpipe in the image) and,
  on an NVIDIA host, with the host's NVIDIA Vulkan ICD injected via
  nvidia-container-toolkit/CDI.
- **CUDA** requires an NVIDIA host at runtime: nvidia-container-toolkit/CDI
  (`--gpus all`) injects the host's NVIDIA kernel driver, `libcuda.so`, and
  device nodes. The image itself contains the CUDA 13.5.1 toolkit (`nvcc`,
  CUDART, cuBLAS/cuBLASLt, cuRAND, NVRTC, driver stubs). On an AMD/Intel host
  the container still supports Vulkan/CPU development and can compile CUDA
  code, but CUDA kernels cannot run without an NVIDIA GPU/driver.

The image is tagged `candle-dev` (override with `CANDLE_DEV_IMAGE`); the
scripts are `.devops/build-dev.sh` and `.devops/run-dev.sh`, and the
Dockerfile is `.devops/Dockerfile`.

The Slang shader compiler is not part of the image: `candle-vulkan-kernels`
builds it from source as part of the cargo build, via its `shader-slang-dev`
build dependency, so the image only needs the C/C++ toolchain, `cmake`, and
`git`.

All commands use the `docker` CLI; they work the same on hosts where the
docker runtime is provided by Podman.

## Layout

| File | Purpose |
| --- | --- |
| `Dockerfile` | Builds the `candle-dev` image from `docker.io/nvidia/cuda:13.5.1-devel-ubuntu26.04` (Ubuntu 26.04 + CUDA 13.5.1 devel, multi-stage), including Vulkan and CUDA toolchains. |
| `build-dev.sh` | Builds the image (tags `candle-dev`). |
| `run-dev.sh` | Runs the image with GPU access and the usual mounts; uses `--gpus all` on NVIDIA hosts, `--device /dev/dri` on Mesa hosts. |

## Image contents

Base: `docker.io/nvidia/cuda:13.5.1-devel-ubuntu26.04` (Ubuntu 26.04 LTS "resolute",
the same Ubuntu release that `ubuntu:latest` provided, plus the CUDA 13.5.1
development toolkit). The image is built in two stages: a builder compiles
vkpeak and the Rust profiling tools from source, and only the resulting
binaries are copied into the final image, so the toolchains and build trees
do not bloat it.

CUDA environment in the final image:

- `CUDA_HOME=/usr/local/cuda`, `CUDA_PATH=/usr/local/cuda`
- `/usr/local/cuda/bin` at the front of `PATH`
- `CUDARC_CUDA_VERSION=13040` because the workspace's `cudarc 0.19.10` only
  recognizes CUDA toolkits through 13.4; CUDA 13.5 is ABI-compatible with the
  libraries cudarc links. Remove it when cudarc adds CUDA 13.5 support.
- The NVIDIA kernel driver and `libcuda.so` are not in the image: they are
  provided by the NVIDIA host at runtime through nvidia-container-toolkit/CDI
  (`--gpus all`).

Build and run dependencies:

| Package | Provides |
| --- | --- |
| `docker.io/nvidia/cuda:13.5.1-devel-ubuntu26.04` | Ubuntu 26.04 base plus the CUDA 13.5.1 development toolkit: `nvcc`, CUDA headers, CUDART, cuBLAS/cuBLASLt, cuRAND, NVRTC, driver stubs. |
| `cuda-nvcc-13-5`, `cuda-cudart-dev-13-5`, `cuda-nvrtc-dev-13-5`, `cuda-driver-dev-13-5`, `libcublas-dev-13-5`, `libcurand-dev-13-5` | CUDA development components needed by Candle's CUDA backend, listed explicitly so the image does not depend on the exact contents of the base tag. |
| `build-essential`, `cmake`, `pkg-config`, `git`, `curl`, `wget`, `ca-certificates`, `libncurses-dev`, `libxml2-dev` | Core build tools. The `-dev` packages pull in the runtime libraries (`libncurses-dev` → `libtinfo6`, `libxml2-dev` → `libxml2-16` on 26.04), so the image does not depend on the exact versioned runtime package names. `build-essential`, `cmake`, and `git` are also what the `shader-slang-dev` build dependency needs to compile the Slang shader compiler from source during the cargo build, and what `nvcc`/the CUDA build needs for host compilation. |
| `libvulkan-dev` | Vulkan loader (installs `libvulkan1`) and development headers. |
| `vulkan-tools` | `vulkaninfo` and friends. |
| `mesa-vulkan-drivers` | Mesa Vulkan ICD drivers: AMD (radv), Intel (ANV/HASVK), and the llvmpipe software driver. NVIDIA GPUs are not covered by these drivers; on an NVIDIA host the proprietary ICD is injected by nvidia-container-toolkit / CDI. |
| `vulkan-validationlayers` | Validation layers, including the printf layer used by the `test_vulkan_shader_printf` test. |
| `libegl1`, `libgl1`, `libglx0`, `libxext6` | GL/X11 runtime libraries required to load the NVIDIA proprietary Vulkan ICD (`libGLX_nvidia.so`) injected from the host; the Mesa ICDs do not need them. |
| Rust (rustup, pinned by the `RUST_VERSION` ARG, currently `1.100.0`) | Installed under `/usr/local/cargo` / `/usr/local/rustup`. Pinned to the host development machine's toolchain (instead of the floating current stable) so the container's lint behavior matches the host's: newer toolchains add lints that the workspace has not been cleaned up for, which would fail the zero-warnings battery gate. Bump `RUST_VERSION` in the Dockerfile when the host toolchain is updated. |

The Slang shader compiler (`slangc`) is not installed in the image. It is
built from source by the
[`shader-slang-dev`](https://github.com/amejia1/shader-slang-dev) build
dependency of `candle-vulkan-kernels`, whose build script is invoked by cargo
on every build of the workspace (and which skips the compile when the
artifacts already exist in the shared `target/` directory). The built
`slangc` (and the runtime-loaded plugin libraries it needs) live under
`target/.../build/shader-slang-src-*/out/`, and
`candle-vulkan-kernels/build.rs` invokes that `slangc`, never one from the
`PATH`. The ash/gpu-allocator dependency pins and their upstreaming path,
plus the Slang `printf` debugging notes, are documented in
[`candle-vulkan-kernels/README.md`](../candle-vulkan-kernels/README.md).

Debugging and profiling tools:

| Tool | Purpose |
| --- | --- |
| `spirv-tools` | `spirv-dis` (disassemble), `spirv-val` (validate), and `spirv-opt` (optimize/inspect) for the SPIR-V binaries `build.rs` produces. |
| `apitrace` | Vulkan/OpenGL call tracing (`apitrace` CLI). The `qapitrace` GUI needs a display. |
| `gdb` | Native/Rust debugger. |
| `flamegraph` (cargo) | CPU flame graphs. On Linux this shells out to a host `perf` binary, which must match the host kernel and is not installed in the image (see Notes). |
| `samply` (cargo) | Sampling profiler (self-contained; no `perf` binary needed). |
| `hyperfine` (cargo) | Command-line benchmarking. |
| `vkpeak` (source build) | Vulkan compute peak-throughput benchmark, built from `https://github.com/nihui/vkpeak` (with its `ncnn` submodule). |

RenderDoc is intentionally omitted: it is not packaged for Ubuntu 26.04, and
its primary value (the `qrenderdoc` GUI) is unusable in a headless
container. `spirv-tools` (SPIR-V inspection/validation) and `apitrace` (API
tracing) cover the debugging workflows RenderDoc would otherwise provide for
a compute-only backend.

Note: LunarG's Ubuntu APT repository (`packages.lunarg.com/vulkan/ubuntu`)
is no longer available (its URLs return 404), so the Vulkan toolchain comes
from Ubuntu's own packages, vkpeak is built from source, the Slang compiler
is built from source as part of the cargo build (via the `shader-slang-dev`
build dependency), and the Rust profiling tools are installed with
`cargo install`.

## Build

```sh
.devops/build-dev.sh
```

Tags the image `candle-dev` (override with `CANDLE_DEV_IMAGE`).
The build context is the `.devops` directory only, since the Dockerfile
copies nothing from the repository.

## Run

```sh
# Interactive shell (the checkout is mounted at /mnt/workspace):
.devops/run-dev.sh

# Run a command inside the container:
.devops/run-dev.sh -- cargo check --features vulkan -p candle-vulkan-kernels

# Select the vulkan device for the test suite (a device index; 0 on a
# single-GPU host):
CANDLE_VULKAN_TEST_GPU=1 .devops/run-dev.sh -- \
    cargo test --features vulkan --workspace --no-fail-fast

# CUDA development and tests (requires an NVIDIA GPU visible via --gpus all):
.devops/run-dev.sh -- cargo test --features cuda -p candle-core \
    --test tensor_tests zeros_gpu -- --nocapture

# Run a Candle example with the CUDA backend:
CANDLE_BACKEND=cuda .devops/run-dev.sh -- \
    cargo run --release --features cuda --example quantized-qwen3 -- --prompt "..."
```

The run script passes the host GPU through: on a host with an AMD/Intel Mesa
GPU it passes `--device /dev/dri`, and when the NVIDIA driver is loaded
(`/dev/nvidiactl` and `/dev/nvidia0` exist) it passes `--gpus all` instead,
using Podman's CDI support or Docker's nvidia runtime. On an NVIDIA host,
generate the CDI spec once with
`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` (with the
nvidia-container-toolkit package installed). `--gpus all` injects the host's
NVIDIA driver libraries, CUDA driver API (`libcuda.so`), and NVIDIA Vulkan
ICD. On a Mesa host the container can still build/run Vulkan and CPU code,
but CUDA execution requires an NVIDIA GPU/driver.

The script mounts the candle checkout (located automatically from the
script, i.e. the parent of `.devops`; override with `CANDLE_DIR`) at
`/mnt/workspace`, and mounts the host's Hugging Face cache at
`/root/.cache/huggingface` so models and the HF token do not have to be
re-downloaded. It also grants `SYS_PTRACE` and `PERFMON` so the debugger and
profilers can inspect the processes they launch.

Host environment variables that are set are forwarded into the container:
`CANDLE_BACKEND`, `CANDLE_VULKAN_TEST_GPU`, `CANDLE_VULKAN_SLANG_OPT`,
`MESA_VK_DEVICE_SELECT`, `CUDA_VISIBLE_DEVICES`, `CUDA_COMPUTE_CAP`, and
`HF_TOKEN`. On Linux hosts, when the caller is not a login shell, an unset
`MESA_VK_DEVICE_SELECT` falls back to the value in `/etc/environment`, so the
container's device ordering matches the host's when the host pins a GPU
there. Without such a pin the container's device ordering is the driver's
default enumeration, which may differ from the host's (for example a
software or secondary device may come first), so `CANDLE_VULKAN_TEST_GPU`
indices must not be copied blindly between host and container.

`CUDA_VISIBLE_DEVICES` limits which NVIDIA GPU(s) are visible to CUDA.
`CUDA_COMPUTE_CAP` tells cudaforge which compute capability to compile for
when `nvidia-smi` is unavailable (for example `120` for sm_120 / RTX PRO
4500 Blackwell).

Equivalent raw invocation on an NVIDIA host (where `CANDLE_DIR` is the
checkout path):

```sh
docker run -it \
  --gpus all \
  --cap-add=SYS_PTRACE \
  --cap-add=PERFMON \
  --volume "${CANDLE_DIR}:/mnt/workspace" \
  candle-dev
```

On a Mesa host use `--device /dev/dri` instead of `--gpus all`.

## Verification

```sh
# Verify Vulkan device bindings (the host's GPU should be listed):
vulkaninfo --summary

# Verify the CUDA toolkit and (on an NVIDIA host) the GPU:
nvcc --version
nvidia-smi -L

# Verify the debug/profiling tools:
spirv-dis --version
apitrace --version
hyperfine --version
samply --version
vkpeak --help
```

## Running tests

From inside the container (working directory `/mnt/workspace`), the same
checks apply as on the host.

### Vulkan

First, determine which devices the container sees and which are real GPUs.
Never target a `PHYSICAL_DEVICE_TYPE_CPU` device (llvmpipe): it is only a CPU
fallback so the display keeps working when the GPU is unavailable, and
anything that can run there runs faster on candle's own CPU backend.

```sh
vulkaninfo --summary
```

Run the workspace test suite once per **real GPU** device index, selecting
the device with `CANDLE_VULKAN_TEST_GPU` (on a single-GPU host, only the
device 0 run is needed). The clippy, bench, and shader-printf checks do not
depend on the device index:

```sh
cargo clippy --all-targets --features vulkan
CANDLE_VULKAN_TEST_GPU=0 cargo test --features vulkan --workspace --no-fail-fast
CANDLE_VULKAN_TEST_GPU=1 cargo test --features vulkan --workspace --no-fail-fast  # second GPU only
cargo bench --features vulkan --profile release -- --test
VK_LAYER_PRINTF_ENABLE=1 VK_LAYER_PRINTF_TO_STDOUT=1 \
    cargo test --features vulkan --test vulkan_integration_tests \
    -- test_vulkan_shader_printf --exact
```

`CANDLE_VULKAN_TEST_GPU` selects the device index; the run script forwards
it from the host, so the suite can also be run without entering the
container:

```sh
CANDLE_VULKAN_TEST_GPU=0 .devops/run-dev.sh -- \
    cargo test --features vulkan --workspace --no-fail-fast
```

### CUDA

CUDA tests require an NVIDIA GPU visible through CDI/nvidia-container-toolkit
(`--gpus all`). Build and test with the `cuda` feature:

```sh
cargo test --features cuda -p candle-core --test tensor_tests zeros_gpu -- --nocapture
```

For examples, select the CUDA backend with `CANDLE_BACKEND=cuda`:

```sh
CANDLE_BACKEND=cuda .devops/run-dev.sh -- \
    cargo run --release --features cuda --example quantized-qwen3 -- --help
```

Notes:

- `CUDA_COMPUTE_CAP` can be passed for builds where `nvidia-smi` is not
  available (for example `CUDA_COMPUTE_CAP=120` for sm_120 on RTX PRO 4500
  Blackwell).
- CUDA builds and Vulkan builds share the mounted `target/` directory; cargo
  keeps separate fingerprints for different feature sets.
- The image sets `CUDARC_CUDA_VERSION=13040` (see Image contents above).
- On the arch NVIDIA host inside this container, the Vulkan workspace test
  suite deadlocked when run with the default parallel test threads (inside
  the proprietary driver's device destruction); running it with
  `-- --test-threads=1` passes. Mesa/R9700 hosts pass with default threads.

## Notes

- The `target/` directory is shared with the host through the mount. The
  first build inside the container may recompile the workspace (different
  toolchain path/glibc), later runs are incremental. The Slang toolchain
  built by the `shader-slang-dev` build dependency is also stored under
  `target/`, so a build that already ran on the host (or in the container)
  is reused and the compiler is not rebuilt.
- The Mesa ICD drivers in the image cover AMD and Intel GPUs (and
  llvmpipe). On a host with an NVIDIA GPU the run script uses `--gpus all`
  (CDI / nvidia-container-toolkit) instead of `--device /dev/dri`; the
  toolkit injects the host's NVIDIA driver libraries, CUDA driver API
  (`libcuda.so`), and the NVIDIA Vulkan ICD
  (`/etc/vulkan/icd.d/nvidia_icd.json`). `MESA_VK_DEVICE_SELECT` (for
  example `10de:2c31` on an RTX PRO 4500 Blackwell host) puts the NVIDIA
  card first, ahead of the llvmpipe fallback.
- `flamegraph` on Linux drives the host `perf` tool, which is
  kernel-version-specific and is not installed in the image. To use it,
  mount or install a `perf` binary matching the host kernel (the granted
  `PERFMON` capability then lets it sample). `samply` is the recommended
  profiler inside the container because it is self-contained.
- `apitrace`'s GUI front-end (`qapitrace`) is installed but needs a display
  (X11 forwarding) to open; the `apitrace` CLI works headless.
- Large model runs (e.g. the quantized examples) should be checked against
  any other GPU load on the host.
