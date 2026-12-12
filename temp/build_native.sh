#!/usr/bin/env bash
# Rebuild the patched AdaServe engine using this checkout's prepared dependencies.
# The working root/build binary is never overwritten by this helper.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
MODE=${1:---check}
case "$MODE" in
  --check|--configure|--build) ;;
  -h|--help)
    printf '%s\n' 'Usage: bash temp/build_native.sh [--check|--configure|--build]' \
      'Default: check prepared local dependencies. --configure runs CMake only.' \
      '--build compiles into temp/build/native; root/build remains unchanged.' \
      'Overrides: ADASERVE_BUILD_DIR, ADASERVE_JOBS, CUDA_HOME, CUDNN_ROOT.'
    exit 0 ;;
  *) printf 'Unknown mode: %s\n' "$MODE" >&2; exit 2 ;;
esac
PYTHON="$ROOT/.venv/bin/python"
THIRD_PARTY="$ROOT/.runtime/third-party"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export CUDACXX="$CUDA_HOME/bin/nvcc"
export CARGO_HOME="$ROOT/.runtime/cargo"
export RUSTUP_HOME="$ROOT/.runtime/rustup"
export PATH="$ROOT/.venv/bin:$CARGO_HOME/bin:$CUDA_HOME/bin:$PATH"
export CMAKE_BUILD_PARALLEL_LEVEL=${ADASERVE_JOBS:-4}
export CARGO_BUILD_JOBS="$CMAKE_BUILD_PARALLEL_LEVEL"
# All crates are cached in the prepared runtime; make accidental fetching explicit.
export CARGO_NET_OFFLINE=${CARGO_NET_OFFLINE:-true}
BUILD_DIR=${ADASERVE_BUILD_DIR:-"$ROOT/temp/build/native"}
case "$BUILD_DIR" in /*) ;; *) BUILD_DIR="$ROOT/$BUILD_DIR" ;; esac
CUDNN_ROOT=${CUDNN_ROOT:-$("$PYTHON" -c 'from pathlib import Path; import nvidia.cudnn; print(Path(next(iter(nvidia.cudnn.__path__))).resolve())')}
NCCL_ROOT="$ROOT/.runtime/native-deps/nvidia/nccl"
RAFT_INSTALL="$ROOT/deps/raft/cpp/build/install"
export LD_LIBRARY_PATH="$NCCL_ROOT/lib:$CUDNN_ROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

require_file() { test -f "$1" || { printf 'Missing prepared dependency: %s\nSee temp/BUILD.md.\n' "$1" >&2; exit 1; }; }
require_dir() { test -d "$1" || { printf 'Missing prepared directory: %s\nSee temp/BUILD.md.\n' "$1" >&2; exit 1; }; }
for executable in "$PYTHON" "$ROOT/.venv/bin/cmake" "$CUDACXX" "$CARGO_HOME/bin/rustc" "$CARGO_HOME/bin/cargo"; do
  test -x "$executable" || { printf 'Missing executable: %s\n' "$executable" >&2; exit 1; }
done
for relative in deps/legion/CMakeLists.txt deps/json/single_include/nlohmann/json.hpp deps/optional/include/tl/optional.hpp deps/variant/include/mpark/variant.hpp deps/tokenizers-cpp/CMakeLists.txt deps/tokenizers-cpp/sentencepiece/CMakeLists.txt deps/flashinfer/include/flashinfer/attention/prefill.cuh temp/Cargo.lock; do
  require_file "$ROOT/$relative"
done
require_file "$NCCL_ROOT/include/nccl.h"
require_file "$NCCL_ROOT/lib/libnccl.so.2"
require_file "$CUDNN_ROOT/include/cudnn.h"
require_file "$CUDNN_ROOT/lib/libcudnn.so.8"
require_file "$RAFT_INSTALL/lib/cmake/raft/raft-config.cmake"
require_dir "$RAFT_INSTALL/include/rapids/libcudacxx"
for name in rapids-cmake CCCL cuco rmm cutlass fmt spdlog nvtx3; do require_dir "$THIRD_PARTY/$name"; done
require_file "$THIRD_PARTY/CPM_0.40.0.cmake"
# Rust 1.82 requires the preserved lock (unicode-segmentation 1.12.0).
if test -f "$ROOT/deps/tokenizers-cpp/rust/Cargo.lock"; then
  cmp -s "$ROOT/temp/Cargo.lock" "$ROOT/deps/tokenizers-cpp/rust/Cargo.lock" || {
    printf 'Tokenizer Cargo.lock differs from temp/Cargo.lock; inspect it before rebuilding.\n' >&2; exit 1;
  }
fi
rustc --version
cargo --version
cmake --version | head -n 1
"$CUDACXX" --version | tail -n 2
printf 'Dependencies ready. Source: %s\nBuild directory: %s\n' "$ROOT" "$BUILD_DIR"
if [ "$MODE" = --check ]; then exit 0; fi

# Refuse the relocated legacy build cache. Its binary remains the known-good default.
"$PYTHON" - "$BUILD_DIR" "$ROOT/build" <<'PY'
import sys
from pathlib import Path
if Path(sys.argv[1]).resolve() == Path(sys.argv[2]).resolve():
    raise SystemExit('ADASERVE_BUILD_DIR must differ from the preserved root/build directory.')
PY
mkdir -p "$BUILD_DIR"
if [ ! -f "$ROOT/deps/tokenizers-cpp/rust/Cargo.lock" ]; then
  cp "$ROOT/temp/Cargo.lock" "$ROOT/deps/tokenizers-cpp/rust/Cargo.lock"
fi
cmake -S "$ROOT" -B "$BUILD_DIR" -G 'Unix Makefiles' \
  -DBUILD_LEGION_ONLY=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFF_CUDA_ARCH=80 -DCUDA_PATH="$CUDA_HOME" \
  -DCUDNN_INCLUDE_DIR="$CUDNN_ROOT/include" -DCUDNN_LIBRARY="$CUDNN_ROOT/lib/libcudnn.so.8" \
  -DFF_USE_PYTHON=OFF -DFF_USE_NCCL=ON -DFF_USE_PREBUILT_NCCL=OFF \
  -DNCCL_INCLUDE_DIR="$NCCL_ROOT/include" -DNCCL_LIBRARY="$NCCL_ROOT/lib/libnccl.so.2" \
  -DFF_USE_PREBUILT_LEGION=OFF -DFF_USE_EXTERNAL_LEGION=OFF \
  -DFF_BUILD_ALL_EXAMPLES=OFF -DFF_BUILD_ALL_INFERENCE_EXAMPLES=ON -DFF_BUILD_UNIT_TESTS=OFF \
  -DFF_MAX_DIM=5 -DLEGION_MAX_RETURN_SIZE=262144 \
  -DCUDA_USE_STATIC_CUDA_RUNTIME=OFF -DLegion_HIJACK_CUDART=OFF \
  -DCMAKE_INSTALL_PREFIX="$ROOT/.runtime/native-install" \
  2>&1 | tee "$BUILD_DIR/configure.log"
if [ "$MODE" = --configure ]; then
  printf 'CMake configuration completed; no engine compilation was requested.\n'
  exit 0
fi
cmake --build "$BUILD_DIR" --parallel "$CMAKE_BUILD_PARALLEL_LEVEL" --target spec_infer \
  2>&1 | tee "$BUILD_DIR/build.log"
BINARY="$BUILD_DIR/inference/spec_infer/spec_infer"
test -x "$BINARY"
ldd "$BINARY" | tee "$BUILD_DIR/ldd.txt"
if grep -q 'not found' "$BUILD_DIR/ldd.txt"; then exit 1; fi
printf 'Built: %s\nUse ADASERVE_BINARY=%q with temp/run_pipeline.sh to validate this build.\n' "$BINARY" "$BINARY"
