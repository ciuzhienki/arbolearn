#!/usr/bin/env bash
# Launch a study in the active pinned Python environment.
# usage: bash runtime.sh DIRECTORY COMMAND [ARG...]
set -euo pipefail
if (($# < 2)); then
  echo 'usage: bash runtime.sh DIRECTORY COMMAND [ARG...]' >&2
  exit 2
fi
mkdir "$1"
aliases=$(cd "$1" && pwd)
shift
nv=$(python -c 'import nvidia; print(next(iter(nvidia.__path__)))')
libs=$(python -c 'import pathlib,sys; print(":".join(str(p) for p in sorted(pathlib.Path(sys.argv[1]).glob("*/lib"))))' "$nv")
for library in libcublas libcublasLt; do
  file=$nv/cublas/lib/$library.so.12
  test -f "$file"
  ln -s "$file" "$aliases/$library.so"
  sha256sum "$file"
done
export LD_LIBRARY_PATH="$aliases:$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_PATH="$nv/cuda_nvcc"
test -f "$CUDA_PATH/nvvm/libdevice/libdevice.10.bc"
unset CARGO_BUILD_JOBS CARGO_PROFILE_RELEASE_CODEGEN_UNITS CUDARC_CUDA_VERSION XLA_FLAGS RUSTFLAGS CARGO_TARGET_DIR
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c 'import jax; assert jax.default_backend()=="gpu" and len(jax.devices())==1; print(jax.devices())'
exec "$@"
