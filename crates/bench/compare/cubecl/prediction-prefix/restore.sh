#!/usr/bin/env bash
# Restore only a staged copy of the prediction study's input sources.
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd)
cd "${1:?expected a disposable source directory}"
sources=(burn/src/{_capture{,/predict},_cube,_inference,_network,_parallel,_residual}.rs)
for file in "${sources[@]}"; do
  if [[ ! -f $file || -L $file || $file -ef "$study/../../../../$file" ]]; then
    echo "expected a copied source file: $file" >&2
    exit 1
  fi
done
fingerprint() {
  sha256sum "${sources[@]}" | sha256sum | cut -d' ' -f1
}
if [[ $(fingerprint) == 12abba98a5fe13f258fb919bd587f7060e97da73a89521c6620ff54f46009f79 ]]; then
  # Keep newer learner methods and ScorePolicy outside the archived prediction modules.
  lib=burn/src/lib.rs
  [[ -f $lib && ! -L $lib && ! $lib -ef "$study/../../../../$lib" ]]
  printf '%s  %s\n' 44b339f8bfd7ff3ed9bf9259967a2c672d1731a0255937c3b9802eccfcc08b3a "$lib" | sha256sum --strict --quiet -c -
  python3 -BS - <<'PY'
from pathlib import Path
src = Path("burn/src")
lib, capture, inference, parallel = [src / f"{name}.rs" for name in ("lib", "_capture", "_inference", "_parallel")]
data = parallel.read_text()
step = data[data.index("impl<T: Clone + Send> Partition<T>"):data.index("fn partial<M")]
fit = data[data.index("    // The same transaction"):data.index("    /// Encode on the caller")]
policy = """use _inference::Inference;
#[path = "_inference/policy.rs"]
mod score_policy;
pub use score_policy::ScorePolicy;"""
methods = """mod learner_updates {
    use crate::{_parallel::*, Error};
    use burn::{module::Module, optim::ModuleOptimizer, tensor::Tensor};
"""
lib.write_text(lib.read_text().replace("pub use _inference::ScorePolicy;", policy)
               + methods + step + "impl Devices {\n" + fit + "}\n}\n")
parallel.write_text(data.replace(step, "").replace(fit, ""))
inference.write_text(inference.read_text().replace("mod policy;\npub use policy::ScorePolicy;\n\n", ""))
capture.write_text(capture.read_text().replace("a predictor, search evaluator, or policy", "a search evaluator or policy"))
PY
fi
if [[ $(fingerprint) == a8fd6b4cff6d15f329d161fbbf98b22caa27e9ee485fe6b00692c353a62152ed ]]; then
  printf '%s  %s\n' 1e1a63778ab61c3c00a547c6f38aad56df1cefcd55938262f93c1d4f0b049db6 "$study/restore.patch" | sha256sum --strict --quiet -c -
  patch --batch --forward --fuzz=0 -p1 -i "$study/restore.patch"
fi
if [[ $(fingerprint) != 1b42438919312454952522f5e29bf1fb9bc5c7edeff56752b132190aa33e67d9 ]]; then
  echo 'unrecognized prediction source revision' >&2
  exit 1
fi
