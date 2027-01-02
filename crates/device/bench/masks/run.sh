#!/usr/bin/env bash
# One isolated CPU, one paired binary per variant. Keep the raw files outside the checkout.
set -euo pipefail
cpu=${1:?provide a logical CPU index}
out=${2:?provide a new output directory}
case ${3-} in
"") variants=(97 98 99) ;;
--live | --check) variants=(live) ;;
*)
  echo "expected --live or --check" >&2
  exit 2
  ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
root=$here/../../../..
mkdir "$out"
cd "$out"
mkdir src
cp -R "$root"/src/{game,rng,utility}{,.rs} src/
cp "$root"/src/_testing/{othello,tictactoe}.rs "$here"/{control,probe}.rs src/
for variant in "${variants[@]}"; do
  if [[ $variant == live ]]; then
    cp "$root/crates/device/src/kernel/prior.rs" src/candidate.rs
    if [[ ${3-} == --check ]]; then
      taskset -c "$cpu" rustc --edition=2024 src/probe.rs -o probe
      exec taskset -c "$cpu" ./probe --check
    fi
  else
    patch -s -F0 -o - src/control.rs <"$here/$variant.patch" >src/candidate.rs
  fi
  {
    date -u
    rustc --version
    uname -m
    echo "cpu=$cpu"
    sha256sum src/{control,candidate,probe,othello,tictactoe,rng}.rs
    taskset -c "$cpu" rustc --edition=2024 -C opt-level=3 -C codegen-units=1 src/probe.rs -o "probe$variant"
    sha256sum "probe$variant"
    taskset -c "$cpu" "./probe$variant" >"blocks$variant.csv"
    date -u
  } 2>&1 | tee "run$variant.log"
done
