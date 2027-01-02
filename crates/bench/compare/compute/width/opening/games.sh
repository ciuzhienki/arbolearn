#!/usr/bin/env bash
# Link the match harness to the same two rlibs as the synthetic probe.
set -euo pipefail
here=$(cd -P "$(dirname "$0")" && pwd)
out=$(cd -P "$1" && pwd)
cd "$here"
deps=$(mktemp -d "$out/links.XXXXXXXX")
trap 'rm -f "$deps/libarbolearn-control.rlib" "$deps/libarbolearn-proposal.rlib"; rmdir "$deps"' EXIT
for pair in reference_games:control new_games:proposal; do
  name=${pair%:*}
  input=${pair#*:}
  ln -s "$out/lib$input.rlib" "$deps/libarbolearn-$input.rlib"
  rustc --edition=2024 -C opt-level=3 --crate-name "$name" --crate-type rlib \
    --extern "arbolearn=$out/lib$input.rlib" games.rs -o "$out/lib$name.rlib"
done
rustc --edition=2024 -C opt-level=3 matches.rs \
  --extern "reference_games=$out/libreference_games.rlib" \
  --extern "new_games=$out/libnew_games.rlib" \
  -L "dependency=$deps" \
  -o "$out/matches"
