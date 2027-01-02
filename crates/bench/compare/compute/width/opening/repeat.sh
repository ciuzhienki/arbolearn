#!/usr/bin/env bash
# Collect one native test arm from an exported compute-opening tree.
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^(x86|arm|switch)$ || ! $2 =~ ^[0-9]+$ ]]; then
  echo 'Usage: bash repeat.sh x86|arm|switch PINNED_CPU NEW_DIRECTORY' >&2
  exit 2
fi
case "$1/$(uname -m)" in
x86/x86_64) indices=(10000 1000000 2000000 6000000 games) ;;
arm/aarch64) indices=(3000000 4000000 5000000 7000000 matches) ;;
switch/x86_64) ;;
*)
  echo "Unexpected architecture for $1" >&2
  exit 2
  ;;
esac
d=crates/bench/compare/compute/width/opening
taskset -c "$2" true
(cd "$d" && sha256sum --quiet --strict -c source.sha256)
for manifest in inputs games switch; do
  sha256sum --quiet --strict -c "$d/$manifest.sha256"
done
mkdir -- "$3"
out=$(cd -P -- "$3" && pwd)
work=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
rustc -vV >"$out/toolchain.txt"
if [[ $1 == switch ]]; then
  python3 -BS "$d/switch.py" --output "$work/switch"
  taskset -c "$2" "$work/switch" 8000000 6 24 >"$out/switch.tsv"
  exit
fi
python3 -BS "$d/build.py" --work "$work/pair"
taskset -c "$2" "$work/pair/probe" audit "${indices[0]}" 512 1 >"$out/audit.tsv"
taskset -c "$2" "$work/pair/probe" sham "${indices[1]}" 256 24 >"$out/sham.tsv"
taskset -c "$2" "$work/pair/probe" clock "${indices[2]}" 512 24 >"$out/clock.tsv"
bash "$d/games.sh" "$work/pair"
taskset -c "$2" "$work/pair/matches" "${indices[3]}" 6 24 >"$out/${indices[4]}.tsv"
