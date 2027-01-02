#!/usr/bin/env bash
# Fetch the three optional UCI datasets described in protocol.md.
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: bash fetch.sh NEW_DIRECTORY" >&2
  exit 2
fi
mkdir -- "$1"
cd -- "$1"

fetch_input() {
  local path=$1 file=$2 expected=$3
  curl -q --fail --silent --show-error --proto '=https' --retry 2 \
    --max-filesize 120000 --max-time 60 --output "$file.zip" \
    "https://archive.ics.uci.edu/static/public/$path.zip"
  unzip -p "$file.zip" "$file" >"$file.part"
  printf '%s  %s.part\n' "$expected" "$file" | sha256sum --check -
  mv -- "$file.part" "$file"
}

fetch_input 53/iris bezdekIris.data 0fed2a99db77ec533a62dc66894d3ec6df3b58b6a8f3cf4a6b47e4086b7f97dc
fetch_input 109/wine wine.data 6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659
fetch_input 291/airfoil%2Bself%2Bnoise airfoil_self_noise.dat 74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3
