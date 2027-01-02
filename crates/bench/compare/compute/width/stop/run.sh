#!/usr/bin/env bash
# usage: bash run.sh CPU DIRECTORY [--resume "documented interruption"]
# Run from the package directory. Preserve every failed process and its result.
set -euo pipefail
if [[ ! $1 =~ ^[0-9]+$ || -z $2 ]]; then exit 2; fi
cpu=$1
out=$2
meta=$out.meta
sha256sum --check --quiet package.sha256
case $(uname -m) in
  x86_64) host=x86 ;;
  aarch64) host=arm ;;
  *) exit 2 ;;
esac
if [[ $# -eq 2 ]]; then
  mkdir "$out" "$meta"
  cp package.sha256 "$meta/package.sha256"
  printf '%s %s\n' "$host" "$cpu" > "$meta/runner"
else
  [[ $# -eq 4 && $3 == --resume && -n $4 && -d $out && -d $meta ]]
  cmp package.sha256 "$meta/package.sha256"
  printf '%s %s\n' "$host" "$cpu" | cmp - "$meta/runner"
  [[ ! -e $out/$host-blind-b.tsv.gz ]]
  printf '%s\n' "$4" >> "$meta/interruptions"
fi
for panel in blind-a blind-b; do
  stream=$host-$panel.tsv
  file=$stream.gz
  pending=$meta/$panel
  if [[ -e $out/$file ]]; then
    [[ $# -eq 4 ]]
    sha256sum < "$out/$file" | cmp - "$pending/compressed.sha256"
    continue
  fi
  if [[ -d $pending ]]; then
    [[ $# -eq 4 && -s $pending/status ]]
    case $(cat "$pending/status") in
      0) ;; # The process finished. Only storage remains.
      129|130|137|143)
        previous=$(mktemp -d "$meta/$panel.interrupted-XXXXXXXX")
        mv "$pending" "$previous/"
        ;;
      *) echo 'Worker failure precludes replay.' >&2; exit 1 ;;
    esac
  fi
  if [[ ! -d $pending ]]; then
    mkdir "$pending"
    status=0
    { time taskset -c "$cpu" ./stop < "$panel.txt" > "$pending/raw"; } 2> "$pending/run.log" || status=$?
    printf '%s\n' "$status" > "$pending/status"
    cat "$pending/run.log" >&2
    [[ $status -eq 0 ]] || exit "$status"
  fi
  sha256sum < "$pending/raw" > "$pending/raw.sha256"
  gzip -1nc "$pending/raw" > "$pending/compressed"
  sha256sum < "$pending/compressed" > "$pending/compressed.sha256"
  mv "$pending/compressed" "$out/$file"
  unlink "$pending/raw"
  echo "$host $panel complete"
done
