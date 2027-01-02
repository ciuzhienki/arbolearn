#!/usr/bin/env bash
# Run either the two selection panels or both final panels.
set -euo pipefail
case "${1:-}" in
tune) panels=(dev validation) ;;
final) panels=(blind-a blind-b) ;;
*) exit 2 ;;
esac

sha256sum --check "$1.sha256"
for panel in "${panels[@]}"; do
  pids=()
  for worker in 0 1; do
    file="$panel-$worker"
    if [[ -e "$file.gz" ]]; then
      sha256sum --check "$file.sum"
      continue
    fi
    (
      ./controls <"$file.in" | gzip -n -1 >"$file.part.$$"
      gzip -t "$file.part.$$"
      mv "$file.part.$$" "$file.gz"
      sha256sum "$file.gz" >"$file.sum"
    ) &
    pids+=("$!")
  done
  ok=0
  for pid in "${pids[@]}"; do
    wait "$pid" || ok=1
  done
  ((ok == 0)) || exit 1
done
files=()
for panel in "${panels[@]}"; do
  files+=("$panel-0.gz" "$panel-1.gz")
done
sha256sum "${files[@]}" >"$1.results"
tar cf "$1.tar" "$1.results" "${files[@]}"
sha256sum "$1.tar"
