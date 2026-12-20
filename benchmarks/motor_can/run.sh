#!/bin/sh
set -eu
cd "$(dirname "$0")"
dir=${1:-new-trials}
mkdir "$dir"
# A fresh, short-lived network namespace contains no host devices.
unshare --user --map-root-user --net sh -eu -c '
  ip link add vcanbench type vcan
  ip link set vcanbench up
  for pair in 100-1 250-1 500-1 250-2 500-2 100-2 500-3 100-3 250-3; do
    echo "$pair"
    python3 bench.py virtual "$1/$pair.csv.gz" --hz "${pair%-*}" > "$1/$pair.json"
  done
' sh "$dir"
