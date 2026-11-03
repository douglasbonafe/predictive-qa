#!/usr/bin/env bash
# Rebuild results/ from scratch. Takes about a minute on a laptop.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK="${WORK:-.cache/repos}"
mkdir -p "$WORK" results

for spec in psf/requests pallets/flask; do
  name="${spec#*/}"
  [ -d "$WORK/$name" ] || git clone --quiet "https://github.com/$spec" "$WORK/$name"
  pqa mine --repo "$WORK/$name" --out "$WORK/$name.csv"
  pqa evaluate --data "$WORK/$name.csv" --name "$name" --report "results/$name.md" > /dev/null
done
echo "done: results/requests.md results/flask.md"
