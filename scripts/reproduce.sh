#!/usr/bin/env bash
# Rebuild results/ from the two public repositories, pinned to the commits the
# committed tables were produced from. Needs network access for the clones.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK="${WORK:-.cache/repos}"
mkdir -p "$WORK" results

while read -r spec sha; do
  name="${spec#*/}"
  [ -d "$WORK/$name" ] || git clone --quiet "https://github.com/$spec" "$WORK/$name"
  git -C "$WORK/$name" checkout --quiet "$sha"
  pqa mine --repo "$WORK/$name" --out "$WORK/$name.csv"
  pqa evaluate --data "$WORK/$name.csv" --name "$name" --report "results/$name.md" > /dev/null
done <<'PINS'
psf/requests 3c7baaa05ab4aa49cc819ce3a819d260de19c157
pallets/flask 49943b5a94413a530761350f04e896f76e8d620e
PINS
echo "done: results/requests.md results/flask.md"
