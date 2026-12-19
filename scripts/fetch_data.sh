#!/usr/bin/env bash
# Download and verify the NLR GenAI workload power profiles dataset (submission 312, v2).
set -euo pipefail
URL="https://data.nlr.gov/system/files/312/1775845072-dataset.zip"
SHA256="dcad6de800fb565d850b163902e2eddae48aabd1ed1c7336f9a1cdaf3012f137"
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw/nlr_312_v2"

mkdir -p "$DEST"
[ -f "$DEST/dataset.zip" ] || curl -fSL -o "$DEST/dataset.zip" "$URL"
echo "$SHA256  $DEST/dataset.zip" | shasum -a 256 -c -
# The archive ships its own .git directory; skip it to avoid a nested repository.
unzip -q -o "$DEST/dataset.zip" -d "$DEST/extracted" -x '.git/*'
echo "Extracted to $DEST/extracted"
