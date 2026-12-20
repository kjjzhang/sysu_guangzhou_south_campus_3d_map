#!/usr/bin/env bash
# Populate web/vendor/ with the three.js r170 files the viewer imports.
#
# web/vendor/ is gitignored, so run this once after cloning:
#   bash scripts/fetch_vendor.sh
#
# Primary CDN is jsDelivr. If it is unreachable, swap BASE to the unpkg mirror
# (same files, same layout):
#   BASE="https://unpkg.com/three@0.170.0"
set -euo pipefail

cd "$(dirname "$0")/.."

BASE="https://cdn.jsdelivr.net/npm/three@0.170.0"
mkdir -p web/vendor/addons/controls web/vendor/addons/loaders web/vendor/addons/utils

curl -fsSL "$BASE/build/three.module.js" \
  -o web/vendor/three.module.js
curl -fsSL "$BASE/examples/jsm/controls/OrbitControls.js" \
  -o web/vendor/addons/controls/OrbitControls.js
curl -fsSL "$BASE/examples/jsm/loaders/GLTFLoader.js" \
  -o web/vendor/addons/loaders/GLTFLoader.js
curl -fsSL "$BASE/examples/jsm/utils/BufferGeometryUtils.js" \
  -o web/vendor/addons/utils/BufferGeometryUtils.js

echo "web/vendor/ populated."
