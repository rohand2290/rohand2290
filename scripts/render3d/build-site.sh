#!/usr/bin/env bash
# Builds the interactive page into OUTDIR: the renderer compiled to WebAssembly, its JS glue,
# the page, the graph data and the still images (shown if the browser has no WebGPU/WebGL2).
#
# usage: scripts/render3d/build-site.sh ASSETS_DIR OUTDIR
# needs: rustup target wasm32-unknown-unknown, and wasm-bindgen-cli at the version in Cargo.lock
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
assets="$(cd "$1" && pwd)"
out="$2"
mkdir -p "$out"
cargo build --release --locked --lib --target wasm32-unknown-unknown --manifest-path "$here/Cargo.toml"
wasm-bindgen --target web --no-typescript --out-dir "$out" "$here/target/wasm32-unknown-unknown/release/render3d.wasm"
cp "$here/web/index.html" "$out/"
cp "$assets/code-graph-3d.json" "$out/graph.json"
cp "$assets"/code-graph-3d-still-*.svg "$out/"
echo "site built in $out"
