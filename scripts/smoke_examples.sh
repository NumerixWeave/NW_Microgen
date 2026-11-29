#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/outputs/smoke}"
mkdir -p "$OUT"
for cfg in "$ROOT"/examples/*.yaml; do
  name="$(basename "$cfg" .yaml)"
  uv run nw-microgen validate "$cfg"
  uv run nw-microgen generate "$cfg" --output-dir "$OUT/$name"
done
