#!/usr/bin/env bash
set -euo pipefail

proxy_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export MINICPM_PROXY_CONFIG="${MINICPM_PROXY_CONFIG:-$proxy_dir/config.yaml}"
exec uv run --project "$proxy_dir" --locked --no-dev minicpm-paddlex-proxy
