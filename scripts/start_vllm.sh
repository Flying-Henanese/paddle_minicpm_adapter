#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${MINICPM_PROXY_UPSTREAM_API_KEY:-}" ]]; then
  set -- --api-key "$MINICPM_PROXY_UPSTREAM_API_KEY" "$@"
fi

exec vllm serve openbmb/MiniCPM-OCR-1.0 \
  --served-model-name "${MINICPM_PROXY_UPSTREAM_MODEL:-minicpm-ocr}" \
  --host "${MINICPM_VLLM_HOST:-127.0.0.1}" \
  --port "${MINICPM_VLLM_PORT:-18499}" \
  --max-model-len 40960 \
  --max-num-batched-tokens 40960 \
  --max-num-seqs 32 \
  --limit-mm-per-prompt '{"image":36,"video":0}' \
  --attention-backend FLASH_ATTN \
  --mm-encoder-attn-backend FLASH_ATTN \
  --mm-processor-kwargs '{"downsample_mode":"4x"}' \
  --trust-request-mm-kwargs \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  "$@"
