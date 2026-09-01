#!/usr/bin/env bash
set -u
kill -TERM 22319 2>/dev/null || true
sleep 2
echo '==MIRROR_HEAD=='
curl -L --max-time 20 -sS -o /dev/null -w '%{http_code} %{url_effective} %{size_download}\n' 'https://hf-mirror.com/HuggingFaceTB/SmolVLM-500M-Instruct/resolve/main/model.safetensors?download=true' || true
echo '==MODEL_CACHE=='
find /gemini/code/CURE-MU-ICASSP2027/hf_cache -maxdepth 2 -type f -printf '%p %s\n' 2>/dev/null | grep -E '(smol|llava|qwen)' | head -30 || true
