#!/usr/bin/env bash
set -euo pipefail
OUT=/gemini/code/CURE-MU-ICASSP2027/hf_cache/Qwen2-VL-2B-Instruct
BASE=https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct/resolve/master/
mkdir -p "$OUT"
files=(config.json generation_config.json merges.txt model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json)
for f in "${files[@]}"; do
  echo "DOWNLOAD $f" | tee -a "$OUT/download.log"
  curl -L --fail --retry 5 --retry-delay 5 --connect-timeout 30 --max-time 0 --continue-at - -o "$OUT/$f" "$BASE$f?Revision=master" 2>&1 | tee -a "$OUT/download.log"
done
echo "DOWNLOAD_COMPLETE" | tee -a "$OUT/download.log"
