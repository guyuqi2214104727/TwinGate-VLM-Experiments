#!/usr/bin/env bash
set -u
urls=(
  'https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct/resolve/master/config.json'
  'https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct/resolve/master/config.json?Revision=master'
  'https://modelscope.cn/api/v1/models/Qwen/Qwen2-VL-2B-Instruct/repo?Revision=master&FilePath=config.json'
)
for u in "${urls[@]}"; do
  echo "URL $u"
  curl -L -I --max-time 15 -sS "$u" | head -n 5 || true
done
