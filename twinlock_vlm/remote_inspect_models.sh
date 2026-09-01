#!/usr/bin/env bash
set -u
echo '==DOWNLOAD_PROCESS=='
ps aux | grep -E 'remote_download_smolvlm|snapshot_download' | grep -v grep || true
echo '==CACHE_ENTRIES=='
find /gemini/code/CURE-MU-ICASSP2027/hf_cache -maxdepth 3 -type l -o -type f 2>/dev/null | head -100
echo '==LLAVA_TARGET=='
readlink -f /gemini/code/CURE-MU-ICASSP2027/hf_cache/models--llava--llava-1.5-7b-hf || true
du -sh /gemini/code/CURE-MU-ICASSP2027/hf_cache/models--llava--llava-1.5-7b-hf 2>/dev/null || true
