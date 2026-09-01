#!/usr/bin/env bash
set -u
ROOT=/gemini/code/CURE-MU-ICASSP2027
LOG=$ROOT/twinlock_vlm/logs/qwen7b_orchestrator.log
MODEL=$ROOT/hf_cache/Qwen2-VL-7B-Instruct
mkdir -p "$(dirname "$LOG")"
echo "[$(date)] orchestrator started" >> "$LOG"
while pgrep -f 'modelscope download.*Qwen2-VL-7B-Instruct' >/dev/null 2>&1; do
  du -sh "$MODEL" 2>/dev/null >> "$LOG" || true
  sleep 60
done
echo "[$(date)] download process ended" >> "$LOG"
if [ ! -f "$MODEL/config.json" ]; then
  echo "[$(date)] MODEL_INCOMPLETE" >> "$LOG"
  exit 2
fi
echo "[$(date)] model files present; launching Qwen7B feasibility run" >> "$LOG"
/root/miniconda3/envs/curemu/bin/python /tmp/e23_qwen2vl_7b_split_lr.py >> "$LOG" 2>&1
echo "[$(date)] QWEN7B_RUN_EXIT=$?" >> "$LOG"
