#!/usr/bin/env bash
set -u
ROOT=/gemini/code/CURE-MU-ICASSP2027
LOG=$ROOT/twinlock_vlm/logs/e26_watchdog.log
REPORT=$ROOT/twinlock_vlm/outputs/e26_qwen2vl_dual_route.json
echo "[$(date)] watchdog started" >> "$LOG"
while pgrep -f 'e26_qwen2vl_dual_route.py' >/dev/null 2>&1; do sleep 60; done
if [ -f "$REPORT" ] && grep -q 'identity_train' "$REPORT"; then
  echo "[$(date)] primary E26 completed" >> "$LOG"
else
  echo "[$(date)] primary E26 incomplete; launching patched adapter-loader" >> "$LOG"
  /root/miniconda3/envs/curemu/bin/python /tmp/e26b_qwen2vl_dual_route.py >> "$LOG" 2>&1
  echo "[$(date)] patched exit=$?" >> "$LOG"
fi
