#!/usr/bin/env bash
# status_r1.sh -- progress of every R1 run:  bash ~/Norqobil/r1_kit/status_r1.sh
for d in "$HOME"/Norqobil/runs/r1/*/; do
  [ -f "$d/results.csv" ] || continue
  n=$(( $(wc -l < "$d/results.csv") - 1 ))
  last=$(tail -n 1 "$d/results.csv" | awk -F, '{for(i=1;i<=NF;i++) if(i==9) printf "%s", $i}')
  echo "$(basename "$d")  epochs=$n/150  last_mAP50-95=$last  $(ls "$d/weights" 2>/dev/null | tr '\n' ' ')"
done
tail -n 4 "$HOME/Norqobil/logs/r1_queue.log" 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
