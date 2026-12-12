#!/usr/bin/env bash
# run_r1_queue.sh -- the pre-registered R1 queue, one run after another. Start it inside tmux:
#   tmux new -s r1 'bash ~/Norqobil/r1_kit/run_r1_queue.sh'
# Safe to restart: finished runs are skipped, an interrupted run resumes from last.pt.
source "$HOME/Norqobil/r1_kit/r1_env.sh"
LOG="$R1_HOME/logs/r1_queue.log"; mkdir -p "$R1_HOME/logs"
JOBS=(
  "fire_nano base 0" "fire_nano c4 0" "fire_nano base 1" "fire_nano c4 1" "fire_nano base 2" "fire_nano c4 2"
  "yolo11n base 0"   "yolo11n c4 0"   "yolo11n base 1"   "yolo11n c4 1"   "yolo11n base 2"   "yolo11n c4 2"
  "fire_nano base 3" "fire_nano c4 3" "fire_nano base 4" "fire_nano c4 4"
  "fire_nano rand 0" "fire_nano rand 1" "fire_nano rand 2" "fire_nano rand 3" "fire_nano rand 4"
  "rtdetr_l base 0"  "rtdetr_l c4 0"  "rtdetr_l base 1"  "rtdetr_l c4 1"  "rtdetr_l base 2"  "rtdetr_l c4 2"
)
for j in "${JOBS[@]}"; do
  set -- $j
  echo "$(date '+%F %T') START $1_$2_s$3" | tee -a "$LOG"
  python "$R1_HOME/r1_kit/train_r1.py" --arch "$1" --arm "$2" --seed "$3" \
      > "$R1_HOME/logs/$1_$2_s$3.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') END   $1_$2_s$3 rc=$rc $(tail -n 1 "$R1_HOME/logs/$1_$2_s$3.log")" | tee -a "$LOG"
done
echo "$(date '+%F %T') QUEUE_DONE" | tee -a "$LOG"
