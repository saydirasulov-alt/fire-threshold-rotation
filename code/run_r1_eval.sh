#!/usr/bin/env bash
# run_r1_eval.sh -- dumps + audit for the finished R1 runs. Start inside tmux:
#   tmux new -d -s r1eval 'bash ~/Norqobil/r1_kit/run_r1_eval.sh'
# Safe to restart: finished dumps are skipped.
source "$HOME/Norqobil/r1_kit/r1_env.sh"
K="$R1_HOME/r1_kit"; LOG="$R1_HOME/logs/r1_eval.log"; mkdir -p "$R1_HOME/logs" "$R1_HOME/results/r1" "$R1_HOME/results/parity"
say(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
FN_MAIN="fire_nano_base_s0 fire_nano_c4_s0 fire_nano_base_s1 fire_nano_c4_s1 fire_nano_base_s2 fire_nano_c4_s2 fire_nano_base_s3 fire_nano_c4_s3 fire_nano_base_s4 fire_nano_c4_s4"
OTHER="yolo11n_base_s0 yolo11n_c4_s0 yolo11n_base_s1 yolo11n_c4_s1 yolo11n_base_s2 yolo11n_c4_s2 fire_nano_rand_s0 fire_nano_rand_s1 fire_nano_rand_s2 fire_nano_rand_s3 fire_nano_rand_s4"
# 0) audits that need no new data: run consistency, then exporter parity on the two round-1 models
say "STEP0 run check: $(python "$K/r1_check_runs.py" > "$R1_HOME/results/r1/check_runs.txt" 2>&1; tail -n 1 "$R1_HOME/results/r1/check_runs.txt")"
if [ -f "$R1_HOME/runs/parity/parity_base_s0/weights/best.pt" ]; then
  R1_RUNS="$R1_HOME/runs/parity" R1_DUMPS="$R1_HOME/results/parity/dumps" \
    python "$K/r1_export.py" --runs parity_base_s0 parity_c4_s0 --ckpt best --no-angles >> "$LOG" 2>&1
  python "$K/r1_audit.py" --dumps "$R1_HOME/results/parity/dumps" --ckpt best > "$R1_HOME/results/parity/parity.txt" 2>&1
  say "STEP0 parity written to results/parity/parity.txt"
fi
# 1) decision-rule runs first: fire_nano base/c4, last.pt, C4 views only (fast)
say "STEP1 fire_nano last.pt C4 views"
python "$K/r1_export.py" --runs $FN_MAIN --ckpt last --no-angles >> "$LOG" 2>&1
python "$K/r1_audit.py" --ckpt last > "$R1_HOME/results/r1/audit_step1.txt" 2>&1
say "STEP1 done: $(grep 'DECISION RULE' $R1_HOME/results/r1/audit_step1.txt)"
# 2) arbitrary angles for the same runs, then the other arms and yolo11n with all views
say "STEP2 angles + yolo11n + rand"
python "$K/r1_export.py" --runs $FN_MAIN $OTHER --ckpt last >> "$LOG" 2>&1
# 3) convergence: epoch060 and epoch100, C4 views only, fire_nano base/c4
say "STEP3 epoch060/epoch100"
python "$K/r1_export.py" --runs $FN_MAIN --ckpt epoch060 --no-angles >> "$LOG" 2>&1
python "$K/r1_export.py" --runs $FN_MAIN --ckpt epoch100 --no-angles >> "$LOG" 2>&1
# 4) rotation TTA comparator (upright input, pooled over C4), fire_nano base seeds
say "STEP4 TTA"
python "$K/r1_export.py" --runs fire_nano_base_s0 fire_nano_base_s1 fire_nano_base_s2 --ckpt last --no-angles --tta >> "$LOG" 2>&1
python "$K/r1_audit.py" --ckpt last --boot 1000 > /dev/null 2>&1
for c in epoch060 epoch100; do python "$K/r1_audit.py" --ckpt $c > /dev/null 2>&1; done
say "EVAL_DONE $(grep 'DECISION RULE' $R1_HOME/results/r1/r1_audit_last.txt)"
