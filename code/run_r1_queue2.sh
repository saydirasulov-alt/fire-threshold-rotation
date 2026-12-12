#!/usr/bin/env bash
# run_r1_queue2.sh -- second training queue. Reads its jobs from jobs2.txt AFRESH before every run, so
# jobs can be appended while it runs (one "arch arm seed" per line; '#' comments allowed).
# Waits for the evaluation queue (tmux session r1eval) to finish before using the GPU.
#   tmux new -d -s r1q2 'bash ~/Norqobil/r1_kit/run_r1_queue2.sh'
source "$HOME/Norqobil/r1_kit/r1_env.sh"
K="$R1_HOME/r1_kit"; LOG="$R1_HOME/logs/r1_queue2.log"; JOBS="$K/jobs2.txt"
say(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
while tmux has-session -t r1eval 2>/dev/null; do sleep 300; done
say "evaluation queue finished; starting queue2"
while true; do
  next=""
  while read -r arch arm seed _; do
    [ -z "$arch" ] && continue; case "$arch" in \#*) continue;; esac
    d="$R1_HOME/runs/r1/${arch}_${arm}_s${seed}"
    [ -f "$d/r1_run.json" ] && continue          # finished
    [ -f "$d/.failed" ] && continue              # failed once; not retried automatically
    next="$arch $arm $seed"; break
  done < "$JOBS"
  [ -z "$next" ] && { say "QUEUE2_DONE"; break; }
  set -- $next; n="${1}_${2}_s${3}"
  say "START $n"
  python "$K/train_r1.py" --arch "$1" --arm "$2" --seed "$3" > "$R1_HOME/logs/$n.log" 2>&1; rc=$?
  if [ $rc -ne 0 ]; then mkdir -p "$R1_HOME/runs/r1/$n"; touch "$R1_HOME/runs/r1/$n/.failed"; fi
  say "END   $n rc=$rc $(tail -n 1 "$R1_HOME/logs/$n.log" | cut -c1-200)"
done
