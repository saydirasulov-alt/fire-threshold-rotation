#!/usr/bin/env bash
# run_r1_post.sh -- server: cross-fit (E3) and upright tables (D8) on the fold-1 dumps, after r1xeval.
#   tmux new -d -s r1post 'bash ~/Norqobil/r1_kit/run_r1_post.sh'
source "$HOME/Norqobil/r1_kit/r1_env.sh"; K="$R1_HOME/r1_kit"; D="$R1_HOME/results/r1"
while tmux has-session -t r1xeval 2>/dev/null; do sleep 120; done
python "$K/r1_crossfit.py" --dumps "$D/dumps" --ckpt last > "$D/crossfit.stdout" 2>&1
python "$K/r1_tables.py" --dumps "$D/dumps" --ckpt last > "$D/tables.stdout" 2>&1
for c in epoch060 epoch100; do python "$K/r1_tables.py" --dumps "$D/dumps" --ckpt $c > "$D/tables_$c.stdout" 2>&1; done
echo "$(date '+%F %T') R1_POST_DONE" >> "$R1_HOME/logs/r1_post.log"
