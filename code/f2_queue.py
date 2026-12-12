"""f2_queue.py -- fold-2 training queue on THIS PC (fire_nano base/c4, seeds 0-2, 150 epochs).

    conda activate fire
    python r1_kit\\f2_queue.py          (leave the window open; safe to restart, finished runs are skipped)
"""
import os, subprocess, sys, time
FE = "<ROOT>"; U = FE + "/data/unified"; KIT = FE + "/r1_kit"
RUNS = FE + "/runs/f2"; LOGS = FE + "/logs"; os.makedirs(LOGS, exist_ok=True)
ENV = dict(os.environ, R1_HOME=FE, R1_DATA=FE + "/data", R1_LIST_TAG="f2",
           R1_EVAL_DIR=U + "/wildfire_smoke/images/val", R1_EXPECT_EVAL="4099", R1_RUNS=RUNS)
JOBS = [("fire_nano", arm, s) for s in (0, 1, 2) for arm in ("base", "c4")]
def say(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True); open(LOGS + "/f2_queue.log", "a", encoding="utf8").write(line + "\n")
for arch, arm, s in JOBS:
    n = "%s_%s_s%d" % (arch, arm, s); d = RUNS + "/" + n
    if os.path.exists(d + "/r1_run.json") or os.path.exists(d + "/.failed"):
        say("skip " + n); continue
    say("START " + n)
    with open(LOGS + "/f2_%s.log" % n, "w", encoding="utf8") as fh:
        rc = subprocess.run([sys.executable, KIT + "/train_r1.py", "--arch", arch, "--arm", arm, "--seed", str(s)],
                            env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc:
        os.makedirs(d, exist_ok=True); open(d + "/.failed", "w").close()
    say("END   %s rc=%d" % (n, rc))
say("F2_QUEUE_DONE")
