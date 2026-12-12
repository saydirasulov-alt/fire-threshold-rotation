"""r1x_eval.py -- D-Fire-test dumps + audit, on THIS PC, for fold-1 runs trained on the server
(yolo11s, rtdetr_l) whose run folders were copied to <ROOT>/runs/r1_server.

    conda activate fire
    python r1_kit\\r1x_eval.py            (runs every complete run found there; safe to restart)
"""
import glob, json, os, subprocess, sys, time
FE = "<ROOT>"; KIT = FE + "/r1_kit"; RUNS = FE + "/runs/r1_server"; OUT = FE + "/results/r1x"
ENV = dict(os.environ, R1_HOME=FE, R1_RUNS=RUNS, R1_DUMPS=OUT + "/dumps",
           R1_TEST_ROOT=FE + "/data/unified/dfire", R1_TEST_SPLIT="test", R1_EXPECT_TEST="4306")
os.makedirs(OUT, exist_ok=True)
ONLY = sys.argv[1:]          # optional run-name prefixes, e.g. rtdetr_l
def say(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + m
    print(line, flush=True); open(OUT + "/r1x_eval.log", "a", encoding="utf8").write(line + "\n")
def run(args, out=None):
    with open(out or (OUT + "/r1x_eval.log"), "a", encoding="utf8") as fh:
        return subprocess.run([sys.executable] + args, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
runs = []
for d in sorted(glob.glob(RUNS + "/*")):
    j = d + "/r1_run.json"
    if not os.path.exists(j) or not os.path.exists(d + "/weights/last.pt"): continue
    n = os.path.basename(d)
    if ONLY and not any(n.startswith(x) for x in ONLY): continue
    runs.append(n)
say("runs: %s" % runs)
pairs = {}
for r in runs: pairs.setdefault(r.rsplit("_", 2)[0] + "_" + r.rsplit("_", 1)[1], []).append(r)
say("STEP1 last.pt C4 views")
run([KIT + "/r1_export.py", "--runs"] + runs + ["--ckpt", "last", "--no-angles"])
run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/audit_step1"], OUT + "/audit_step1.stdout")
say("STEP2 arbitrary angles")
run([KIT + "/r1_export.py", "--runs"] + runs + ["--ckpt", "last"])
run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--boot", "1000", "--out", OUT + "/r1_audit_last"], OUT + "/audit_last.stdout")
run([KIT + "/r1_crossfit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/r1_crossfit_last"], OUT + "/crossfit.stdout")
run([KIT + "/r1_tables.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/D8_upright_last"], OUT + "/tables.stdout")
run([KIT + "/r1_framelevel.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--boot", "1000", "--out", OUT + "/r1_framelevel_last"], OUT + "/framelevel.stdout")
say("R1X_EVAL_DONE")
