"""f2_eval.py -- fold-2 dumps + audit on THIS PC (Pyro-SDIS val, 4099 frames).

    conda activate fire
    python r1_kit\\f2_eval.py
Order: last.pt C4 views (decision direction) -> audit; then arbitrary angles; then epoch060/100;
final audit with 1000 bootstrap replicates. Safe to restart: finished dumps are skipped.
"""
import os, subprocess, sys, time
FE = "<ROOT>"; KIT = FE + "/r1_kit"; OUT = FE + "/results/f2"
ENV = dict(os.environ, R1_HOME=FE, R1_RUNS=FE + "/runs/f2", R1_DUMPS=OUT + "/dumps",
           R1_TEST_ROOT=FE + "/data/unified/wildfire_smoke", R1_TEST_SPLIT="val", R1_EXPECT_TEST="4099")
RUNS = ["fire_nano_%s_s%d" % (a, s) for s in (0, 1, 2) for a in ("base", "c4")]
os.makedirs(OUT, exist_ok=True)
def say(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + m
    print(line, flush=True); open(OUT + "/f2_eval.log", "a", encoding="utf8").write(line + "\n")
def run(args, out=None):
    with open(out or (OUT + "/f2_eval.log"), "a", encoding="utf8") as fh:
        return subprocess.run([sys.executable] + args, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
say("STEP1 last.pt C4 views")
run([KIT + "/r1_export.py", "--runs"] + RUNS + ["--ckpt", "last", "--no-angles"])
run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/audit_step1"], OUT + "/audit_step1.stdout")
say("STEP1 done: " + [l for l in open(OUT + "/audit_step1.txt", encoding="utf8") if "DECISION" in l][0].strip())
say("STEP2 arbitrary angles")
run([KIT + "/r1_export.py", "--runs"] + RUNS + ["--ckpt", "last"])
say("STEP3 epoch060/epoch100")
for c in ("epoch060", "epoch100"):
    run([KIT + "/r1_export.py", "--runs"] + RUNS + ["--ckpt", c, "--no-angles"])
run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--boot", "1000", "--out", OUT + "/r1_audit_last"], OUT + "/audit_last.stdout")
for c in ("epoch060", "epoch100"):
    run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", c, "--out", OUT + "/r1_audit_" + c], OUT + "/audit_%s.stdout" % c)
run([KIT + "/r1_crossfit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/r1_crossfit_last"], OUT + "/crossfit.stdout")
run([KIT + "/r1_tables.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/D8_upright_last"], OUT + "/tables.stdout")
say("F2_EVAL_DONE")
