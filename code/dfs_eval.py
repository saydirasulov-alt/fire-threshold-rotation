"""dfs_eval.py -- Amendment 5: fold-1 checkpoints on the external DFS test set, on THIS PC.
Needs: data/external/dfs (dfs_setup.py) and runs/r1_server/<run>/{weights/last.pt,r1_run.json}.
    conda activate fire
    python r1_kit\\dfs_eval.py
"""
import json, os, subprocess, sys, time, glob
FE = "<ROOT>"; KIT = FE + "/r1_kit"; OUT = FE + "/results/dfs"; RUNS = FE + "/runs/r1_server"
man = json.load(open(FE + "/data/external/dfs/dfs_manifest.json"))["summary"]
ENV = dict(os.environ, R1_HOME=FE, R1_RUNS=RUNS, R1_DUMPS=OUT + "/dumps", R1_TEST_ROOT=FE + "/data/external/dfs",
           R1_TEST_SPLIT="test", R1_EXPECT_TEST=str(man["kept"]))
os.makedirs(OUT, exist_ok=True)
def say(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + m; print(line, flush=True)
    open(OUT + "/dfs_eval.log", "a", encoding="utf8").write(line + "\n")
def run(args, out=None):
    with open(out or OUT + "/dfs_eval.log", "a", encoding="utf8") as fh:
        return subprocess.run([sys.executable] + args, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
runs = sorted(os.path.basename(d) for d in glob.glob(RUNS + "/*") if os.path.exists(d + "/r1_run.json") and os.path.exists(d + "/weights/last.pt"))
say("DFS kept %d (neg %d, pos %d) | runs %s" % (man["kept"], man["kept_negative"], man["kept_positive"], runs))
say("STEP1 C4 views"); run([KIT + "/r1_export.py", "--runs"] + runs + ["--ckpt", "last", "--no-angles"])
run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/audit_step1"], OUT + "/audit_step1.stdout")
say("STEP1 done: " + [l for l in open(OUT + "/audit_step1.txt", encoding="utf8") if "DECISION" in l][0].strip())
say("STEP2 arbitrary angles"); run([KIT + "/r1_export.py", "--runs"] + runs + ["--ckpt", "last"])
say("STEP3 audit+bootstrap, cross-fit, tables")
run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--boot", "1000", "--out", OUT + "/r1_audit_last"], OUT + "/audit_last.stdout")
run([KIT + "/r1_crossfit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/r1_crossfit_last"], OUT + "/crossfit.stdout")
run([KIT + "/r1_tables.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/D8_upright_last"], OUT + "/tables.stdout")
run([KIT + "/r1_framelevel.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--boot", "1000", "--out", OUT + "/r1_framelevel_last"], OUT + "/framelevel.stdout")
say("STEP4 Amendment 10 (confirmatory): orientation-robust commissioning, group C4, all runs")
run([KIT + "/r1_oac.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--out", OUT + "/r1_oac_last"], OUT + "/oac.stdout")
say("STEP5 Amendment 10 secondary: 15-degree group (G24), fire_nano base/c4 s0-s2, 10 extra angles")
extra = ",".join("deg%d" % a for a in (105, 120, 135, 150, 165, 195, 210, 225, 240, 255))
g24 = ["fire_nano_%s_s%d" % (a, s) for a in ("base", "c4") for s in (0, 1, 2) if ("fire_nano_%s_s%d" % (a, s)) in runs]
run([KIT + "/r1_export.py", "--runs"] + g24 + ["--ckpt", "last", "--views", extra])
run([KIT + "/r1_oac.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--group", "g24", "--out", OUT + "/r1_oac_last_g24"], OUT + "/oac_g24.stdout")
say("DFS_EVAL_DONE")
