"""cropctl_eval.py -- Amendment 8 crop control on THIS PC: fold-1 checkpoints on D-Fire test, views
identity + cdeg(+-15, +-30, +-45) (rotated, centre-cropped to the largest inscribed rectangle, no zero fill).
    conda activate fire
    python r1_kit\\cropctl_eval.py
"""
import glob, os, subprocess, sys, time
FE = "<ROOT>"; KIT = FE + "/r1_kit"; OUT = FE + "/results/cropctl"; RUNS = FE + "/runs/r1_server"
ENV = dict(os.environ, R1_HOME=FE, R1_RUNS=RUNS, R1_DUMPS=OUT + "/dumps", R1_TEST_ROOT=FE + "/data/unified/dfire",
           R1_TEST_SPLIT="test", R1_EXPECT_TEST="4306")
VIEWS = "identity,cdeg15,cdeg30,cdeg45,cdegm15,cdegm30,cdegm45"
runs = sorted(os.path.basename(d) for d in glob.glob(RUNS + "/*") if os.path.exists(d + "/r1_run.json")
              and not os.path.basename(d).startswith("rtdetr"))
os.makedirs(OUT, exist_ok=True)
def run(args, out):
    with open(out, "a", encoding="utf8") as fh:
        return subprocess.run([sys.executable] + args, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode
print(time.strftime("%H:%M:%S"), "runs:", runs, flush=True)
run([KIT + "/r1_export.py", "--runs"] + runs + ["--ckpt", "last", "--views", VIEWS], OUT + "/cropctl.log")
run([KIT + "/r1_audit.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--boot", "1000", "--out", OUT + "/r1_audit_last"], OUT + "/audit.stdout")
run([KIT + "/r1_framelevel.py", "--dumps", OUT + "/dumps", "--ckpt", "last", "--boot", "1000", "--out", OUT + "/r1_framelevel_last"], OUT + "/framelevel.stdout")
print(time.strftime("%H:%M:%S"), "CROPCTL_DONE", flush=True)
