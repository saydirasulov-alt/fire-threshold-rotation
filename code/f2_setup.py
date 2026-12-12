"""f2_setup.py -- fold 2 (Pyro-SDIS held out), run on THIS PC from C:\\Users\\user\\fire-edge:

    conda activate fire
    python r1_kit\\f2_setup.py

1. Builds the fold-2 pool (PREREG_R1 Amendment 4): every non-Pyro-SDIS entry of train_fairbase.txt /
   val_fairbase.txt (FASDD, FLAME 2) plus the D-Fire train split, 95/5 train/val with
   numpy default_rng(20261204). Pyro-SDIS is excluded from training and validation entirely.
2. Runs make_r1_split.py (same de-duplication rule as fold 1) against the evaluation set,
   Pyro-SDIS val (4099 frames), writing data/lists/f2_*.
3. Runs train_r1.py --verify-only with the fold-2 settings.
"""
import os, subprocess, sys
import numpy as np
FE = "<ROOT>"; U = FE + "/data/unified"; KIT = FE + "/r1_kit"
RAW = FE + "/data/f2_raw"; os.makedirs(RAW, exist_ok=True)
ENV = dict(os.environ, R1_HOME=FE, R1_DATA=FE + "/data", R1_LIST_TAG="f2",
           R1_EVAL_DIR=U + "/wildfire_smoke/images/val", R1_EXPECT_EVAL="4099", R1_EXPECT_TEST="4099",
           R1_RUNS=FE + "/runs/f2")

def norm(p): return p.strip().replace("\\", "/")
pool = {"train": [], "val": []}
for split, name in (("train", "train_fairbase.txt"), ("val", "val_fairbase.txt")):
    for l in open(U + "/" + name, encoding="utf8"):
        p = norm(l)
        if p and "/wildfire_smoke/" not in p: pool[split].append(p)
dtr = sorted(U + "/dfire/images/train/" + f for f in os.listdir(U + "/dfire/images/train"))
perm = np.random.default_rng(20261204).permutation(len(dtr)); nval = int(round(0.05 * len(dtr)))
pool["val"] += [dtr[i] for i in sorted(perm[:nval])]; pool["train"] += [dtr[i] for i in sorted(perm[nval:])]
for split in pool:
    open(RAW + "/%s.txt" % split, "w", newline="\n").write("\n".join(pool[split]) + "\n")
print("fold-2 pool: train %d, val %d (D-Fire train %d -> %d/%d); Pyro-SDIS excluded"
      % (len(pool["train"]), len(pool["val"]), len(dtr), len(dtr) - nval, nval), flush=True)

import ultralytics, albumentations, torch
print("versions: ultralytics %s, albumentations %s, torch %s, cuda %s, gpu %s"
      % (ultralytics.__version__, albumentations.__version__, torch.__version__, torch.version.cuda,
         torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"), flush=True)
if ultralytics.__version__ != "8.4.83" or albumentations.__version__ != "2.0.8":
    sys.exit("ABORT: version pins differ from PREREG (ultralytics 8.4.83, albumentations 2.0.8)")

r = subprocess.run([sys.executable, KIT + "/make_r1_split.py", "--data", FE + "/data", "--tag", "f2",
                    "--train-list", RAW + "/train.txt", "--val-list", RAW + "/val.txt",
                    "--test-dir", U + "/wildfire_smoke/images/val", "--workers", "8"], env=ENV)
if r.returncode: sys.exit("ABORT: split failed")
r = subprocess.run([sys.executable, KIT + "/train_r1.py", "--verify-only"], env=ENV)
print("F2_SETUP_DONE" if r.returncode == 0 else "ABORT: verify failed")
