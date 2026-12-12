"""pc_queue.py -- every GPU evaluation that runs on THIS PC, one after another.
    conda activate fire
    python r1_kit\\pc_queue.py
1) fold 2 (f2_eval.py)  2) yolo11s + RT-DETR on D-Fire test (r1x_eval.py)  3) D9 failure-case figures
4) DFS (dfs_eval.py) -- only if data/external/dfs/dfs_manifest.json exists (run dfs_setup.py first).
Each step is restart-safe; finished dumps are skipped.
"""
import os, subprocess, sys, time
FE = "<ROOT>"; KIT = FE + "/r1_kit"
def say(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + m; print(line, flush=True)
    os.makedirs(FE + "/logs", exist_ok=True); open(FE + "/logs/pc_queue.log", "a", encoding="utf8").write(line + "\n")
def step(name, args):
    say("START " + name); rc = subprocess.run([sys.executable] + args).returncode; say("END   %s rc=%d" % (name, rc))
step("fold2", [KIT + "/f2_eval.py"])
if os.path.isdir(FE + "/runs/r1_server"):
    step("r1x yolo11s+rtdetr", [KIT + "/r1x_eval.py", "yolo11s", "rtdetr_l"])
else:
    say("skip r1x: runs/r1_server missing (copy and extract r1_lastpt.tgz)")
if os.path.isdir(FE + "/results/d9_dumps"):
    step("D9", [KIT + "/r1_failcases.py", "--dumps", FE + "/results/d9_dumps",
                "--images", FE + "/data/unified/dfire/images/test", "--out", FE + "/results/text_numbers/D9"])
if os.path.exists(FE + "/data/external/dfs/dfs_manifest.json"):
    step("DFS", [KIT + "/dfs_eval.py"])
else:
    say("skip DFS: run dfs_setup.py after downloading DFS")
say("PC_QUEUE_DONE")
