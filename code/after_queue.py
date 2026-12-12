"""after_queue.py -- waits until pc_queue.py has finished, then runs the crop control (Amendment 8).
Start it in a SECOND PowerShell window while pc_queue.py is still running:
    conda activate fire
    python r1_kit\\after_queue.py
It checks logs/pc_queue.log every 5 minutes for PC_QUEUE_DONE, then runs cropctl_eval.py
(fold-1 checkpoints except RT-DETR, 7 views; about 4-5 hours). Log: logs/after_queue.log
"""
import os, subprocess, sys, time
FE = "<ROOT>"; KIT = FE + "/r1_kit"; QLOG = FE + "/logs/pc_queue.log"
def say(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + m; print(line, flush=True)
    open(FE + "/logs/after_queue.log", "a", encoding="utf8").write(line + "\n")
say("waiting for PC_QUEUE_DONE in " + QLOG)
while not (os.path.exists(QLOG) and "PC_QUEUE_DONE" in open(QLOG, encoding="utf8").read()):
    time.sleep(300)
say("pc_queue finished -> START cropctl")
rc = subprocess.run([sys.executable, KIT + "/cropctl_eval.py"]).returncode
say("END cropctl rc=%d" % rc)
say("AFTER_QUEUE_DONE")
