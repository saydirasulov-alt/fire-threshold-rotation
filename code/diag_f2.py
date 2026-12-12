"""diag_f2.py -- fold-2 diagnostic (PREREG_R1 Amendment 9, diagnostic only; not part of any decision rule).

Question: is the near-chance fold-2 result on Pyro-SDIS val (frame AUROC ~0.5) a domain shift, or a
pipeline / training error? Two checks, criteria fixed here BEFORE the numbers are seen:

  A  evaluation pipeline: FOLD-1 fire_nano models (trained WITH Pyro-SDIS train) scored on Pyro-SDIS
     val through the same r1_export path. Same cameras as Pyro train, so this is in-domain and NOT
     leak-free -> used only as a pipeline check, never as a result.
       PASS if seed-mean upright AUROC >= 0.75.
  B  fold-2 training health: FOLD-2 fire_nano models scored on D-Fire test. D-Fire test was never used
     in fold 2. Fold-2 training contains the D-Fire TRAIN split un-deduplicated against D-Fire test, so
     every test frame that the fold-1 manifest flagged (exact or near copy in the shared sources) is
     dropped: the 'clean' subset is the leak-free number; 'all frames' is printed for reference only.
       PASS if clean seed-mean upright AUROC >= fold-1 reference - 0.05
       (fold-1 on D-Fire test, results/server_r1/r1_framelevel_last.txt: base 0.874, c4 0.855).
       FAIL (training error suspected) if it is < 0.75.

Interpretation fixed in advance:
  A pass, B pass  -> pipeline and fold-2 training are sound; fold 2 is reported in full as
                     non-informative because of domain shift (detector at chance on the held-out corpus).
  A fail, B pass  -> Pyro-SDIS val is hard for this detector even in-domain at 640 px (median GT box area
                     0.13 % of the frame); fold 2 still non-informative, reason stated as such.
  B fail          -> fold-2 training/list error; fold 2 is rerun after the cause is found.

Run on THIS PC (GPU), safe to restart (existing dumps are skipped):
    conda activate fire
    python r1_kit\\diag_f2.py
Writes results/f2_diag/{dumps_A,dumps_B}/, diag_f2.txt, diag_f2.json, diag_f2.log
"""
import glob, json, os, subprocess, sys, time
import numpy as np
FE = "<ROOT>"; KIT = FE + "/r1_kit"; OUT = FE + "/results/f2_diag"
os.makedirs(OUT, exist_ok=True)
B0 = 0.1375; SEEDS = (0, 1, 2)
REF_DFIRE = {"base": 0.874, "c4": 0.855}           # fold-1, D-Fire test, upright, n=5 seeds
JOBS = {
    "A": dict(runs_dir=FE + "/runs/r1_server", test_root=FE + "/data/unified/wildfire_smoke",
              split="val", expect="4099", label="fold-1 models -> Pyro-SDIS val (pipeline check, in-domain)"),
    "B": dict(runs_dir=FE + "/runs/f2", test_root=FE + "/data/unified/dfire",
              split="test", expect="4306", label="fold-2 models -> D-Fire test (training-health check)"),
}

def say(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + m
    print(line, flush=True); open(OUT + "/diag_f2.log", "a", encoding="utf8").write(line + "\n")

def export(key):
    j = JOBS[key]; runs = ["fire_nano_%s_s%d" % (a, s) for a in ("base", "c4") for s in SEEDS]
    env = dict(os.environ, R1_HOME=FE, R1_RUNS=j["runs_dir"], R1_DUMPS=OUT + "/dumps_" + key,
               R1_TEST_ROOT=j["test_root"], R1_TEST_SPLIT=j["split"], R1_EXPECT_TEST=j["expect"])
    say("export %s: %s" % (key, j["label"]))
    with open(OUT + "/diag_f2.log", "a", encoding="utf8") as fh:
        rc = subprocess.run([sys.executable, KIT + "/r1_export.py", "--runs"] + runs +
                            ["--ckpt", "last", "--views", "identity"], env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    if rc: sys.exit("ABORT: export %s failed (see diag_f2.log)" % key)

def midrank_auroc(a, b):
    x = np.concatenate([a, b]); o = np.argsort(x, kind="mergesort"); xs = x[o]; r = np.empty(len(x))
    st = np.r_[0, np.nonzero(np.diff(xs))[0] + 1]; en = np.r_[st[1:], len(xs)]
    for s, e in zip(st, en): r[o[s:e]] = (s + e - 1) / 2.0 + 1
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))

def leaky_dfire_frames():
    m = json.load(open(FE + "/results/server_r1/r1_split_manifest.json", encoding="utf8"))
    s = set()
    for e in m["removed"]:
        t = e.get("test"); t = t if isinstance(t, list) else ([t] if t else [])
        for p in t: s.add(os.path.splitext(os.path.basename(p.replace("\\", "/")))[0])
    return s

def score(path, keep=None):
    d = np.load(path); o = d["det_offset"]; c = d["det_conf"]; mt = d["det_matched"]; go = d["gt_offset"]
    n = len(o) - 1; fm = np.zeros(n)
    for i in range(n):
        if o[i + 1] > o[i]: fm[i] = c[o[i]:o[i + 1]].max()
    pos = d["is_positive"]; th = d["in_test_half"]
    k = np.ones(n, bool) if keep is None else np.array([f in keep for f in d["frame_id"]])
    comm = ~pos & ~th & k; neg = ~pos & k; fire = pos & k
    tau = float(np.quantile(fm[comm], 1 - B0))
    hit = float((fm[fire] >= tau).mean()); far = float((fm[~pos & th & k] >= tau).mean())
    fidx = np.where(fire)[0]
    n_gt = int(sum(go[i + 1] - go[i] for i in fidx))
    n_tp = int(sum(((c[o[i]:o[i + 1]] >= tau) & mt[o[i]:o[i + 1]]).sum() for i in fidx))
    return dict(auroc=midrank_auroc(fm[fire], fm[neg]), tau=tau, alarm_hit=hit, test_far=far,
                inst_recall=n_tp / max(n_gt, 1), n_fire=int(fire.sum()), n_neg=int(neg.sum()),
                med_fm_fire=float(np.median(fm[fire])), med_fm_neg=float(np.median(fm[neg])))

def summarize(key, keep=None, tag=""):
    rows = {}; lines = []
    for arm in ("base", "c4"):
        rs = [score(OUT + "/dumps_%s/preds_fire_nano_%s_s%d__last_identity.npz" % (key, arm, s), keep)
              for s in SEEDS]
        rows[arm] = rs
        mean = {m: float(np.mean([r[m] for r in rs])) for m in rs[0] if m not in ("n_fire", "n_neg")}
        rows[arm + "_mean"] = mean
        lines.append("  %s%-4s n=%d | AUROC %.3f (seeds %s) | alarm hit %.3f | inst recall %.3f | test FAR %.3f "
                     "| median frame-max fire/neg %.3f/%.3f | frames fire %d neg %d"
                     % (tag, arm, len(rs), mean["auroc"], " ".join("%.3f" % r["auroc"] for r in rs),
                        mean["alarm_hit"], mean["inst_recall"], mean["test_far"], mean["med_fm_fire"],
                        mean["med_fm_neg"], rs[0]["n_fire"], rs[0]["n_neg"]))
    return rows, lines

def main():
    for k in ("A", "B"): export(k)
    res = {}; txt = ["fold-2 diagnostic (Amendment 9; diagnostic only), budget b0 = %.4f, ckpt last, view identity" % B0, ""]
    res["A"], la = summarize("A")
    txt += ["A  " + JOBS["A"]["label"]] + la
    a_pass = res["A"]["base_mean"]["auroc"] >= 0.75 and res["A"]["c4_mean"]["auroc"] >= 0.75
    txt.append("  -> check A %s (criterion: seed-mean AUROC >= 0.75 for both arms)" % ("PASS" if a_pass else "FAIL"))
    leak = leaky_dfire_frames()
    ids = set(np.load(OUT + "/dumps_B/preds_fire_nano_base_s0__last_identity.npz")["frame_id"].tolist())
    clean = ids - leak
    res["B_all"], lb_all = summarize("B", None, "all   ")
    res["B_clean"], lb = summarize("B", clean, "clean ")
    txt += ["", "B  " + JOBS["B"]["label"],
            "  D-Fire test frames %d; dropped as possible copies of fold-2 training frames %d; clean %d"
            % (len(ids), len(ids & leak), len(clean))] + lb_all + lb
    bc = {arm: res["B_clean"][arm + "_mean"]["auroc"] for arm in ("base", "c4")}
    b_pass = all(bc[a] >= REF_DFIRE[a] - 0.05 for a in bc); b_fail = any(bc[a] < 0.75 for a in bc)
    txt.append("  fold-1 reference on D-Fire test (upright AUROC): base %.3f, c4 %.3f" % (REF_DFIRE["base"], REF_DFIRE["c4"]))
    for arm in ("base", "c4"):        # same clean subset, fold-1 seed 0 (round-trip dumps kept for D9)
        p = FE + "/results/d9_dumps/preds_fire_nano_%s_s0__last_identity.npz" % arm
        if os.path.exists(p):
            r = score(p, clean); res.setdefault("ref_fold1_s0_clean", {})[arm] = r
            txt.append("  fold-1 seed 0 on the same clean subset: %s AUROC %.3f" % (arm, r["auroc"]))
    txt.append("  -> check B %s (PASS: clean AUROC >= reference - 0.05; FAIL: < 0.75)"
               % ("PASS" if b_pass else ("FAIL" if b_fail else "INCONCLUSIVE (between thresholds)")))
    if b_fail: verdict = "fold-2 training/list error suspected: find the cause, rerun fold 2"
    elif b_pass and a_pass: verdict = "pipeline and fold-2 training sound: fold 2 reported in full as non-informative (domain shift)"
    elif b_pass: verdict = "fold-2 training sound; Pyro-SDIS val hard even in-domain: fold 2 non-informative (stated as such)"
    else: verdict = "inconclusive: report both numbers, discuss before writing"
    txt += ["", "VERDICT: " + verdict]
    res.update(check_A=a_pass, check_B=("PASS" if b_pass else "FAIL" if b_fail else "INCONCLUSIVE"), verdict=verdict,
               n_dfire_dropped=len(ids & leak))
    open(OUT + "/diag_f2.txt", "w", encoding="utf8").write("\n".join(txt) + "\n")
    json.dump(res, open(OUT + "/diag_f2.json", "w"), indent=1)
    print("\n".join(txt)); say("DIAG_F2_DONE")

if __name__ == "__main__":
    main()
