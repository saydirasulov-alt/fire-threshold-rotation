"""r1_framelevel.py -- PREREG_R1 Amendment 6 (secondary / exploratory): frame-level alarm analysis.

Per run and view, with tau = linear quantile at 1 - b of commissioning-half negative frame-max scores
(fixed = upright tau, recommissioned = the view's own tau):
  alarm hit      share of fire frames with frame-max >= tau (primary frame metric)
  localised hit  share of fire frames with >= 1 GT-matched detection >= tau (secondary)
  FAR            share of test-half negatives with frame-max >= tau
E1 (fixed), E2 (recommissioned): arm minus base seed means; reported quantity E1 - E2 with a paired
hierarchical bootstrap (fire frames, commissioning negatives, seeds; b0). E4 only where the E1 interval
excludes 0. AUROC: frame-max (0 if no detection), fire vs all fire-free frames, mid-rank ties, with a
bootstrap interval (frames and seeds). Decision rule (Amendment 6): c4 vs base, fire_nano, b0, alarm hit:
the interval of E1 - E2 lies above 0 at 90, 180 and 270.
    python r1_framelevel.py --dumps DIR --ckpt last --boot 1000
"""
import argparse, glob, json, os, re
import numpy as np
B0 = 0.1375; BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.1375, 0.20]
ORDER = ["identity", "hflip", "vflip", "rot90", "rot180", "rot270"]
METRICS = ("alarm", "local")

def vkey(v):
    if v in ORDER: return (0, ORDER.index(v))
    m = re.match(r"deg(m?)(\d+)", v); return (1, (-1 if m.group(1) else 1) * int(m.group(2))) if m else (2, v)

def prep(p):
    d = np.load(p); o = d["det_offset"]; c = d["det_conf"]; mt = d["det_matched"]; n = len(o) - 1
    fm = np.zeros(n); fmm = np.zeros(n)                      # frame max; frame max over GT-matched dets
    for i in range(n):
        a, b = o[i], o[i + 1]
        if b > a:
            fm[i] = c[a:b].max(); mm = c[a:b][mt[a:b]]
            if len(mm): fmm[i] = mm.max()
    pos = d["is_positive"]; test = d["in_test_half"]
    return dict(fm=fm, fmm=fmm, pos=pos, comm=~pos & ~test, test=~pos & test, off=o, conf=c)

def midrank_auroc(a, b):
    x = np.concatenate([a, b]); o = np.argsort(x, kind="mergesort"); xs = x[o]; r = np.empty(len(x))
    starts = np.r_[0, np.nonzero(np.diff(xs))[0] + 1]; ends = np.r_[starts[1:], len(xs)]
    for s, e in zip(starts, ends): r[o[s:e]] = (s + e - 1) / 2.0 + 1
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dumps", required=True); ap.add_argument("--ckpt", default="last")
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--out", default=""); a = ap.parse_args()
    files = {}
    for p in glob.glob(os.path.join(a.dumps, "preds_*__%s_*.npz" % a.ckpt)):
        b = os.path.basename(p)[6:-4]; run, rest = b.split("__"); v = rest[len(a.ckpt) + 1:]
        if not v.endswith(".tmp"): files.setdefault(run, {})[v] = p
    groups = {}
    for r in files:
        m = re.match(r"(.+)_(base|c4|rand)_s(\d+)$", r)
        if m and "identity" in files[r]: groups.setdefault((m.group(1), m.group(2)), []).append(r)
    for k in groups: groups[k].sort()
    P = {r: {v: prep(p) for v, p in files[r].items()} for rs in groups.values() for r in rs}
    any_r = next(iter(P)); I0 = P[any_r]["identity"]
    fire_all = np.where(I0["pos"])[0]; comm_all = np.where(I0["comm"])[0]; free_all = np.where(~I0["pos"])[0]
    def stat(r, v, b, fi=None, ci=None):
        """(alarm fixed, alarm own, local fixed, local own, FAR fixed)"""
        I, V = P[r]["identity"], P[r][v]; fi = fire_all if fi is None else fi; ci = comm_all if ci is None else ci
        tf = np.quantile(I["fm"][ci], 1 - b); to = np.quantile(V["fm"][ci], 1 - b)
        return ((V["fm"][fi] >= tf).mean(), (V["fm"][fi] >= to).mean(), (V["fmm"][fi] >= tf).mean(),
                (V["fmm"][fi] >= to).mean(), (V["fm"][V["test"]] >= tf).mean())
    L = ["FRAME-LEVEL ALARM ANALYSIS (Amendment 6, secondary/exploratory), ckpt=%s" % a.ckpt]
    res = {"ckpt": a.ckpt, "budgets": BUDGETS, "groups": {"%s/%s" % k: v for k, v in groups.items()},
           "point": [], "bootstrap_b0": {}, "auroc": {}, "per_run": {}}
    pairs = [(arch, arm) for arch in sorted({k[0] for k in groups}) for arm in ("c4", "rand")
             if (arch, arm) in groups and (arch, "base") in groups]
    views_of = {k: sorted(set.intersection(*[set(P[r]) for r in groups[k] + groups[(k[0], "base")]]), key=vkey) for k in pairs}
    # bootstrap at b0 (all views): E1, E2 for both metrics
    B = {}
    rng = np.random.default_rng(20261209)
    for _ in range(a.boot):
        fi = rng.choice(fire_all, len(fire_all)); ci = rng.choice(comm_all, len(comm_all))
        for k in pairs:
            A_ = [groups[k][i] for i in rng.integers(0, len(groups[k]), len(groups[k]))]
            B_ = [groups[(k[0], "base")][i] for i in rng.integers(0, len(groups[(k[0], "base")]), len(groups[(k[0], "base")]))]
            for v in views_of[k]:
                sa = np.mean([stat(r, v, B0, fi, ci) for r in A_], 0); sb = np.mean([stat(r, v, B0, fi, ci) for r in B_], 0)
                d = sa - sb
                B.setdefault(k + (v,), []).append((d[0], d[1], d[2], d[3]))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    for key, xs in B.items():
        x = np.array(xs); out = {}
        for mi, met in enumerate(METRICS):
            e1, e2 = x[:, 2 * mi], x[:, 2 * mi + 1]
            out[met] = dict(E1=ci(e1), E2=ci(e2), E1mE2=ci(e1 - e2), p_E2_lt_E1=float((e2 < e1).mean()),
                            E4=ci((e1 - e2) / e1) if ci(e1)[0] > 0 else None)
        res["bootstrap_b0"]["%s/%s/%s" % key] = out
    # point estimates, all budgets
    for b in BUDGETS:
        L.append("\n===== budget b = %.4f =====" % b)
        for (arch, arm), rs in sorted(groups.items()):
            s = np.array([stat(r, "identity", b) for r in rs])
            L.append("%-10s %-5s n=%d  upright alarm hit %.3f+-%.3f  localised hit %.3f  test FAR %.3f"
                     % (arch, arm, len(rs), s[:, 0].mean(), s[:, 0].std(ddof=1) if len(rs) > 1 else 0, s[:, 2].mean(), s[:, 4].mean()))
        for k in pairs:
            L.append("-- %s: %s minus base (seed means; n=%d vs %d)" % (k[0], k[1], len(groups[k]), len(groups[(k[0], "base")])))
            for v in views_of[k]:
                sa = np.array([stat(r, v, b) for r in groups[k]]); sb = np.array([stat(r, v, b) for r in groups[(k[0], "base")]])
                d = sa.mean(0) - sb.mean(0)
                row = dict(budget=b, arch=k[0], arm=k[1], view=v, alarm_E1=d[0], alarm_E2=d[1], local_E1=d[2], local_E2=d[3],
                           alarm_fixed_arm=sa[:, 0].mean(), alarm_fixed_base=sb[:, 0].mean(), far_fixed_arm=sa[:, 4].mean(), far_fixed_base=sb[:, 4].mean())
                txt = "   %-8s ALARM E1=%+.3f E2=%+.3f E1-E2=%+.3f" % (v, d[0], d[1], d[0] - d[1])
                bs = res["bootstrap_b0"].get("%s/%s/%s" % (k[0], k[1], v)) if b == B0 else None
                if bs:
                    x = bs["alarm"]; txt += " [%+.3f,%+.3f] E4=%s" % (*x["E1mE2"], "%.2f [%.2f,%.2f]" % ((d[0] - d[1]) / d[0], *x["E4"]) if x["E4"] else "n/a (E1 CI spans 0)")
                    row["alarm_E1mE2_ci"] = x["E1mE2"]; row["alarm_E4_ci"] = x["E4"]
                txt += " | LOCAL E1=%+.3f E2=%+.3f E1-E2=%+.3f" % (d[2], d[3], d[2] - d[3])
                if bs: txt += " [%+.3f,%+.3f]" % tuple(bs["local"]["E1mE2"]); row["local_E1mE2_ci"] = bs["local"]["E1mE2"]
                txt += " | alarm fixed %.3f vs %.3f | FAR@fixed %.3f vs %.3f" % (sa[:, 0].mean(), sb[:, 0].mean(), sa[:, 4].mean(), sb[:, 4].mean())
                L.append(txt); res["point"].append(row)
    # per run descriptors and AUROC with bootstrap
    L.append("\n===== per run (b0, upright): tau | median frame-max fire / fire-free | detections >= tau per fire frame =====")
    for (arch, arm), rs in sorted(groups.items()):
        for r in rs:
            I = P[r]["identity"]; tau = float(np.quantile(I["fm"][I["comm"]], 1 - B0))
            npf = [(I["conf"][I["off"][i]:I["off"][i + 1]] >= tau).sum() for i in fire_all]
            res["per_run"][r] = dict(tau=tau, med_fire=float(np.median(I["fm"][I["pos"]])), med_free=float(np.median(I["fm"][~I["pos"]])), dets_per_fire_frame=float(np.mean(npf)))
            L.append("%-20s tau %.3f | %.3f / %.3f | %.2f" % (r, tau, res["per_run"][r]["med_fire"], res["per_run"][r]["med_free"], np.mean(npf)))
    L.append("\n===== frame-level AUROC (frame-max, 0 if no detection, mid-rank ties), seed mean [95%% bootstrap, B=%d] =====" % a.boot)
    for (arch, arm), rs in sorted(groups.items()):
        vs = sorted(set.intersection(*[set(P[r]) for r in rs]), key=vkey); cells = []
        for v in vs:
            pt = np.mean([midrank_auroc(P[r][v]["fm"][fire_all], P[r][v]["fm"][free_all]) for r in rs]); bs = []
            for _ in range(min(a.boot, 300)):
                fi = rng.choice(fire_all, len(fire_all)); fr = rng.choice(free_all, len(free_all)); rr = [rs[i] for i in rng.integers(0, len(rs), len(rs))]
                bs.append(np.mean([midrank_auroc(P[r][v]["fm"][fi], P[r][v]["fm"][fr]) for r in rr]))
            res["auroc"]["%s/%s/%s" % (arch, arm, v)] = dict(mean=float(pt), ci=ci(bs)); cells.append("%s %.3f [%.3f,%.3f]" % (v, pt, *ci(bs)))
        L.append("%-10s %-5s n=%d | %s" % (arch, arm, len(rs), " | ".join(cells)))
    dec = {}
    for v in ("rot90", "rot180", "rot270"):
        x = res["bootstrap_b0"].get("fire_nano/c4/%s" % v)
        if x: dec[v] = bool(x["alarm"]["E1mE2"][0] > 0)
    verdict = ("HOLDS" if len(dec) == 3 and all(dec.values()) else "DOES NOT HOLD" if len(dec) == 3 else "INCOMPLETE")
    res["decision_rule"] = dict(rule="fire_nano c4 vs base, b0, alarm hit: bootstrap CI of E1-E2 above 0 at 90/180/270", per_rotation=dec, verdict=verdict)
    L.append("\nFRAME-LEVEL DECISION RULE (Amendment 6): %s  %s" % (verdict, dec))
    txt = "\n".join(L); print(txt)
    out = a.out or os.path.join(os.path.dirname(a.dumps.rstrip("/")), "r1_framelevel_%s" % a.ckpt)
    open(out + ".txt", "w").write(txt + "\n"); json.dump(res, open(out + ".json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
