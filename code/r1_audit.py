"""r1_audit.py -- PREREG_R1 metrics from the dumps written by r1_export.py.

Per run and view: tau_b = linear quantile, at 1 - b, of frame-max scores on the commissioning half of
the negatives of the UPRIGHT (identity) dump; recall at that fixed tau; per-view tau (same rule on the
view's own commissioning negatives) and recall at it; test-half FAR at the fixed tau.
Per architecture: arm-vs-base contrasts E1 (fixed tau), E2 (per-view tau), E4 = (E1 - E2)/E1, as
differences of seed means, with seed SDs. Decision rule (PREREG): fire_nano, last.pt, c4 vs base:
E2 < E1 at each of rot90, rot180, rot270.

    python r1_audit.py --ckpt last            (dumps from ~/Norqobil/results/r1/dumps)
    python r1_audit.py --dumps DIR --map 'tag=arch_arm_sN,...'   (testing on other dumps)
"""
import argparse, glob, json, os, re
import numpy as np

B0 = 0.1375
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.1375, 0.20]
ORDER = ["identity", "hflip", "vflip", "rot90", "rot180", "rot270"]

def fmax(d):
    o, c = d["det_offset"], d["det_conf"]
    return np.array([c[o[i]:o[i + 1]].max() if o[i + 1] > o[i] else 0.0 for i in range(len(o) - 1)])

def recall(d, tau): return float((d["det_conf"][d["det_matched"]] >= tau).sum()) / len(d["gt_cls"])

def per_run(files):
    """files: {view: path}. Returns {budget: {view: (rec_fixed, rec_view, far_fixed, tau_fixed, tau_view)}}"""
    di = np.load(files["identity"]); neg = ~di["is_positive"]; test = di["in_test_half"][neg]; comm = ~test
    mi = fmax(di)[neg]; out = {}
    cache = {v: (np.load(p)) for v, p in files.items()}
    fm = {v: fmax(d)[~d["is_positive"]] for v, d in cache.items()}
    for v, d in cache.items():
        if not (np.array_equal(d["is_positive"], di["is_positive"]) and np.array_equal(d["in_test_half"], di["in_test_half"])):
            raise RuntimeError("view %s does not share the identity cohort/split" % v)
    for b in BUDGETS:
        tau = float(np.quantile(mi[comm], 1 - b)); row = {}
        for v, d in cache.items():
            tv = float(np.quantile(fm[v][comm], 1 - b))
            row[v] = (recall(d, tau), recall(d, tv), float((fm[v][test] >= tau).mean()), tau, tv)
        out[b] = row
    return out

def _prep(files):
    """per-frame arrays for the bootstrap: negatives' frame-max, comm mask, matched confs + frame index"""
    out = {}
    for v, pth in files.items():
        d = np.load(pth); neg = ~d["is_positive"]; pos_idx = np.where(d["is_positive"])[0]
        o, go = d["det_offset"], d["gt_offset"]
        frame_of_det = np.repeat(np.arange(len(o) - 1), np.diff(o))
        posmap = -np.ones(len(o) - 1, int); posmap[pos_idx] = np.arange(len(pos_idx))
        m = d["det_matched"]
        out[v] = dict(fm=fmax(d)[neg], comm=~d["in_test_half"][neg], mconf=d["det_conf"][m],
                      mframe=posmap[frame_of_det[m]], ngt=np.diff(go)[pos_idx].astype(float))
    return out

def bootstrap(res_files, groups, b=0.1375, B=1000, seed=20261204):
    """Paired hierarchical bootstrap: positive frames, commissioning negatives and seeds within each arm
    are resampled; the same frame weights are applied to every run and view in a replicate."""
    rng = np.random.default_rng(seed)
    pre = {r: _prep(f) for r, f in res_files.items()}
    any_r = next(iter(pre)); npos = len(pre[any_r]["identity"]["ngt"]); ncomm = int(pre[any_r]["identity"]["comm"].sum())
    out = {}
    combos = [(a, arm) for a in sorted({k[0] for k in groups}) for arm in ("c4", "rand")
              if (a, arm) in groups and (a, "base") in groups]
    reps = {}
    for _ in range(B):
        wp = rng.multinomial(npos, np.full(npos, 1.0 / npos)).astype(float)
        cidx = rng.integers(0, ncomm, ncomm)
        cache = {}
        def rec(run, v, tau):
            P = pre[run][v]; return float((wp[P["mframe"]] * (P["mconf"] >= tau)).sum() / (wp * P["ngt"]).sum())
        def taus(run, v):
            if (run, v) not in cache:
                P = pre[run][v]; cache[(run, v)] = float(np.quantile(P["fm"][P["comm"]][cidx], 1 - b))
            return cache[(run, v)]
        for arch, arm in combos:
            ra = [groups[(arch, arm)][i] for i in rng.integers(0, len(groups[(arch, arm)]), len(groups[(arch, arm)]))]
            rb = [groups[(arch, "base")][i] for i in rng.integers(0, len(groups[(arch, "base")]), len(groups[(arch, "base")]))]
            views = set.intersection(*[set(pre[r]) for r in groups[(arch, arm)] + groups[(arch, "base")]])
            for v in views:
                e1 = np.mean([rec(r, v, taus(r, "identity")) for r in ra]) - np.mean([rec(r, v, taus(r, "identity")) for r in rb])
                e2 = np.mean([rec(r, v, taus(r, v)) for r in ra]) - np.mean([rec(r, v, taus(r, v)) for r in rb])
                reps.setdefault((arch, arm, v), []).append((e1, e2))
    for k, xs in reps.items():
        x = np.array(xs); e4 = (x[:, 0] - x[:, 1]) / np.where(np.abs(x[:, 0]) > 1e-9, x[:, 0], np.nan)
        q = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
        out["%s/%s/%s" % k] = dict(E1_ci=q(x[:, 0]), E2_ci=q(x[:, 1]), E4_ci=q(e4), E1_minus_E2_ci=q(x[:, 0] - x[:, 1]),
                                   p_E2_lt_E1=float((x[:, 1] < x[:, 0]).mean()), B=B)
    return out

def view_key(v):
    if v in ORDER: return (0, ORDER.index(v))
    m = re.match(r"deg(m?)(\d+)", v)
    if m: return (1, (-1 if m.group(1) else 1) * int(m.group(2)))
    return (2, v)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default=os.path.expanduser("~/Norqobil/results/r1/dumps"))
    ap.add_argument("--ckpt", default="last"); ap.add_argument("--map", default="")
    ap.add_argument("--out", default=""); ap.add_argument("--boot", type=int, default=0,
                    help="bootstrap replicates at b0 (0 = off)")
    a = ap.parse_args()
    runs = {}
    if a.map:      # tag=arch_arm_sN pairs, dumps named preds_<tag>_<view>.npz (round-1 layout)
        for pair in a.map.split(","):
            tag, name = pair.split("=")
            for p in glob.glob(os.path.join(a.dumps, "preds_%s_*.npz" % tag)):
                v = os.path.basename(p)[len("preds_%s_" % tag):-4]
                if "provenance" not in v and "_" not in v.replace("degm", "deg"): runs.setdefault(name, {})[v] = p
    else:
        for p in glob.glob(os.path.join(a.dumps, "preds_*__%s_*.npz" % a.ckpt)):
            b = os.path.basename(p)[6:-4]; run, rest = b.split("__"); v = rest[len(a.ckpt) + 1:]
            if not v.endswith(".tmp"): runs.setdefault(run, {})[v] = p
    res = {}
    for run, files in sorted(runs.items()):
        if "identity" not in files: print("skip", run, "(no identity dump)"); continue
        res[run] = per_run(files)
    groups = {}
    for run in res:
        m = re.match(r"(.+)_(base|c4|rand)_s(\d+)$", run)
        if m: groups.setdefault((m.group(1), m.group(2)), []).append(run)
    lines, summary = [], {"ckpt": a.ckpt, "budgets": BUDGETS, "groups": {k[0] + "/" + k[1]: v for k, v in groups.items()}}
    def arm_stats(arch, arm, b, v, i):
        xs = [res[r][b][v][i] for r in groups.get((arch, arm), []) if v in res[r][b]]
        return np.array(xs)
    for b in BUDGETS:
        lines.append("\n===== budget b = %.4f =====" % b)
        for (arch, arm), rs in sorted(groups.items()):
            far = arm_stats(arch, arm, b, "identity", 2)
            lines.append("%-10s %-5s n=%d  upright recall %.3f+-%.3f  test FAR %.3f" % (arch, arm, len(rs),
                         arm_stats(arch, arm, b, "identity", 0).mean(), arm_stats(arch, arm, b, "identity", 0).std(ddof=1) if len(rs) > 1 else 0, far.mean()))
        for arch in sorted({k[0] for k in groups}):
            if (arch, "base") not in groups: continue
            for arm in ("c4", "rand"):
                if (arch, arm) not in groups: continue
                views = sorted({v for r in groups[(arch, arm)] for v in res[r][b]}, key=view_key)
                lines.append("-- %s: %s minus base (seed means; n=%d vs %d)" % (arch, arm, len(groups[(arch, arm)]), len(groups[(arch, "base")])))
                for v in views:
                    s1, s0 = arm_stats(arch, arm, b, v, 0), arm_stats(arch, "base", b, v, 0)
                    t1, t0 = arm_stats(arch, arm, b, v, 1), arm_stats(arch, "base", b, v, 1)
                    if not len(s1) or not len(s0): continue
                    e1, e2 = s1.mean() - s0.mean(), t1.mean() - t0.mean()
                    se1 = np.sqrt(s1.var(ddof=1) / len(s1) + s0.var(ddof=1) / len(s0)) if min(len(s1), len(s0)) > 1 else float("nan")
                    se2 = np.sqrt(t1.var(ddof=1) / len(t1) + t0.var(ddof=1) / len(t0)) if min(len(t1), len(t0)) > 1 else float("nan")
                    f1, f0 = arm_stats(arch, arm, b, v, 2).mean(), arm_stats(arch, "base", b, v, 2).mean()
                    e4 = (e1 - e2) / e1 if abs(e1) > 1e-9 else float("nan")
                    lines.append("   %-8s E1=%+.3f(se %.3f) E2=%+.3f(se %.3f) E4=%.2f | recall fixed %.3f vs %.3f | FAR@fixed %.3f vs %.3f"
                                 % (v, e1, se1, e2, se2, e4, s1.mean(), s0.mean(), f1, f0))
                    summary.setdefault("contrasts", []).append(dict(budget=b, arch=arch, arm=arm, view=v, E1=e1, E2=e2, E4=e4,
                        se_E1=se1, se_E2=se2, recall_fixed_arm=s1.mean(), recall_fixed_base=s0.mean(),
                        recall_view_arm=t1.mean(), recall_view_base=t0.mean(), far_fixed_arm=f1, far_fixed_base=f0))
    dec = []
    for c in summary.get("contrasts", []):
        if c["budget"] == B0 and c["arch"] == "fire_nano" and c["arm"] == "c4" and c["view"] in ("rot90", "rot180", "rot270"):
            dec.append((c["view"], c["E2"] < c["E1"]))
    verdict = ("REPLICATES" if len(dec) == 3 and all(ok for _, ok in dec) else
               "DOES NOT REPLICATE" if len(dec) == 3 else "INCOMPLETE (%d of 3 rotations available)" % len(dec))
    summary["decision_rule"] = {"rule": "fire_nano last.pt c4 vs base: E2 < E1 at 90, 180 and 270 (b0=0.1375)",
                                "per_rotation": dict(dec), "verdict": verdict}
    if a.boot:
        bs = bootstrap({r: runs[r] for r in res}, groups, B0, a.boot); summary["bootstrap_b0"] = bs
        lines.append("\n===== paired hierarchical bootstrap (frames + seeds), b0, B=%d =====" % a.boot)
        for k in sorted(bs, key=lambda k: (k.split("/")[0], k.split("/")[1], view_key(k.split("/")[2]))):
            x = bs[k]
            lines.append("%-28s E1 [%+.3f,%+.3f]  E2 [%+.3f,%+.3f]  E1-E2 [%+.3f,%+.3f]  E4 [%.2f,%.2f]  P(E2<E1)=%.3f"
                         % (k, *x["E1_ci"], *x["E2_ci"], *x["E1_minus_E2_ci"], *x["E4_ci"], x["p_E2_lt_E1"]))
    summary["per_run"] = {r: {str(b): v for b, v in d.items()} for r, d in res.items()}
    lines.append("\nDECISION RULE: %s  %s" % (verdict, dict(dec)))
    txt = "\n".join(lines); print(txt)
    out = a.out or os.path.join(os.path.dirname(a.dumps.rstrip("/")), "r1_audit_%s" % a.ckpt)
    open(out + ".txt", "w").write(txt + "\n"); json.dump(summary, open(out + ".json", "w"), indent=1, default=float)
    print("\nwrote %s.txt / .json" % out)

if __name__ == "__main__":
    main()
