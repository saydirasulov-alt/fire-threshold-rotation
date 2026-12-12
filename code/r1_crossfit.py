"""r1_crossfit.py -- E3: cross-fitted equal-FAR evaluation on R1 dumps (round-1 analyse_crossfit logic,
re-implemented from the manuscript's Methods text).

Negatives split at random into two halves; per run and view the threshold is the LOWEST observed
negative frame-max score at which the alarm rate on one half does not exceed the target; FAR is measured
on the other half; halves are exchanged. Positives never touch the threshold; recall uses all instances.
Averaged over 500 random splits. Uncertainty: non-overlapping block bootstrap over frames ordered by
file name (blocks of 25, 2000 replicates), models fixed, a fresh random split per replicate.
Two policies: 'view' (threshold fitted on the same view's negatives = equal-FAR, recommissioned) and
'upright' (threshold fitted on upright negatives, applied to the view = fixed commissioning).

    python r1_crossfit.py --dumps DIR --ckpt last [--splits 500 --boot 2000]
"""
import argparse, glob, json, os, re
import numpy as np
TARGETS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.1375]

def load(path):
    d = np.load(path); o = d["det_offset"]; c = d["det_conf"]
    fm = np.array([c[o[i]:o[i + 1]].max() if o[i + 1] > o[i] else 0.0 for i in range(len(o) - 1)])
    fr = np.repeat(np.arange(len(o) - 1), np.diff(o)); m = d["det_matched"]
    return dict(fid=d["frame_id"], pos=d["is_positive"], fm=fm, mconf=c[m], mframe=fr[m],
                ngt=np.diff(d["gt_offset"]).astype(float))

def tau_at(scores, t):
    """lowest observed score s with mean(scores >= s) <= t; above the max if none qualifies"""
    if not len(scores): return np.inf
    u = np.sort(np.unique(scores)); n = len(scores)
    cnt = n - np.searchsorted(np.sort(scores), u, side="left")       # alarms at each candidate
    ok = np.nonzero(cnt / n <= t)[0]
    return float(u[ok[0]]) if len(ok) else float(np.nextafter(u[-1], np.inf))

def evaluate(D, Dup, negidx, w, halves, t):
    """recall (weighted by frame weights w) and FAR on the held-out half, averaged over both directions"""
    rec, far = [], []
    for a, b in (halves, halves[::-1]):
        tau = tau_at(np.repeat(Dup["fm"][a], w[a].astype(int)), t)
        num = (w[D["mframe"]] * (D["mconf"] >= tau)).sum(); den = (w * D["ngt"]).sum()
        rec.append(num / den); far.append(np.average(D["fm"][b] >= tau, weights=w[b]) if w[b].sum() else np.nan)
    return np.mean(rec), np.mean(far)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dumps", required=True); ap.add_argument("--ckpt", default="last")
    ap.add_argument("--splits", type=int, default=500); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--views", default="identity,rot90,rot180,rot270"); ap.add_argument("--out", default="")
    a = ap.parse_args(); views = a.views.split(",")
    runs = {}
    for p in glob.glob(os.path.join(a.dumps, "preds_*__%s_*.npz" % a.ckpt)):
        b = os.path.basename(p)[6:-4]; run, rest = b.split("__"); v = rest[len(a.ckpt) + 1:]
        if v in views: runs.setdefault(run, {})[v] = p
    runs = {r: f for r, f in runs.items() if all(v in f for v in views)}
    data = {r: {v: load(p) for v, p in f.items()} for r, f in runs.items()}
    any_ = next(iter(data.values()))["identity"]; N = len(any_["fid"])
    neg = np.where(~any_["pos"])[0]; order = np.argsort(any_["fid"])        # frames ordered by file name
    groups = {}
    for r in data:
        m = re.match(r"(.+)_(base|c4|rand)_s(\d+)$", r)
        if m: groups.setdefault((m.group(1), m.group(2)), []).append(r)
    rng = np.random.default_rng(20261209)
    def split():
        p = rng.permutation(neg); return (p[:len(p) // 2], p[len(p) // 2:])
    ones = np.ones(N)
    point = {}
    for r in data:
        for v in views:
            for pol in ("view", "upright"):
                acc = np.zeros((len(TARGETS), 2))
                for _ in range(a.splits):
                    h = split()
                    for k, t in enumerate(TARGETS):
                        acc[k] += evaluate(data[r][v], data[r][v if pol == "view" else "identity"], neg, ones, h, t)
                point[(r, v, pol)] = acc / a.splits
    lines = ["E3 cross-fit (%s, %d splits): recall / test-half FAR, seed means" % (a.ckpt, a.splits)]
    res = {"targets": TARGETS, "groups": {"%s/%s" % k: v for k, v in groups.items()}, "contrasts": []}
    for arch in sorted({k[0] for k in groups}):
        for arm in ("c4", "rand"):
            if (arch, arm) not in groups or (arch, "base") not in groups: continue
            for pol in ("view", "upright"):
                lines.append("-- %s %s minus base, threshold policy = %s" % (arch, arm, pol))
                for v in views:
                    row = []
                    for k, t in enumerate(TARGETS):
                        ra = np.mean([point[(r, v, pol)][k, 0] for r in groups[(arch, arm)]])
                        rb = np.mean([point[(r, v, pol)][k, 0] for r in groups[(arch, "base")]])
                        fa = np.mean([point[(r, v, pol)][k, 1] for r in groups[(arch, arm)]])
                        fb = np.mean([point[(r, v, pol)][k, 1] for r in groups[(arch, "base")]])
                        row.append("%.4g:%+.3f(F %.3f/%.3f)" % (t, ra - rb, fa, fb))
                        res["contrasts"].append(dict(arch=arch, arm=arm, policy=pol, view=v, target=t, diff=ra - rb,
                                                     recall_arm=ra, recall_base=rb, far_arm=fa, far_base=fb))
                    lo = [c["diff"] for c in res["contrasts"] if c["arch"] == arch and c["arm"] == arm and c["policy"] == pol and c["view"] == v and c["target"] <= 0.05]
                    lines.append("   %-8s low-FAR(1-5%%) mean diff %+.3f | %s" % (v, np.mean(lo), "  ".join(row)))
    # block bootstrap of the recommissioned ('view') and fixed ('upright') contrasts at 13.75% and the 1-5% mean
    if a.boot:
        blocks = [order[i:i + 25] for i in range(0, N, 25)]
        boot = {}
        for _ in range(a.boot):
            pick = rng.integers(0, len(blocks), len(blocks)); w = np.zeros(N)
            for bi in pick: w[blocks[bi]] += 1
            h = split()
            for arch in sorted({k[0] for k in groups}):
                for arm in ("c4", "rand"):
                    if (arch, arm) not in groups or (arch, "base") not in groups: continue
                    for v in views[1:]:
                        for pol in ("view", "upright"):
                            for tag, ts in (("13.75", [0.1375]), ("low1-5", [0.01, 0.02, 0.03, 0.04, 0.05])):
                                val = np.mean([np.mean([evaluate(data[r][v], data[r][v if pol == "view" else "identity"], neg, w, h, t)[0] for r in groups[(arch, arm)]])
                                               - np.mean([evaluate(data[r][v], data[r][v if pol == "view" else "identity"], neg, w, h, t)[0] for r in groups[(arch, "base")]]) for t in ts])
                                boot.setdefault((arch, arm, v, pol, tag), []).append(val)
        lines.append("\n== block bootstrap (blocks of 25 frames by file name, B=%d; models fixed)" % a.boot)
        res["bootstrap"] = {}
        for k, xs in sorted(boot.items()):
            lo, hi = np.percentile(xs, [2.5, 97.5]); res["bootstrap"]["/".join(k)] = [float(lo), float(hi)]
            lines.append("%-40s 95%% CI [%+.3f, %+.3f]" % ("/".join(k), lo, hi))
    txt = "\n".join(lines); print(txt)
    out = a.out or os.path.join(os.path.dirname(a.dumps.rstrip("/")), "r1_crossfit_%s" % a.ckpt)
    open(out + ".txt", "w").write(txt + "\n"); json.dump(res, open(out + ".json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
