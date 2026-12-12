"""r1_oac.py -- orientation-robust commissioning (constructive method; Amendment 7, exploratory).

One threshold for every orientation in a group G (default C4 = identity, rot90, rot180, rot270), with no
knowledge of the camera orientation at deployment:
  GROUP-MAX  tau_G = conformal quantile of M_i = max_{g in G} s(g x_i) over commissioning negatives,
             k = ceil((n+1)(1-b)) (finite-sample, distribution-free). Since s(g x) <= M for every g,
             P(s(g x) >= tau_G) <= P(M >= tau_G) <= b for EVERY g in G (marginal, exchangeable negatives).
  WORSTVIEW  tau_W = max over g in G of the conformal quantile of s(g x_i) (per-view, then the largest):
             for every g, P(s(g x) >= tau_W) <= P(s(g x) >= tau_g) <= b; less conservative than GROUP-MAX
             because it bounds each view's alarm event separately rather than their union.
  POOLED     tau_P = quantile over the pooled {s(g x_i)}: controls the AVERAGE FAR over G only.
Compared with UPRIGHT (tau from upright negatives, the fixed policy) and ORACLE per-view tau (needs the
orientation). Reported per run and view: test-half FAR, instance recall, alarm hit (frame-max >= tau),
and per arm the worst FAR over G; out-of-group views (arbitrary angles) show what is NOT guaranteed.
    python r1_oac.py --dumps DIR --ckpt last
"""
import argparse, glob, json, math, os, re
import numpy as np
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.1375, 0.20]
G = ["identity", "rot90", "rot180", "rot270"]
# Amendment 10 secondary group: the 24 rotations in 15-degree steps, as rendered by r1_geometry
# (multiples of 90 exact; other angles expanded canvas, zero fill, ellipse-rule GT refit).
G24 = (["identity"] + ["deg%d" % a for a in (15, 30, 45, 60, 75)] + ["rot90"] +
       ["deg%d" % a for a in (105, 120, 135, 150, 165)] + ["rot180"] +
       ["deg%d" % a for a in (195, 210, 225, 240, 255)] + ["rot270"] + ["degm%d" % a for a in (75, 60, 45, 30, 15)])
B0 = 0.1375; COST_MAX = 0.05          # Amendment 10: practical if upright recall cost <= 0.05 (seed mean, b0)

def prep(p):
    d = np.load(p); o = d["det_offset"]; c = d["det_conf"]; n = len(o) - 1
    fm = np.array([c[o[i]:o[i + 1]].max() if o[i + 1] > o[i] else 0.0 for i in range(n)])
    pos = d["is_positive"]; test = d["in_test_half"]
    return dict(fm=fm, pos=pos, comm=~pos & ~test, test=~pos & test, mconf=c[d["det_matched"]], ngt=len(d["gt_cls"]))

def conformal_tau(x, b):
    x = np.sort(np.asarray(x)); n = len(x); k = math.ceil((n + 1) * (1 - b))
    return float(np.nextafter(x[-1], np.inf)) if k > n else float(x[k - 1])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dumps", required=True); ap.add_argument("--ckpt", default="last")
    ap.add_argument("--out", default=""); ap.add_argument("--group", default="c4", choices=["c4", "g24"])
    a = ap.parse_args()
    global G
    if a.group == "g24": G = G24
    files = {}
    for p in glob.glob(os.path.join(a.dumps, "preds_*__%s_*.npz" % a.ckpt)):
        b_ = os.path.basename(p)[6:-4]; run, rest = b_.split("__"); v = rest[len(a.ckpt) + 1:]
        if not v.endswith(".tmp"): files.setdefault(run, {})[v] = p
    groups = {}
    for r, f in files.items():
        m = re.match(r"(.+)_(base|c4|rand)_s(\d+)$", r)
        if m and all(g in f for g in G): groups.setdefault((m.group(1), m.group(2)), []).append(r)
    P = {r: {v: prep(p) for v, p in files[r].items()} for rs in groups.values() for r in rs}
    L = ["ORIENTATION-ROBUST COMMISSIONING (ckpt=%s, group=%s)" % (a.ckpt, ",".join(G))]; res = {"rows": []}
    policies = ("upright", "worstview", "groupmax", "pooled", "oracle")
    for b in BUDGETS:
        L.append("\n===== budget b = %.4f =====" % b)
        for (arch, arm), rs in sorted(groups.items()):
            views = sorted(set.intersection(*[set(P[r]) for r in rs]), key=lambda v: (v not in G, G.index(v) if v in G else 0, v))
            agg = {}
            for r in rs:
                D = P[r]; comm = D["identity"]["comm"]
                taus = {"upright": float(np.quantile(D["identity"]["fm"][comm], 1 - b)),
                        "groupmax": conformal_tau(np.max([D[g]["fm"][comm] for g in G], 0), b),
                        "worstview": max(conformal_tau(D[g]["fm"][comm], b) for g in G),
                        "pooled": float(np.quantile(np.concatenate([D[g]["fm"][comm] for g in G]), 1 - b))}
                for v in views:
                    V = D[v]; tv = dict(taus, oracle=float(np.quantile(V["fm"][V["comm"]], 1 - b)))
                    for pol in policies:
                        t = tv[pol]
                        agg.setdefault((pol, v), []).append(((V["fm"][V["test"]] >= t).mean(), (V["mconf"] >= t).sum() / V["ngt"], (V["fm"][V["pos"]] >= t).mean()))
            L.append("%-10s %-5s n=%d" % (arch, arm, len(rs)))
            for pol in policies:
                cells = []; worst = 0
                for v in views:
                    x = np.array(agg[(pol, v)]).mean(0)
                    if v in G: worst = max(worst, x[0])
                    cells.append("%s F%.3f R%.3f A%.3f" % (v, *x))
                    res["rows"].append(dict(budget=b, arch=arch, arm=arm, policy=pol, view=v, far=x[0], recall=x[1], alarm_hit=x[2], n=len(rs)))
                L.append("   %-9s worstFAR(G) %.3f %s | %s" % (pol, worst, "OK" if worst <= b + 1e-9 else "OVER", " | ".join(cells)))
        # arm-minus-base under the deployable single-threshold policies
        for arch in sorted({k[0] for k in groups}):
            for arm in ("c4", "rand"):
                if (arch, arm) not in groups or (arch, "base") not in groups: continue
                for pol in ("upright", "worstview", "groupmax", "oracle"):
                    get = lambda A, v, i: np.mean([r[i] for r in []]) if False else None
                    row = []
                    for v in G:
                        xa = [x for x in res["rows"] if x["budget"] == b and x["arch"] == arch and x["arm"] == arm and x["policy"] == pol and x["view"] == v][0]
                        xb = [x for x in res["rows"] if x["budget"] == b and x["arch"] == arch and x["arm"] == "base" and x["policy"] == pol and x["view"] == v][0]
                        row.append("%s dR %+.3f dA %+.3f" % (v, xa["recall"] - xb["recall"], xa["alarm_hit"] - xb["alarm_hit"]))
                    L.append("-- %s %s minus base, policy %-8s | %s" % (arch, arm, pol, " | ".join(row)))
    # ---- Amendment 10 confirmatory summary (b0; primary WORST-VIEW, secondary GROUP-MAX) ----
    L.append("\n===== Amendment 10 summary (method post hoc proposed; confirmatory only on DFS), b0 = %.4f, group %s =====" % (B0, a.group))
    conf = {}
    for (arch, arm), rs in sorted(groups.items()):
        for pol in ("worstview", "groupmax"):
            bad = []; costs = []
            for r in rs:
                D = P[r]; comm = D["identity"]["comm"]; n_t = int(D["identity"]["test"].sum())
                bound = B0 + 2 * math.sqrt(B0 * (1 - B0) / n_t)
                t = (max(conformal_tau(D[g]["fm"][comm], B0) for g in G) if pol == "worstview"
                     else conformal_tau(np.max([D[g]["fm"][comm] for g in G], 0), B0))
                wf = max((D[g]["fm"][D[g]["test"]] >= t).mean() for g in G)
                if wf > bound: bad.append("%s %.3f>%.3f" % (r, wf, bound))
                tu = float(np.quantile(D["identity"]["fm"][comm], 1 - B0)); I = D["identity"]
                costs.append((I["mconf"] >= tu).sum() / I["ngt"] - (I["mconf"] >= t).sum() / I["ngt"])
            c = float(np.mean(costs)); up = float(np.mean([(P[r]["identity"]["mconf"] >= float(np.quantile(P[r]["identity"]["fm"][P[r]["identity"]["comm"]], 1 - B0))).sum() / P[r]["identity"]["ngt"] for r in rs]))
            conf["%s/%s/%s" % (arch, arm, pol)] = dict(validity=not bad, violations=bad, upright_cost=c, upright_recall_fixed=up, relative_cost=c / max(up, 1e-9), practical=c <= COST_MAX)
            L.append("%-10s %-5s %-9s validity %s%s | upright recall cost %.3f (of %.3f, %.0f%%) -> %s"
                     % (arch, arm, pol, "PASS" if not bad else "FAIL", "" if not bad else " (" + "; ".join(bad) + ")",
                        c, up, 100 * c / max(up, 1e-9), "practical" if c <= COST_MAX else "NOT practical (cost > %.2f)" % COST_MAX))
    res["amendment10"] = conf
    txt = "\n".join(L); print(txt)
    out = a.out or os.path.join(os.path.dirname(a.dumps.rstrip("/")), "r1_oac_%s%s" % (a.ckpt, "_g24" if a.group == "g24" else ""))
    open(out + ".txt", "w").write(txt + "\n"); json.dump(res, open(out + ".json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
