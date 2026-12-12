"""r1_tables.py -- D8: upright test metrics per model/arm from the identity dumps (Table 3 format).

Per run: tau = b0 commissioning threshold (upright); recall@tau over all instances; precision@tau over
positive frames + test-half negatives (commissioning negatives excluded, as in the manuscript); AP per
class (COCO 101-point) at IoU 0.50 and averaged over 0.50:0.95, on the same frames; mAP = class mean.
    python r1_tables.py --dumps DIR --ckpt last
"""
import argparse, glob, os, re, json, csv
import numpy as np
import r1_geometry as G
SM = G.SM
B0 = 0.1375; IOUS = np.round(np.arange(0.50, 0.96, 0.05), 2)

def run_metrics(path):
    d = np.load(path); o, go = d["det_offset"], d["gt_offset"]; pos = d["is_positive"]; test = d["in_test_half"]
    nfr = len(o) - 1; neg = ~pos
    fm = np.array([d["det_conf"][o[i]:o[i + 1]].max() if o[i + 1] > o[i] else 0.0 for i in range(nfr)])
    tau = float(np.quantile(fm[neg & ~test], 1 - B0))
    use = pos | test                                   # frames entering precision / AP
    ngt = len(d["gt_cls"]); conf = d["det_conf"]; m50 = d["det_matched"]
    rec = float((conf[m50] >= tau).sum()) / ngt
    fr = np.repeat(np.arange(nfr), np.diff(o)); keep = use[fr]
    prec = float(((conf >= tau) & m50 & keep).sum()) / max(int(((conf >= tau) & keep).sum()), 1)
    # one IoU matrix per frame; greedy COCO matching (class-aware, one-to-one, by descending confidence)
    # at every threshold, visiting only detections that overlap a same-class box at all
    TP = np.zeros((len(IOUS), len(conf)), bool)
    for i in np.where(pos)[0]:
        a, b = o[i], o[i + 1]; ga, gb = go[i], go[i + 1]
        if b == a or gb == ga: continue
        M = SM.iou_matrix(d["det_xyxy"][a:b].astype(float), d["gt_xyxy"][ga:gb].astype(float))
        M = M * (d["det_cls"][a:b, None].astype(int) == d["gt_cls"][None, ga:gb].astype(int))
        cand = np.where(M.max(1) >= IOUS[0])[0]
        cand = cand[np.argsort(-conf[a:b][cand], kind="stable")]
        for k, thr in enumerate(IOUS):
            used = np.zeros(gb - ga, bool)
            for di in cand:
                row = np.where(~used & (M[di] >= thr), M[di], -1.0)
                j = int(row.argmax())
                if row[j] >= thr: used[j] = True; TP[k, a + di] = True
    ap = {}
    for k, thr in enumerate(IOUS):
        ap[thr] = np.mean([SM.ap50(conf[keep & (d["det_cls"] == c)], TP[k][keep & (d["det_cls"] == c)],
                                   int((d["gt_cls"] == c).sum())) for c in (0, 1)])
    if not np.array_equal(TP[0], m50):
        print("  note: IoU-0.50 rematch differs from stored det_matched on %d detections" % int((TP[0] != m50).sum()))
    return dict(tau=tau, recall=rec, precision=prec, mAP50=float(ap[0.5]), mAP50_95=float(np.mean(list(ap.values()))),
                far_test=float((fm[neg & test] >= tau).mean()))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dumps", required=True); ap.add_argument("--ckpt", default="last")
    ap.add_argument("--out", default=""); a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.dumps, "preds_*__%s_identity.npz" % a.ckpt))):
        run = os.path.basename(p)[6:].split("__")[0]; m = re.match(r"(.+)_(base|c4|rand)_s(\d+)$", run)
        if not m: continue
        r = run_metrics(p); r.update(run=run, arch=m.group(1), arm=m.group(2), seed=int(m.group(3))); rows.append(r)
        print("%-20s tau %.3f  P %.3f  R %.3f  mAP50 %.3f  mAP50-95 %.3f  FAR %.3f" % (run, r["tau"], r["precision"], r["recall"], r["mAP50"], r["mAP50_95"], r["far_test"]), flush=True)
    out = a.out or os.path.join(os.path.dirname(a.dumps.rstrip("/")), "D8_upright_%s" % a.ckpt)
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "arch", "arm", "seed", "tau", "precision", "recall", "mAP50", "mAP50_95", "far_test"])
        w.writeheader(); [w.writerow({k: r[k] for k in w.fieldnames}) for r in rows]
    print("\nmeans +- sd over seeds (upright, D-Fire test, b0 = %.4f)" % B0)
    g = {}
    for r in rows: g.setdefault((r["arch"], r["arm"]), []).append(r)
    for (arch, arm), rs in sorted(g.items()):
        s = lambda k: "%.3f+-%.3f" % (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs], ddof=1) if len(rs) > 1 else 0)
        print("%-10s %-5s n=%d  P %s  R %s  mAP50 %s  mAP50-95 %s" % (arch, arm, len(rs), s("precision"), s("recall"), s("mAP50"), s("mAP50_95")))

if __name__ == "__main__":
    main()
