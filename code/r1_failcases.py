"""r1_failcases.py -- D9: failure-case figures (fire_nano base vs c4, one seed, fixed upright tau at b0).

A: fire-bearing frames that BASE misses entirely at 90 deg (no matched detection >= its tau) and C4 finds
   (>= 1 matched detection >= its tau); rows = upright GT | base @90 | C4 @90.
B: fire-free frames where C4 alarms at 90 deg (frame max >= tau) but not upright; rows = C4 upright | C4 @90.
Selection is deterministic (most instances recovered / highest false score, then frame id).
    python r1_failcases.py --dumps DIR --images DIR_WITH_TEST_JPGS --out DIR [--seed 0 --n 4]
"""
import argparse, csv, os
import numpy as np
import r1_geometry as G
SM = G.SM; cv2 = SM.cv2
B0 = 0.1375

def L(dumps, run, v):
    return np.load(os.path.join(dumps, "preds_%s__last_%s.npz" % (run, v)))

def fmax(d):
    o, c = d["det_offset"], d["det_conf"]
    return np.array([c[o[i]:o[i + 1]].max() if o[i + 1] > o[i] else 0.0 for i in range(len(o) - 1)])

def tau(d):
    neg = ~d["is_positive"]; comm = neg & ~d["in_test_half"]
    return float(np.quantile(fmax(d)[comm], 1 - B0))

def dets(d, i, t, matched_only=False):
    a, b = d["det_offset"][i], d["det_offset"][i + 1]
    k = d["det_conf"][a:b] >= t
    if matched_only: k &= d["det_matched"][a:b]
    return d["det_xyxy"][a:b][k], d["det_cls"][a:b][k], d["det_conf"][a:b][k], d["det_matched"][a:b][k]

def gts(d, i):
    a, b = d["gt_offset"][i], d["gt_offset"][i + 1]; return d["gt_xyxy"][a:b], d["gt_cls"][a:b]

def draw(im, gt=None, det=None, title=""):
    im = im.copy(); s = max(im.shape[:2]) / 640.0; th = max(2, int(round(2 * s)))
    if gt is not None:
        for (x1, y1, x2, y2), c in zip(*gt): cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), th)
    if det is not None:
        for (x1, y1, x2, y2), c, cf, mt in zip(*det):
            col = (0, 0, 255) if not mt else (255, 120, 0)
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, th)
            cv2.putText(im, "%s %.2f" % ("fire" if c == 1 else "smoke", cf), (int(x1), max(int(y1) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, col, th)
    h = 300; im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
    bar = np.full((26, im.shape[1], 3), 255, np.uint8); cv2.putText(bar, title, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return np.vstack([bar, im])

def hcat(ims, pad=8):
    h = max(i.shape[0] for i in ims); out = []
    for i in ims:
        out += [np.vstack([i, np.full((h - i.shape[0], i.shape[1], 3), 255, np.uint8)]), np.full((h, pad, 3), 255, np.uint8)]
    return np.hstack(out[:-1])

def vcat(rows, pad=8):
    w = max(r.shape[1] for r in rows); out = []
    for r in rows:
        out += [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]), np.full((pad, w, 3), 255, np.uint8)]
    return np.vstack(out[:-1])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dumps", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rb, rc = "fire_nano_base_s%d" % a.seed, "fire_nano_c4_s%d" % a.seed
    bi, b9, ci, c9 = L(a.dumps, rb, "identity"), L(a.dumps, rb, "rot90"), L(a.dumps, rc, "identity"), L(a.dumps, rc, "rot90")
    tb, tc = tau(bi), tau(ci); fid = bi["frame_id"]
    img = {os.path.splitext(f)[0]: os.path.join(a.images, f) for f in os.listdir(a.images)}
    A = []
    for i in np.where(bi["is_positive"])[0]:
        nb = len(dets(b9, i, tb, True)[0]); nc = len(dets(c9, i, tc, True)[0])
        if nb == 0 and nc > 0: A.append((-nc, str(fid[i]), i))
    fb9, fc9, fci = fmax(b9), fmax(c9), fmax(ci)
    B = [(-fc9[i], str(fid[i]), i) for i in np.where(~bi["is_positive"])[0] if fc9[i] >= tc and fci[i] < tc]
    A, B = sorted(A)[:a.n], sorted(B)[:a.n]
    rows, rec = [], []
    for _, f, i in A:
        im = cv2.imread(img[f]); im9 = SM.IMT["rot90"](im)
        rows.append(hcat([draw(im, gts(bi, i), None, "%s upright, ground truth" % f),
                          draw(im9, gts(b9, i), dets(b9, i, tb), "base @90: missed"),
                          draw(im9, gts(c9, i), dets(c9, i, tc), "C4 @90: found")]))
        rec.append(dict(panel="A_missed_by_base_found_by_c4", tau_base=round(tb,3), tau_c4=round(tc,3), frame=f, gt=len(gts(bi, i)[0]), c4_matched=-_, base_max90=round(float(fb9[i]), 3), c4_max90=round(float(fc9[i]), 3)))
    if rows: cv2.imwrite(os.path.join(a.out, "D9_A_base_miss_c4_find_rot90.png"), vcat(rows))
    rows = []
    for s, f, i in B:
        im = cv2.imread(img[f]); im9 = SM.IMT["rot90"](im)
        rows.append(hcat([draw(im, None, dets(ci, i, tc), "%s C4 upright: quiet" % f),
                          draw(im9, None, dets(c9, i, tc), "C4 @90: false alarm")]))
        rec.append(dict(panel="B_c4_false_alarm_rot90", tau_base=round(tb,3), tau_c4=round(tc,3), frame=f, gt=0, c4_matched=0, base_max90=round(float(fb9[i]), 3), c4_max90=round(float(fc9[i]), 3)))
    if rows: cv2.imwrite(os.path.join(a.out, "D9_B_c4_false_alarm_rot90.png"), vcat(rows))
    with open(os.path.join(a.out, "D9_cases.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["panel", "tau_base", "tau_c4", "frame", "gt", "c4_matched", "base_max90", "c4_max90"]); w.writeheader(); [w.writerow(r) for r in rec]
    print("tau base %.3f, c4 %.3f | A candidates %d, B candidates %d -> wrote %d rows" % (tb, tc, len(A), len(B), len(rec)))
    print("legend: green = ground truth, blue = detection matched to GT, red = unmatched detection (false positive)")

if __name__ == "__main__":
    main()
