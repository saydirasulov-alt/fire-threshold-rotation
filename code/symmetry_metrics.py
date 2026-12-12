#!/usr/bin/env python
"""symmetry_metrics.py -- symmetry measurement with detection metrics that a reviewer can accept.

Supersedes symmetry_iou.py, which superseded symmetry_op.py. Each step removed a shortcut that
flattered the numbers, and an audit of the second version found three more:

  1. A positive frame whose image failed to load was skipped, while its instances stayed in the
     recall denominator. For the clean cells this cancels in the retention ratio, because the same
     frames fail under every transform. For the corruption cells it does not: those images live in
     a different directory built by a different script, so a frame missing only from fog/s3 depresses
     that cell's recall and reads exactly like a robustness failure. Meanwhile the negatives were
     handled the other way round -- missing ones were dropped from the FAR denominator -- so a
     directory with missing files showed unchanged alarm rate and reduced recall, which is the
     signature of the very effect the paper claims. Here the loaded frames are counted, the
     denominator is built from them, and a shortfall is recorded in the output and printed.

  2. precision@tau divided matched detections by all detections above tau *on fire-bearing frames*.
     Every detection on a fire-free frame is by construction a false positive, and all of them were
     excluded. Since the paper's claim is that rotation inflates alarms on fire-free frames, that
     definition would have shown precision barely moving while the alarm rate in the same table row
     doubled. Detections on the test half of the fire-free frames are now included.

  3. AP was computed from detections on fire-bearing frames only, and pooled fire and smoke into one
     micro-averaged curve. Neither matches how mAP50 is defined, so the number could not be compared
     with any published figure, including our own group's. Detections on fire-free frames now enter
     as false positives, and AP is computed per class and averaged.

Uncertainty. Recall is over instances that cluster within frames, so the naive binomial interval is
too narrow. A bootstrap over frames is provided for the cells the paper quotes.

env: FIREC_MODEL, FIREC_ROOT, OP_B0_COMMON, GRID_TAG, SYM_GROUP, CORRUPTIONS, SEVERITIES, NBOOT
Out: figures/qual/symmetry_metrics_{GRID_TAG}.json
"""
import hashlib, os, json, time
import numpy as np
import cv2

MODEL = os.environ.get("FIREC_MODEL", "D:/fire_runs/fairbase_s0/weights/best.pt")
ROOT = os.environ.get("FIREC_ROOT") or open("firec_full_out.txt").read().strip()
LBL = "data/unified/dfire/labels/test"
B0 = float(os.environ.get("OP_B0_COMMON", "0.1375"))
# Extra budgets for the sensitivity sweep. The expensive part of this script is inference, and the
# budget touches nothing but tau, so every budget can be measured in one pass over the same scored
# frames. Off by default; SYM_BUDGETS="0.05,0.10,0.1375,0.20" adds a cells_by_budget block.
BUDGETS = [float(x) for x in os.environ.get("SYM_BUDGETS", "").split(",") if x.strip()]
TAG = os.environ.get("GRID_TAG", "fairbase_s0")
GROUP = [g for g in os.environ.get("SYM_GROUP", "identity,hflip,rot180,rot90,rot270").split(",") if g]
CORRUPTIONS = [c for c in os.environ.get("CORRUPTIONS", "").split(",") if c]
SEVERITIES = [int(x) for x in os.environ.get("SEVERITIES", "3").split(",")]
NBOOT = int(os.environ.get("NBOOT", "2000"))
# Test-time augmentation over a group. SYM_POOL names the group to pool over; when it is set the
# image is left alone, every view's boxes are mapped back into the original frame and fused, and
# the single-transform diagnosis is skipped. SYM_RECERT decides whether tau is certified with the
# pooling already in place -- the control that separates "pooling costs recall" from "pooling
# invalidates a commissioning that predates it".
POOL_GROUP = [g for g in os.environ.get("SYM_POOL", "").split(",") if g]
POOL_RECERT = os.environ.get("SYM_RECERT", "0") == "1"
POOL_LABEL = "__pooled__"
IOU_MATCH = 0.50
NC = 2                                  # 0 = smoke, 1 = fire
CLSNAME = {0: "smoke", 1: "fire"}
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_SEED = 20260821                   # identical to symmetry_op.py and symmetry_iou.py

IMT = {"identity": lambda im: im,
       "hflip":    lambda im: cv2.flip(im, 1),
       "vflip":    lambda im: cv2.flip(im, 0),
       "rot90":    lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE),
       "rot180":   lambda im: cv2.rotate(im, cv2.ROTATE_180),
       "rot270":   lambda im: cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)}


def box_t(g, x, y, w, h):
    """Transform one YOLO-normalised box to match IMT[g]. Exact; no interpolation.

    cv2.ROTATE_90_CLOCKWISE maps pixel (r, c) of an H x W image to (c, H-1-r) of a W x H image, so
    in coordinates normalised by each side's own dimensions (x, y) -> (1 - y, x) with the side
    lengths swapped. The counter-clockwise case is its inverse.
    """
    if g == "identity":
        return x, y, w, h
    if g == "hflip":
        return 1.0 - x, y, w, h
    if g == "vflip":
        return x, 1.0 - y, w, h
    if g == "rot180":
        return 1.0 - x, 1.0 - y, w, h
    if g == "rot90":
        return 1.0 - y, x, h, w
    if g == "rot270":
        return y, 1.0 - x, h, w
    raise KeyError(g)


INV = {"identity": "identity", "hflip": "hflip", "vflip": "vflip",
       "rot180": "rot180", "rot90": "rot270", "rot270": "rot90"}


def nms(xyxy, cls, conf, thr=0.6):
    """Class-wise greedy NMS, matching the iou= setting used for single-pass inference.

    Needed because real test-time augmentation over a group produces four sets of boxes for the
    same scene and they have to be fused. The previous implementation of "group averaging" did not
    fuse boxes at all: it averaged per-frame confidences and never mapped a prediction back to the
    original frame, so it measured a score-pooling scheme rather than test-time augmentation. A
    reviewer asking how the predictions were matched and fused had no answer.
    """
    keep = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        idx = idx[np.argsort(-conf[idx])]
        while len(idx):
            i = idx[0]
            keep.append(i)
            if len(idx) == 1:
                break
            rest = idx[1:]
            idx = rest[iou_matrix(xyxy[i:i + 1], xyxy[rest])[0] < thr]
    k = np.array(sorted(keep), int) if keep else np.zeros(0, int)
    return xyxy[k], cls[k], conf[k]


def pool_over_group(im, group, predict_fn):
    """Real test-time augmentation over a group: predict on each transformed view, map every box
    back into the original frame with the inverse group element, then fuse with NMS.

    Takes `predict_fn` rather than closing over a model so that the geometry can be tested against a
    synthetic detector with no GPU. The inverse mapping is the part most likely to be wrong and the
    part whose failure would be least visible in the output, so it must be testable in isolation.
    """
    H, W = im.shape[:2]
    XY, CL, CF = [], [], []
    for g in group:
        imt = IMT[g](im)
        Ht, Wt = imt.shape[:2]
        xy, cl, cf = predict_fn(imt)
        if len(xy):
            xc = (xy[:, 0] + xy[:, 2]) / 2 / Wt
            yc = (xy[:, 1] + xy[:, 3]) / 2 / Ht
            bw = (xy[:, 2] - xy[:, 0]) / Wt
            bh = (xy[:, 3] - xy[:, 1]) / Ht
            back = np.array([box_t(INV[g], x_, y_, w_, h_)
                             for x_, y_, w_, h_ in zip(xc, yc, bw, bh)])
            XY.append(to_xyxy(back, W, H)); CL.append(cl); CF.append(cf)
    if not XY:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    return nms(np.concatenate(XY), np.concatenate(CL), np.concatenate(CF))


def load_gt(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        p = line.split()
        if len(p) == 5:                 # strictly a box; a polygon line would be misread
            out.append((int(float(p[0])), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
        elif len(p) > 5:
            raise ValueError("%s carries a non-box annotation (%d fields)" % (path, len(p)))
    return out


def _atomic(obj, path):
    """Write JSON to a temp file and rename, so a reader never sees a half-written result.

    symmetry_metrics dumps after every cell so that a crashed run still shows progress. That is
    useful, but it also means a partially written file is syntactically valid JSON with fewer
    cells -- indistinguishable from a finished run unless the reader counts. Renaming is atomic on
    both Windows and POSIX, so a file that EXISTS under its final name is always whole.
    """
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def to_xyxy(boxes, W, H):
    if not len(boxes):
        return np.zeros((0, 4), float)
    b = np.asarray(boxes, float)
    return np.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H,
                     (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return np.where(aa[:, None] + bb[None, :] - inter > 0,
                    inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9), 0.0)


def match(det_xyxy, det_cls, det_conf, gt_xyxy, gt_cls, thr=IOU_MATCH):
    """Class-aware, one-to-one, greedy by descending confidence -- the COCO rule.

    Matching on the full low-confidence detection set and thresholding afterwards is valid, and the
    reason is worth stating: because the greedy pass proceeds in strictly descending confidence,
    a detection below tau can only ever claim a ground-truth box that no detection above tau
    claimed. Removing the sub-tau detections therefore cannot change which boxes the supra-tau ones
    match, so the count at tau is exactly what running the model at conf=tau would give.
    """
    hit = np.zeros(len(det_xyxy), bool)
    if not len(det_xyxy) or not len(gt_xyxy):
        return hit
    M = iou_matrix(det_xyxy, gt_xyxy)
    used = np.zeros(len(gt_xyxy), bool)
    for d in np.argsort(-det_conf):
        cand = np.where((~used) & (gt_cls == det_cls[d]) & (M[d] >= thr))[0]
        if len(cand):
            used[cand[np.argmax(M[d, cand])]] = True
            hit[d] = True
    return hit


def ap50(scores, tp, n_gt):
    """101-point interpolated AP, COCO convention: right-continuous step, not linear interpolation."""
    if n_gt == 0 or not len(scores):
        return 0.0
    o = np.argsort(-np.asarray(scores))
    t = np.asarray(tp, float)[o]
    ctp = np.cumsum(t); cfp = np.cumsum(1.0 - t)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    out = np.where(idx < len(prec), prec[np.clip(idx, 0, len(prec) - 1)], 0.0)
    return float(out.mean())


def main():
    from ultralytics import YOLO
    if not os.path.exists(MODEL):
        print("ABORT: no model at", MODEL); return
    bad = [g for g in GROUP if g not in IMT]
    if bad:
        print("ABORT: unknown transform(s)", bad); raise SystemExit(1)
    m = YOLO(MODEL)

    allf = sorted(f for f in os.listdir(LBL) if f.endswith(".txt"))
    pos = [f for f in allf if os.path.getsize(os.path.join(LBL, f)) > 0]
    neg = [f for f in allf if os.path.getsize(os.path.join(LBL, f)) == 0]
    gts = {f: load_gt(os.path.join(LBL, f)) for f in pos}
    print("cohort: %d fire-bearing (%d instances), %d fire-free | group=%s"
          % (len(pos), sum(len(v) for v in gts.values()), len(neg), ",".join(GROUP)), flush=True)

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(neg))
    comm_idx, test_idx = perm[: len(neg) // 2], perm[len(neg) // 2:]
    test_set = set(test_idx.tolist())

    def predict(im):
        b = m(im, verbose=False, conf=0.001, iou=0.6)[0].boxes
        return b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()

    def predict_pooled(im, group):
        return pool_over_group(im, group, predict)

    def score_dir(img_dir, g):
        """One transform over the whole split.

        Returns per-frame records rather than pooled arrays, so that the bootstrap can resample
        frames -- the unit that is actually independent -- instead of instances.
        """
        frames = []            # per positive frame: (n_inst_by_class, matched_conf_by_class)
        neg_max = []           # per negative frame: max confidence, or None if unreadable
        neg_dets = []          # per test-half negative frame: all detection confidences
        miss_pos = miss_neg = 0
        t0, n = [time.time()], [0]
        total = len(pos) + len(neg)

        def tick():
            n[0] += 1
            if time.time() - t0[0] > 300:
                print("    ... %d/%d (%s, %s)" % (n[0], total, os.path.basename(img_dir), g), flush=True)
                t0[0] = time.time()

        for f in pos:
            tick()
            im = cv2.imread(os.path.join(img_dir, f[:-4] + ".jpg"))
            if im is None:
                miss_pos += 1
                continue
            gt = gts[f]
            gcls = np.array([c for c, *_ in gt], int)
            if g == POOL_LABEL:
                # the image is not transformed and predictions are already mapped back, so the
                # ground truth stays where it is
                Ht, Wt = im.shape[:2]
                gbox = to_xyxy([(x, y, w, h) for _, x, y, w, h in gt], Wt, Ht)
                dxy, dcls, dconf = predict_pooled(im, POOL_GROUP)
            else:
                imt = IMT[g](im)
                Ht, Wt = imt.shape[:2]
                gbox = to_xyxy([box_t(g, x, y, w, h) for _, x, y, w, h in gt], Wt, Ht)
                dxy, dcls, dconf = predict(imt)
            hit = match(dxy, dcls, dconf, gbox, gcls)
            frames.append({"n": {c: int((gcls == c).sum()) for c in range(NC)},
                           "hit_conf": {c: dconf[hit & (dcls == c)] for c in range(NC)},
                           "all_conf": dconf, "all_cls": dcls, "all_tp": hit})
        for j, f in enumerate(neg):
            tick()
            im = cv2.imread(os.path.join(img_dir, f[:-4] + ".jpg"))
            if im is None:
                miss_neg += 1
                neg_max.append(np.nan)
                continue
            if g == POOL_LABEL:
                _, dcls, dconf = predict_pooled(im, POOL_GROUP)
            else:
                _, dcls, dconf = predict(IMT[g](im))
            neg_max.append(float(dconf.max()) if len(dconf) else 0.0)
            if j in test_set:
                neg_dets.append((dconf, dcls))
        return frames, np.asarray(neg_max, float), neg_dets, miss_pos, miss_neg

    # ---- certify tau once, untransformed clean, commissioning half only ------------------------
    clean_dir = os.path.join(ROOT, "clean", "images")
    cert_g = POOL_LABEL if (POOL_GROUP and POOL_RECERT) else "identity"
    c_fr, c_neg, c_nd, mp, mn = score_dir(clean_dir, cert_g)
    if mp or mn:
        print("WARNING: %d positive and %d negative clean images did not load" % (mp, mn), flush=True)
    valid = c_neg[comm_idx][~np.isnan(c_neg[comm_idx])]
    tau = float(np.quantile(valid, 1 - B0))
    tau_by_budget = {("%.4f" % b_): float(np.quantile(valid, 1 - b_)) for b_ in BUDGETS}
    if tau_by_budget:
        print("extra budgets: " + ", ".join("b0=%s -> tau=%.4f" % (k, v)
                                            for k, v in sorted(tau_by_budget.items())), flush=True)

    def measure(frames, neg_max, neg_dets, tau):
        n_by_c = {c: sum(fr["n"][c] for fr in frames) for c in range(NC)}
        hit_by_c = {c: sum(int((fr["hit_conf"][c] >= tau).sum()) for fr in frames) for c in range(NC)}
        n_all = sum(n_by_c.values()); hit_all = sum(hit_by_c.values())
        # precision counts every detection above tau, including those on fire-free frames, where
        # each one is a false positive by construction
        n_above = sum(int((fr["all_conf"] >= tau).sum()) for fr in frames)
        n_above += sum(int((dc >= tau).sum()) for dc, _ in neg_dets)
        # AP per class: detections on fire-free frames enter as false positives
        aps = {}
        for c in range(NC):
            s, t = [], []
            for fr in frames:
                k = fr["all_cls"] == c
                s.extend(fr["all_conf"][k].tolist()); t.extend(fr["all_tp"][k].astype(float).tolist())
            for dc, dl in neg_dets:
                k = dl == c
                s.extend(dc[k].tolist()); t.extend([0.0] * int(k.sum()))
            aps[c] = ap50(s, t, n_by_c[c])
        far = float((neg_max[test_idx][~np.isnan(neg_max[test_idx])] >= tau).mean())
        return {"recall": hit_all / n_all if n_all else 0.0,
                "recall_by_class": {CLSNAME[c]: (hit_by_c[c] / n_by_c[c] if n_by_c[c] else 0.0)
                                    for c in range(NC)},
                "precision": hit_all / n_above if n_above else 0.0,
                "ap50_by_class": {CLSNAME[c]: aps[c] for c in range(NC)},
                "map50": float(np.mean(list(aps.values()))),
                "far": far, "instances_used": n_all, "frames_used": len(frames)}

    def boot(frames, neg_max, tau, nboot=NBOOT):
        """Percentile bootstrap over FRAMES, which is the unit that is plausibly independent.

        Instances cluster inside frames -- a single fire can carry several boxes that succeed or
        fail together -- so an interval built by resampling instances would be too narrow. The
        alarm rate is resampled over the test half of the fire-free frames.

        This matters more than it looks. Even a perfectly equivariant detector does not return an
        alarm-budget ratio of exactly 1: tau is fitted on one half of the fire-free frames and the
        rate is measured on the other, so the identity cell carries ordinary sampling noise. Without
        an interval there is no way to tell a small symmetry violation from that noise.
        """
        if not frames or nboot <= 0:
            return {}
        rng_b = np.random.default_rng(12345)
        hits = np.array([sum(int((fr["hit_conf"][c] >= tau).sum()) for c in range(NC))
                         for fr in frames], float)
        ninst = np.array([sum(fr["n"].values()) for fr in frames], float)
        nv = neg_max[test_idx]
        nv = nv[~np.isnan(nv)]
        alarm = (nv >= tau).astype(float)
        R, F = np.empty(nboot), np.empty(nboot)
        for b in range(nboot):
            i = rng_b.integers(0, len(frames), len(frames))
            d = ninst[i].sum()
            R[b] = hits[i].sum() / d if d else 0.0
            j = rng_b.integers(0, len(alarm), len(alarm))
            F[b] = alarm[j].mean()
        return {"recall_ci95": [round(float(np.percentile(R, 2.5)), 4),
                                round(float(np.percentile(R, 97.5)), 4)],
                "far_ci95": [round(float(np.percentile(F, 2.5)), 4),
                             round(float(np.percentile(F, 97.5)), 4)],
                "alarm_budget_ratio_ci95": [round(float(np.percentile(F, 2.5) / B0), 3),
                                            round(float(np.percentile(F, 97.5) / B0), 3)]}

    ref = measure(c_fr, c_neg, c_nd, tau)
    ref_by_budget = {k: measure(c_fr, c_neg, c_nd, t) for k, t in tau_by_budget.items()}
    print("reference (untransformed clean): tau=%.4f  FAR=%.4f  recall=%.4f  mAP50=%.4f  "
          "frames=%d  instances=%d"
          % (tau, ref["far"], ref["recall"], ref["map50"], ref["frames_used"],
             ref["instances_used"]), flush=True)

    # Fingerprints of the negative set and of the commissioning/test partition, computed from the
    # actual frame names rather than from the seed. A seed plus a count does not identify a corpus:
    # swap one frame for another and both stay the same. These do not.
    # Canonicalisation, stated so a reader can reproduce these digests byte for byte:
    #   * each entry is the frame's path relative to the repository root, with "/" separators
    #   * case preserved exactly (Pyro-SDIS uses a capital T, FASDD capitalises inside stems)
    #   * UTF-8, sorted bytewise, joined with LF, no trailing LF
    #   * the two halves are hashed separately AND together under domain separators, so a digest
    #     from one half can never be mistaken for the other's
    #   * full 64-character hex is stored; short forms in logs are display only
    def _canon(names):
        rel = sorted((os.path.relpath(os.path.join(LBL, n), ROOT_DIR).replace("\\", "/")
                      for n in names), key=lambda x: x.encode("utf8"))
        return "\n".join(rel).encode("utf8")

    _comm = [neg[i] for i in comm_idx.tolist()]
    _test = [neg[i] for i in test_idx.tolist()]
    _cb, _tb = _canon(_comm), _canon(_test)
    res_fp = {
        "digest_schema": "negative-manifest-v2",
        "canonicalisation": ("relative POSIX paths from the repository root, case preserved, "
                             "UTF-8, bytewise sorted, LF-joined, no trailing newline; see "
                             "paper_sym/DIGEST_SPEC.md. v1 hashed basenames only and is superseded"),
        "negative_source_manifest_sha256": hashlib.sha256(_canon(neg)).hexdigest(),
        "commissioning_sha256": hashlib.sha256(b"COMM\n" + _cb).hexdigest(),
        "test_sha256": hashlib.sha256(b"TEST\n" + _tb).hexdigest(),
        "commissioning_test_partition_sha256": hashlib.sha256(
            b"COMM\n" + _cb + b"\nTEST\n" + _tb).hexdigest(),
        "n_negative": len(neg), "n_commissioning": len(_comm), "n_test": len(_test),
        "split_seed": SPLIT_SEED,
    }
    res = {"model": MODEL, "tag": TAG, "budget": B0, "iou_match": IOU_MATCH,
           "certified_tau": round(tau, 4),
           "partition": res_fp,
           "status": "incomplete",
           "expected_cells": None,
           "group_note": ("C4 = {identity, rot90, rot180, rot270} is the group under test; hflip is "
                          "reported beside it as a separate reflection, not a group element."),
           "protocol": ("tau certified once on the commissioning half of untransformed clean "
                        "imagery and held fixed. Ground truth is transformed in closed form with "
                        "the image; detections are matched class-aware one-to-one at IoU %.2f. "
                        "Precision and AP count detections on fire-free frames as false positives. "
                        "Recall denominators are built from frames that actually loaded."
                        % IOU_MATCH),
           "reference": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ref.items()},
           "missing_images": {"clean_positive": mp, "clean_negative": mn},
           "cells": {}}
    if tau_by_budget:
        res["budget_sweep"] = {"budgets": BUDGETS,
                               "certified_tau": {k: round(v, 4) for k, v in tau_by_budget.items()},
                               "note": ("one inference pass, one tau per budget, certified on the "
                                        "same commissioning half. Retention is against that "
                                        "budget's own untransformed recall.")}
        res["cells_by_budget"] = {k: {} for k in tau_by_budget}
    out = "figures/qual/symmetry_metrics_%s.json" % TAG
    if POOL_GROUP:
        res["pooling"] = {"group": POOL_GROUP, "recertified": POOL_RECERT, "fusion": "class-wise NMS at IoU 0.6",
                          "note": ("boxes from every view are mapped back into the original frame "
                                   "with the inverse group element before fusion, so this is test-"
                                   "time augmentation and not confidence pooling")}

    def record(label, img_dir, g):
        fr, nm, nd, mp_, mn_ = score_dir(img_dir, g)
        d = measure(fr, nm, nd, tau)
        cell = {"realised_far": round(d["far"], 4),
                "alarm_budget_ratio": round(d["far"] / B0, 3),
                "symmetry_ratio": None,          # filled in below, once identity is known
                "recall_at_tau": round(d["recall"], 4),
                "recall_retention": round(d["recall"] / ref["recall"], 3) if ref["recall"] else None,
                "precision_at_tau": round(d["precision"], 4),
                "map50": round(d["map50"], 4),
                "ap50_by_class": {k: round(v, 4) for k, v in d["ap50_by_class"].items()},
                "recall_by_class": {k: round(v, 4) for k, v in d["recall_by_class"].items()},
                "frames_used": d["frames_used"], "instances_used": d["instances_used"],
                "missing_positive": mp_, "missing_negative": mn_}
        cell.update(boot(fr, nm, tau))
        for k, t_ in tau_by_budget.items():
            d_ = measure(fr, nm, nd, t_)
            r_ = ref_by_budget[k]
            c_ = {"realised_far": round(d_["far"], 4),
                  "alarm_budget_ratio": round(d_["far"] / float(k), 3),
                  "symmetry_ratio": None,
                  "recall_at_tau": round(d_["recall"], 4),
                  "recall_retention": round(d_["recall"] / r_["recall"], 3) if r_["recall"] else None,
                  "map50": round(d_["map50"], 4)}
            base_ = label.split("/")[0] + "/identity"
            prev = res["cells_by_budget"][k].get(base_)
            if prev and prev["alarm_budget_ratio"]:
                c_["symmetry_ratio"] = round(c_["alarm_budget_ratio"] / prev["alarm_budget_ratio"], 3)
            elif label.endswith("/identity"):
                c_["symmetry_ratio"] = 1.0
            res["cells_by_budget"][k][label] = c_
        base = label.split("/")[0] + "/identity"
        if base in res["cells"] and res["cells"][base]["alarm_budget_ratio"]:
            cell["symmetry_ratio"] = round(cell["alarm_budget_ratio"]
                                           / res["cells"][base]["alarm_budget_ratio"], 3)
        elif label.endswith("/identity"):
            cell["symmetry_ratio"] = 1.0
        res["cells"][label] = cell
        flag = "  MISSING %d/%d" % (mp_, mn_) if (mp_ or mn_) else ""
        print("  %-30s B %5.2f  S %5s  recall %.4f (ret %.3f)  prec %.3f  mAP50 %.3f%s"
              % (label, cell["alarm_budget_ratio"],
                 cell["symmetry_ratio"] if cell["symmetry_ratio"] is not None else "--",
                 d["recall"], cell["recall_retention"] or 0, d["precision"], d["map50"], flag),
              flush=True)
        _atomic(res, out)

    todo = [POOL_LABEL] if POOL_GROUP else GROUP
    for g in todo:
        record("clean/%s" % g, clean_dir, g)
    for c in CORRUPTIONS:
        for s_ in SEVERITIES:
            d = os.path.join(ROOT, c, "s%d" % s_, "images")
            if not os.path.isdir(d):
                print("  skip %s s%d (missing directory)" % (c, s_)); continue
            for g in todo:
                record("%s_s%d/%s" % (c, s_, g), d, g)

    # symmetry_ratio is filled opportunistically above, which only works if the identity cell of a
    # condition happens to be recorded before the others. Do not rely on ordering: fill every cell
    # here, and say so loudly if a condition has no identity cell to normalise against.
    for label, cell in res["cells"].items():
        base = label.split("/")[0] + "/identity"
        if base not in res["cells"]:
            print("WARNING: %s has no identity cell; symmetry ratio left undefined" % label)
            cell["symmetry_ratio"] = None
        elif res["cells"][base]["alarm_budget_ratio"]:
            cell["symmetry_ratio"] = round(cell["alarm_budget_ratio"]
                                           / res["cells"][base]["alarm_budget_ratio"], 3)

    res["status"] = "complete"
    res["expected_cells"] = len(res["cells"])
    _atomic(res, out)
    print("STATUS complete: %d cells, partition %s"
          % (len(res["cells"]), res_fp["commissioning_test_partition_sha256"][:16]), flush=True)
    print("\nwrote %s" % out)
    print("SYMMETRY_METRICS_DONE")


if __name__ == "__main__":
    main()
