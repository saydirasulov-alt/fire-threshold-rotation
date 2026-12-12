"""r1_export.py -- per-frame detection dumps for R1 runs on the D-Fire test split (4306 frames).

Same dump format, matcher, split seed and inference settings as round 1 (paper_b/export_predictions.py,
via symmetry_metrics imported unchanged); the input is the ORIGINAL D-Fire test images rather than
the stored Fire-C copies. Views: C4/D2 elements plus arbitrary angles (r1_geometry), and optionally
'tta_c4': upright input, predictions pooled over the four rotations and fused by NMS.

    python r1_export.py --runs fire_nano_base_s0 fire_nano_c4_s0 --ckpt last
    python r1_export.py --all --ckpt last
Writes ~/Norqobil/results/r1/dumps/preds_<run>__<ckpt>_<view>.npz and preds_<run>__<ckpt>_provenance.json
"""
import argparse, glob, hashlib, json, os, sys, time
KIT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, KIT)
import numpy as np
import r1_geometry as G
SM = G.SM

R = os.environ.get("R1_HOME", os.path.expanduser("~/Norqobil"))
TEST = os.environ.get("R1_TEST_ROOT", os.path.join(R, "data", "r1", "unified", "dfire"))
RUNS = os.environ.get("R1_RUNS", os.path.join(R, "runs", "r1"))
OUT = os.environ.get("R1_DUMPS", os.path.join(R, "results", "r1", "dumps"))
C4 = ["identity", "hflip", "vflip", "rot90", "rot180", "rot270"]
ANGLES = [15, 30, 45, 60, 75, -15, -30, -45, -60, -75]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def load_model(run, ckpt):
    w = os.path.join(RUNS, run, "weights", "%s.pt" % ckpt)
    if not os.path.exists(w): sys.exit("ABORT: %s missing" % w)
    if run.startswith("rtdetr"):
        from ultralytics import RTDETR; return RTDETR(w), w
    from ultralytics import YOLO; return YOLO(w), w

def export(run, ckpt, views, batch):
    m, wpath = load_model(run, ckpt)
    SPLIT = os.environ.get("R1_TEST_SPLIT", "test")
    lbl = os.path.join(TEST, "labels", SPLIT); imgdir = os.path.join(TEST, "images", SPLIT)
    img_of = {os.path.splitext(f)[0]: os.path.join(imgdir, f) for f in os.listdir(imgdir)}
    allf = sorted(f for f in os.listdir(lbl) if f.endswith(".txt"))
    pos = [f for f in allf if os.path.getsize(os.path.join(lbl, f)) > 0]
    neg = [f for f in allf if os.path.getsize(os.path.join(lbl, f)) == 0]
    gts = {f: SM.load_gt(os.path.join(lbl, f)) for f in pos}
    perm = np.random.default_rng(SM.SPLIT_SEED).permutation(len(neg))
    in_test = set(perm[len(neg) // 2:].tolist())
    frames = [("pos", j, f) for j, f in enumerate(pos)] + [("neg", j, f) for j, f in enumerate(neg)]
    assert len(frames) == int(os.environ.get("R1_EXPECT_TEST", "4306")), len(frames)

    def predict_many(ims):
        # One image per call, as in round 1. Ultralytics letterboxes a multi-image call to a square
        # canvas when the images differ in shape and to a minimal rectangle when they agree, so a
        # batched call would make a frame's prediction depend on which frames shared its batch.
        out = []
        for im in ims:
            r = m(im, verbose=False, conf=0.001, iou=0.6, imgsz=640)[0]
            out.append((r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()))
        return out

    os.makedirs(OUT, exist_ok=True); written = []
    for v in views:
        out = os.path.join(OUT, "preds_%s__%s_%s.npz" % (run, ckpt, v))
        if os.path.exists(out): print("  skip %s (exists)" % os.path.basename(out)); written.append(out); continue
        t0 = time.time()
        fid, is_pos, is_test = [], [], []
        d_off, d_xyxy, d_cls, d_conf, d_tp = [0], [], [], [], []
        g_off, g_xyxy, g_cls = [0], [], []
        for i0 in range(0, len(frames), batch):
            chunk = frames[i0:i0 + batch]; src = []
            for kind, j, f in chunk:
                im = SM.cv2.imread(img_of[f[:-4]])
                if im is None: sys.exit("ABORT: unreadable %s" % f)
                src.append(im)
            if v == "tta_c4":
                preds = [SM.pool_over_group(im, ["identity", "rot90", "rot180", "rot270"],
                                            lambda x: predict_many([x])[0]) for im in src]
                views_im = src
            else:
                views_im = [G.apply(v, im) for im in src]
                preds = predict_many(views_im)
            for (kind, j, f), im, imt, (dxy, dcls, dconf) in zip(chunk, src, views_im, preds):
                H, W = im.shape[:2]; Ht, Wt = imt.shape[:2]
                gv = "identity" if v == "tta_c4" else v
                if kind == "pos":
                    tb = [(c, G.box(gv, x, y, w, h, W, H)) for c, x, y, w, h in gts[f]]
                    tb = [(c, bb) for c, bb in tb if bb is not None]        # crop views may drop boxes
                    gcls = np.array([c for c, _ in tb], int)
                    gbox = SM.to_xyxy([bb for _, bb in tb], Wt, Ht)
                    hit = SM.match(dxy, dcls, dconf, gbox, gcls)
                    g_xyxy.append(np.asarray(gbox, np.float32).reshape(-1, 4)); g_cls.append(gcls.astype(np.int8))
                else:
                    hit = np.zeros(len(dconf), bool)
                    g_xyxy.append(np.zeros((0, 4), np.float32)); g_cls.append(np.zeros(0, np.int8))
                fid.append(f[:-4]); is_pos.append(kind == "pos"); is_test.append(kind == "neg" and j in in_test)
                d_xyxy.append(np.asarray(dxy, np.float32).reshape(-1, 4)); d_cls.append(np.asarray(dcls).astype(np.int8))
                d_conf.append(np.asarray(dconf, np.float32)); d_tp.append(np.asarray(hit, bool))
                d_off.append(d_off[-1] + len(dconf)); g_off.append(g_off[-1] + len(g_cls[-1]))
        tmp = out[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, frame_id=np.array(fid), is_positive=np.array(is_pos), in_test_half=np.array(is_test),
            det_offset=np.array(d_off, np.int64), det_xyxy=np.concatenate(d_xyxy), det_cls=np.concatenate(d_cls),
            det_conf=np.concatenate(d_conf), det_matched=np.concatenate(d_tp),
            gt_offset=np.array(g_off, np.int64), gt_xyxy=np.concatenate(g_xyxy), gt_cls=np.concatenate(g_cls))
        os.replace(tmp, out); written.append(out)
        print("  %-22s %-8s %d frames, %d dets, %.0f s" % (run, v, len(fid), d_off[-1], time.time() - t0), flush=True)
    json.dump({"run": run, "ckpt": ckpt, "model": wpath, "model_sha256": sha(wpath), "views": views,
               "input": "%s/images/%s (original images)" % (TEST, os.environ.get("R1_TEST_SPLIT", "test")),
               "conf": 0.001, "nms_iou": 0.6, "imgsz": 640, "iou_match": SM.IOU_MATCH, "split_seed": SM.SPLIT_SEED,
               "n_positive": len(pos), "n_negative": len(neg), "angle_rule": "expanded canvas, zero fill, ellipse box refit",
               "files": [os.path.basename(x) for x in written]},
              open(os.path.join(OUT, "preds_%s__%s_provenance.json" % (run, ckpt)), "w"), indent=1)
    print("EXPORT_DONE %s %s" % (run, ckpt), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--all", action="store_true")
    ap.add_argument("--ckpt", default="last"); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-angles", action="store_true"); ap.add_argument("--tta", action="store_true")
    ap.add_argument("--views", default="", help="explicit comma-separated view list (overrides the defaults)")
    a = ap.parse_args()
    runs = a.runs
    if a.all:
        runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "*"))
                      if os.path.exists(os.path.join(d, "weights", "%s.pt" % a.ckpt)) and os.path.exists(os.path.join(d, "r1_run.json")))
    views = C4 + ([] if a.no_angles else G.angle_views(ANGLES)) + (["tta_c4"] if a.tta else [])
    if a.views: views = a.views.split(",")
    print("runs:", runs, "| views:", views, flush=True)
    for r in runs: export(r, a.ckpt, views, a.batch)

if __name__ == "__main__":
    main()
