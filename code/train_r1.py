"""train_r1.py -- one R1 run (PREREG_R1). Same recipe as paper_b/train_matched.py; only the split,
the epoch count (150), the architectures and the checkpoint schedule differ.

    python train_r1.py --arch fire_nano --arm base --seed 0
    python train_r1.py --verify-only   (checks the split and all three arms)

Runs go to ~/Norqobil/runs/r1/<arch>_<arm>_s<seed>/ with weights/{last,best,epoch060,epoch100}.pt
and r1_run.json (versions, list SHAs, whether the run was resumed). last.pt is the primary checkpoint.
"""
import argparse, json, os, shutil, sys
KIT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, KIT)
from train_matched import albumentations_for as _aug_matched, verify as _verify_matched

def albumentations_for(arm):
    """base / c4: exactly the lists of train_matched.py. rand: the same common list plus an
    arbitrary-angle rotation, uniform on [-180, 180] degrees, zero fill, boxes re-fitted with the
    'ellipse' rule (tighter than the bounding box of the rotated corners)."""
    if arm in ("base", "c4"):
        return _aug_matched(arm)
    import albumentations as A, cv2
    return [A.Rotate(limit=(-180, 180), border_mode=cv2.BORDER_CONSTANT, fill=0,
                     rotate_method="ellipse", crop_border=False, p=1.0)] + _aug_matched("base")

def verify(arm):
    if arm in ("base", "c4"):
        return _verify_matched(arm)
    # rand: boxes must follow the image. The 'ellipse' rule deliberately trims the corners of a rotated
    # rectangle, so pixel coverage is not the test. The gate is that the box is centred on the rotated
    # object (within 2 px), the object's centroid lies inside the box, and IoU >= 0.4.
    import numpy as np, ultralytics.data.augment as aug
    from ultralytics.utils.instance import Instances
    inst = aug.Albumentations(p=1.0, transforms=albumentations_for("rand"))
    if not getattr(inst, "contains_spatial", False):
        raise RuntimeError("rand arm: contains_spatial is False; boxes would not follow the image")
    for holder in (getattr(inst, "transform", None), inst):
        if hasattr(holder, "set_random_seed"):
            try: holder.set_random_seed(20260902); break
            except Exception: pass
    H, W = 160, 160; img = np.zeros((H, W, 3), np.uint8); img[50:80, 40:100] = 255
    worst_off, worst_iou, moved, n = 0.0, 1.0, 0, 60
    for _ in range(n):
        lab = {"img": img.copy(), "cls": np.array([[0]], np.float32),
               "instances": Instances(np.array([[70 / W, 65 / H, 60 / W, 30 / H]], np.float32),
                                      bbox_format="xywh", normalized=True)}
        out = inst(lab); oi = out["img"]; Ht, Wt = oi.shape[:2]
        if len(out["instances"].bboxes) == 0: raise RuntimeError("rand arm dropped the box")
        b = out["instances"].bboxes[0]
        cx, cy, bw, bh = b[0] * Wt, b[1] * Ht, b[2] * Wt, b[3] * Ht
        ys, xs = np.nonzero(oi[:, :, 0] > 127)
        ox, oy = xs.mean() + 0.5, ys.mean() + 0.5
        worst_off = max(worst_off, float(np.hypot(cx - ox, cy - oy)))
        inside = abs(ox - cx) <= bw / 2 and abs(oy - cy) <= bh / 2
        box = np.zeros((Ht, Wt), bool)
        box[max(int(cy - bh / 2), 0):int(np.ceil(cy + bh / 2)), max(int(cx - bw / 2), 0):int(np.ceil(cx + bw / 2))] = True
        obj = oi[:, :, 0] > 127
        worst_iou = min(worst_iou, (box & obj).sum() / (box | obj).sum())
        if not inside: raise RuntimeError("rand arm: object centroid outside its box")
        moved += not np.array_equal(oi, img)
    if worst_off > 2.0 or worst_iou < 0.4 or moved < n // 2:
        raise RuntimeError("rand arm gate failed: centre offset %.2f px, IoU %.3f, moved %d/%d" % (worst_off, worst_iou, moved, n))
    print("  rand arm  : box centre within %.2f px of object, IoU >= %.3f, rotated %d/%d" % (worst_off, worst_iou, moved, n))
    return True

R = os.environ.get("R1_HOME", os.path.expanduser("~/Norqobil"))
DATA = os.environ.get("R1_DATA", os.path.join(R, "data", "r1"))
TAG = os.environ.get("R1_LIST_TAG", "r1")
YAML = os.path.join(DATA, "lists", "%s.yaml" % TAG)
PROJECT = os.environ.get("R1_RUNS", os.path.join(R, "runs", "r1"))
EVAL_DIR = os.environ.get("R1_EVAL_DIR", os.path.join(DATA, "unified", "dfire", "images", "test"))
EXPECT_EVAL = int(os.environ.get("R1_EXPECT_EVAL", "4306"))
IMGSZ = 640
# Per-architecture recipe; within an architecture every arm and seed is identical.
RECIPES = {
    "fire_nano": dict(model=os.path.join(KIT, "fire_nano.yaml"), epochs=150, batch=16, optimizer="SGD",
                      lr0=0.01, momentum=0.937, keep=(60, 100)),        # from scratch
    "yolo11n":   dict(model="yolo11n.yaml", epochs=150, batch=16, optimizer="SGD",
                      lr0=0.01, momentum=0.937, keep=(60, 100)),        # from scratch
    "yolo11s":   dict(model="yolo11s.yaml", epochs=150, batch=16, optimizer="SGD",
                      lr0=0.01, momentum=0.937, keep=(60, 100)),        # from scratch; model-scale check
    "rtdetr_l":  dict(model="rtdetr-l.pt", epochs=50, batch=8, optimizer="AdamW",
                      lr0=1e-4, momentum=0.9, keep=(20, 35), amp=False),  # COCO-pretrained, fine-tuned;
                      # amp off: the first attempt (amp on) went to NaN loss at epoch 4 (Amendment 2)
}
MODELS = RECIPES

def check_split():
    import hashlib
    man = json.load(open(os.path.join(DATA, "lists", "%s_split_manifest.json" % TAG)))
    for s in ("train", "val"):
        h = hashlib.sha256(open(os.path.join(DATA, "lists", "%s_%s.txt" % (TAG, s)), "rb").read()).hexdigest()
        if h != man["list_sha256"][s]:
            raise RuntimeError("%s_%s.txt changed since make_r1_split.py wrote it" % (TAG, s))
    stem = lambda p: os.path.splitext(os.path.basename(p.strip()))[0]
    tr = {stem(l) for l in open(os.path.join(DATA, "lists", "%s_train.txt" % TAG)) if l.strip()}
    va = {stem(l) for l in open(os.path.join(DATA, "lists", "%s_val.txt" % TAG)) if l.strip()}
    ev = {stem(f) for f in os.listdir(EVAL_DIR)}
    gone = {r["path"] for r in man["removed"]}
    keep = {l.strip() for s in ("train", "val") for l in open(os.path.join(DATA, "lists", "%s_%s.txt" % (TAG, s))) if l.strip()}
    if keep & gone: raise RuntimeError("%d removed images are still listed" % len(keep & gone))
    for a, b, m in ((tr, ev, "train/eval"), (va, ev, "val/eval"), (tr, va, "train/val")):
        if a & b: raise RuntimeError("%s name overlap: %d" % (m, len(a & b)))
    if len(ev) != EXPECT_EVAL: raise RuntimeError("eval has %d frames, expected %d" % (len(ev), EXPECT_EVAL))
    print("  split     : train %d, val %d, eval %d, disjoint; list SHAs match manifest" % (len(tr), len(va), len(ev)))
    return man["list_sha256"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(MODELS)); ap.add_argument("--arm", choices=["base", "c4", "rand"])
    ap.add_argument("--seed", type=int); ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    print("pre-flight", flush=True)
    try:
        shas = check_split(); verify(a.arm or "c4")
        if a.verify_only and not a.arm: verify("base"); verify("rand")
    except Exception:
        import traceback; traceback.print_exc(); sys.exit("ABORT: pre-flight failed. Nothing was trained.")
    if a.verify_only: print("VERIFY_ONLY_DONE"); return
    if not (a.arch and a.arm and a.seed is not None): sys.exit("ABORT: --arch --arm --seed required")

    name = "%s_%s_s%d" % (a.arch, a.arm, a.seed); d = os.path.join(PROJECT, name)
    rc_ = RECIPES[a.arch]; EPOCHS = rc_["epochs"]
    last, rc = os.path.join(d, "weights", "last.pt"), os.path.join(d, "results.csv")
    done = max(0, sum(1 for l in open(rc) if l.strip()) - 1) if os.path.exists(rc) else 0
    if os.path.exists(last) and done >= EPOCHS:
        print("SKIP %s (%d epochs recorded)\nTRAIN_DONE %s" % (name, done, name)); return

    import ultralytics, torch, albumentations
    from ultralytics import YOLO
    def keep_epochs(trainer):
        ep = trainer.epoch + 1
        if ep in rc_["keep"] and os.path.exists(trainer.last):
            shutil.copy2(trainer.last, os.path.join(os.path.dirname(trainer.last), "epoch%03d.pt" % ep))

    def nan_guard(trainer):
        import math
        t = trainer.tloss
        vals = t.tolist() if hasattr(t, "tolist") else [t]
        vals = vals if isinstance(vals, list) else [vals]
        if any(not math.isfinite(float(x)) for x in vals):
            raise RuntimeError("NaN/inf training loss at epoch %d -- run stopped (%s)" % (trainer.epoch + 1, name))

    resumed = os.path.exists(last) and 0 < done < EPOCHS
    os.makedirs(PROJECT, exist_ok=True); os.chdir(PROJECT)           # any auto-downloads land in Norqobil
    if resumed:
        print("RESUME %s from last.pt after %d/%d epochs" % (name, done, EPOCHS), flush=True)
        m = YOLO(last); m.add_callback("on_model_save", keep_epochs); m.train(resume=True)
    else:
        if a.arch == "rtdetr_l":
            from ultralytics import RTDETR; m = RTDETR(rc_["model"])
        else:
            m = YOLO(rc_["model"])
        m.add_callback("on_model_save", keep_epochs); m.add_callback("on_train_epoch_end", nan_guard)
        m.train(amp=rc_.get("amp", True), data=YAML, epochs=EPOCHS, imgsz=IMGSZ, batch=rc_["batch"], seed=a.seed, deterministic=True,
                cos_lr=False, lr0=rc_["lr0"], momentum=rc_["momentum"], optimizer=rc_["optimizer"],
                patience=0, workers=8,
                name=name, project=PROJECT, exist_ok=True, verbose=False,
                fliplr=0.5, flipud=0.0, degrees=0.0, augmentations=albumentations_for(a.arm))
    if not os.path.exists(last): sys.exit("ABORT: %s missing after training" % last)
    info = {"name": name, "recipe": {k: v for k, v in rc_.items()}, "arch": a.arch, "arm": a.arm, "seed": a.seed, "epochs": EPOCHS, "resumed": resumed,
            "split_list_sha256": shas, "ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "albumentations": albumentations.__version__, "primary_checkpoint": "weights/last.pt",
            "kept": sorted(f for f in os.listdir(os.path.join(d, "weights")))}
    prev = os.path.join(d, "r1_run.json")
    if resumed and os.path.exists(prev): info["previous"] = json.load(open(prev))
    json.dump(info, open(prev, "w"), indent=1)
    print("TRAIN_DONE %s -> %s" % (name, last))

if __name__ == "__main__":
    main()
