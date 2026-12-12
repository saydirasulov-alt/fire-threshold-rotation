#!/usr/bin/env python
"""train_matched.py -- both arms of the symmetry comparison, on one recipe that differs in one thing.

An audit of the published arms found four differences between them, only one of which was intended:

  augmentation   baseline: fliplr only          symmetry arm: fliplr + rotation      <- intended
  training data  29,716 images                  31,280 images
  validation     val_fairbase.txt, disjoint     dfire train+test, which CONTAINS all
                 from the evaluation frames     4,306 evaluation frames
  optimiser      SGD, momentum 0.937            auto, which resolved to MuSGD, momentum 0.9

The validation difference is the serious one: the symmetry arm's checkpoint was selected by
validation score on the data the paper then evaluates on. The others are ordinary confounds, but
together they mean the trade-off reported in Section 4.4 cannot be attributed to the augmentation,
which is the paper's central comparison.

This script trains either arm from a single recipe. The only branch is the augmentation. Everything
else -- data, validation split, optimiser, schedule, seed handling -- is shared by construction
rather than by two scripts happening to agree.

    python paper_b/train_matched.py --arm base --seed 0
    python paper_b/train_matched.py --arm c4   --seed 0
    python paper_b/train_matched.py --verify-only

A note on epochs. Every existing run reached its best validation score at the final epoch, climbing
at about +0.00125 mAP50 per epoch, so 60 epochs is not convergence for either arm. EPOCHS is exposed
so that a longer matched pair can be run to check that the ordering between arms does not depend on
where training was stopped.
"""
import argparse, os, sys

EPOCHS = int(os.environ.get("MATCHED_EPOCHS", "60"))
IMGSZ, BATCH, LR0, MOMENTUM = 640, 16, 0.01, 0.937
DATA = "data/unified/lodo_holdout_dfire_matched.yaml"
PROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "runs", "detect", "runs", "rp")


def albumentations_for(arm):
    """Ultralytics' default albumentations list, plus an exact right-angle rotation for the C4 arm.

    The defaults are reproduced rather than omitted because passing `augmentations` REPLACES the
    library's list. Both arms therefore get an identical list; the C4 arm gets one extra entry.

    RandomRotate90 draws its quarter-turn count uniformly from {0,1,2,3}, so p=1.0 is a uniform draw
    over C4. p=0.75 is not: it gives the identity 43 per cent of the time, measured.
    """
    import albumentations as A
    common = [A.Blur(p=0.01), A.MedianBlur(p=0.01), A.ToGray(p=0.01), A.CLAHE(p=0.01),
              A.RandomBrightnessContrast(p=0.0), A.RandomGamma(p=0.0),
              A.ImageCompression(quality_range=(75, 100), p=0.0)]
    # base and noflip share this list exactly; they differ only in the fliplr probability the
    # trainer applies, which is not an albumentation.
    return ([A.RandomRotate90(p=1.0)] + common) if arm == "c4" else common


def verify(arm="c4"):
    """Prove labels travel with the image through Ultralytics' own wrapper, and prove the base arm's
    list contains no spatial transform so the two differ only as intended.

    TWO FAULTS WERE FOUND HERE ON 4 SEPTEMBER, after this gate refused mbase_s2_e150.

    (1) The draw test ran on the C4 pipeline regardless of which arm was being trained, because the
        parameter defaulted to "c4" and main() called verify() with no argument. So a BASE run was
        refused on a property of the C4 pipeline -- and the base pipeline contains no spatial
        transform at all, so it cannot desynchronise a box from its image in the first place. The
        arm under test is now passed in, and the base arm gets the stronger check that suits it:
        the pipeline must leave the box EXACTLY where it found it.

    (2) The draws were not seeded, despite a comment added on 2 September saying they were.
        albumentations 2.x does not take its randomness from numpy's or Python's global generators,
        so np.random.seed and random.seed do nothing to it; three identical invocations within five
        seconds returned analytic IoU 1.0000, 0.9014 and 1.0000. The seed is now set through
        albumentations' own interface, and if that interface is absent the gate SAYS the draws are
        unseeded rather than claiming otherwise.

    The global np.random.seed and random.seed calls below are kept even though they do not reach
    albumentations: mbase_s0, mc4_s0 and mbase_s1 were trained with them in place, and removing them
    could change data ordering in the runs that follow. A matched comparison cannot have the later
    runs differ from the earlier ones in anything.
    """
    import numpy as np
    import ultralytics.data.augment as aug
    from ultralytics.utils.instance import Instances

    base = aug.Albumentations(p=1.0, transforms=albumentations_for("base"))
    if getattr(base, "contains_spatial", False):
        raise RuntimeError("the base arm's transform list contains a spatial transform; the two "
                           "arms would then differ in more than the rotation")
    c4 = aug.Albumentations(p=1.0, transforms=albumentations_for("c4"))
    if not getattr(c4, "contains_spatial", False):
        raise RuntimeError("contains_spatial is False for the C4 arm, so Ultralytics will not pass "
                           "boxes to albumentations and the rotation would desynchronise images "
                           "from their labels. Refusing to train.")
    # The draw test runs on the arm being trained, not always on C4.
    inst = c4 if arm == "c4" else base
    # Seed through albumentations' own interface. numpy's and Python's global seeds do not reach it.
    seeded = False
    for holder in (getattr(inst, "transform", None), inst):
        if hasattr(holder, "set_random_seed"):
            try:
                holder.set_random_seed(20260902)
                seeded = True
                break
            except Exception:                                    # noqa: BLE001
                pass
    names = [t.__class__.__name__ for t in c4.transform.transforms]
    if "RandomRotate90" not in names:
        raise RuntimeError("RandomRotate90 absent from the composed pipeline: %s" % names)

    # WHAT THIS TEST MEASURES, and what it used to measure by accident.
    #
    # The question is whether a box still describes the same object after the image is rotated. The
    # first version answered it by rasterising the reported box to an integer pixel mask and
    # intersecting that with the white rectangle. On a 50x30 box in a 160x96 canvas, half a pixel of
    # rounding on each edge costs several per cent of IoU on its own, and the statistic reported was
    # the MINIMUM over 60 UNSEEDED draws -- a random variable whose lower tail was being compared
    # against a fixed 0.97.
    #
    # On 2 September that guard aborted a 51-hour job at 0.947. paper_sym/diagnose_verify.py then
    # measured both quantities over 20 replicates of 60 draws: the rasterised minimum ranged
    # 0.9787 to 1.0000, while the ANALYTIC IoU -- the reported box against the tight box around the
    # white pixels, no rasterisation -- was 1.0000 in all 1200 draws. Ultralytics was 8.4.83 as the
    # manuscript states, albumentations 2.0.8, so nothing had drifted. The labels were following the
    # image exactly; the guard was measuring quantisation.
    #
    # So the fatal criterion is now the analytic one, which is what "labels follow the image"
    # actually means. The rasterised figure is still computed and printed, because it is the number
    # eight historical logs recorded and a reader comparing them should see it -- but it no longer
    # aborts a run. The threshold was NOT relaxed: it was replaced by a measurement of the right
    # thing. The draws are seeded so the guard gives the same answer twice.
    H, W = 96, 160
    img = np.zeros((H, W, 3), np.uint8)
    img[10:40, 20:70] = 255
    xc, yc, bw, bh = 45 / W, 25 / H, 50 / W, 30 / H
    worst, worst_analytic, moved, n = 1.0, 1.0, 0, 60
    np.random.seed(20260902)
    import random as _random
    _random.seed(20260902)
    for _ in range(n):
        labels = {"img": img.copy(), "cls": np.array([[0]], np.float32),
                  "instances": Instances(np.array([[xc, yc, bw, bh]], np.float32),
                                         bbox_format="xywh", normalized=True)}
        out = inst(labels)
        oi, b = out["img"], out["instances"].bboxes[0]
        Ht, Wt = oi.shape[:2]
        x0, y0 = int(round((b[0] - b[2] / 2) * Wt)), int(round((b[1] - b[3] / 2) * Ht))
        x1, y1 = int(round((b[0] + b[2] / 2) * Wt)), int(round((b[1] + b[3] / 2) * Ht))
        pred = np.zeros(oi.shape[:2], bool)
        pred[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
        truth = oi[:, :, 0] > 127
        worst = min(worst, (pred & truth).sum() / max((pred | truth).sum(), 1))
        # the same comparison without rasterising anything: the reported box against the tight
        # axis-aligned box around the white pixels, both in normalised coordinates
        ys, xs = np.nonzero(truth)
        if len(xs):
            tx0, tx1 = xs.min() / Wt, (xs.max() + 1) / Wt
            ty0, ty1 = ys.min() / Ht, (ys.max() + 1) / Ht
            px0, px1 = b[0] - b[2] / 2, b[0] + b[2] / 2
            py0, py1 = b[1] - b[3] / 2, b[1] + b[3] / 2
            ixw = max(0.0, min(tx1, px1) - max(tx0, px0))
            iyw = max(0.0, min(ty1, py1) - max(ty0, py0))
            inter = ixw * iyw
            union = (tx1 - tx0) * (ty1 - ty0) + (px1 - px0) * (py1 - py0) - inter
            worst_analytic = min(worst_analytic, inter / union if union > 0 else 0.0)
        else:
            worst_analytic = 0.0
        if (Ht, Wt) != (H, W) or not np.array_equal(oi, img):
            moved += 1
    if worst_analytic < 0.99:
        raise RuntimeError("labels did not follow the image on the %s arm: worst analytic IoU %.4f "
                           "over %d %s draws (rasterised %.4f). Rounding cannot explain it. If the "
                           "draws are unseeded, re-run before treating one refusal as a fact about "
                           "the pipeline." % (arm, worst_analytic, n,
                                              "seeded" if seeded else "UNSEEDED", worst))
    if arm == "c4" and moved < n // 4:
        raise RuntimeError("rotation fired on only %d of %d draws" % (moved, n))
    if arm != "c4" and moved:
        raise RuntimeError("the base arm's pipeline moved the image on %d of %d draws; it contains "
                           "no spatial transform and must leave the frame untouched" % (moved, n))
    print("  base arm  : %s (no spatial transform)"
          % " -> ".join(t.__class__.__name__ for t in base.transform.transforms))
    print("  C4 arm    : %s" % " -> ".join(names))
    print("  box/image : arm=%s  worst analytic IoU %.4f (fatal below 0.99); worst rasterised "
          "%.4f (reported only, quantisation-bound); %d %s draws; transform fired %d/%d"
          % (arm, worst_analytic, worst, n, "seeded" if seeded else "UNSEEDED", moved, n))
    return True


def check_split(data_yaml):
    """Refuse to train on a split whose validation set overlaps the evaluation frames. This is the
    fault the audit found, and it is cheap enough to test on every single run."""
    import yaml
    cfg = yaml.safe_load(open(data_yaml))

    def names(entry):
        out = set()
        for e in (entry if isinstance(entry, list) else [entry]):
            if os.path.isdir(e):
                out |= {os.path.splitext(f)[0] for f in os.listdir(e)}
            elif os.path.exists(e):
                out |= {os.path.splitext(os.path.basename(l.strip()))[0]
                        for l in open(e) if l.strip()}
        return out

    tr, va = names(cfg["train"]), names(cfg["val"])
    lbl = "data/unified/dfire/labels/test"
    ev = {f[:-4] for f in os.listdir(lbl) if f.endswith(".txt")}

    # An unreadable path yields an empty set, and an empty set is disjoint from everything, so the
    # overlap test below would pass while checking nothing. That is the same silent-pass failure
    # this whole file exists to prevent, so the sets are required to be non-empty first.
    for nm, st in (("train", tr), ("val", va), ("eval", ev)):
        if not st:
            raise RuntimeError("the %s list resolved to zero images. Either the path in %s is wrong "
                               "or it is not readable from here; either way the leakage check "
                               "cannot run. Refusing to train." % (nm, data_yaml))
    for a, b, msg in ((tr, ev, "training set overlaps the evaluation frames"),
                      (va, ev, "validation set overlaps the evaluation frames, so the checkpoint "
                               "would be selected on the test data"),
                      (tr, va, "training and validation sets overlap")):
        if a & b:
            raise RuntimeError("%s: %d frames in common. Refusing to train." % (msg, len(a & b)))
    print("  split     : train %d, val %d, eval %d, pairwise disjoint" % (len(tr), len(va), len(ev)))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["base", "c4", "noflip"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    print("pre-flight checks", flush=True)
    try:
        check_split(a.data)
        verify(a.arm if a.arm else "c4")
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit("ABORT: pre-flight failed. Nothing was trained.")
    print("  verified\n", flush=True)
    if a.verify_only:
        print("VERIFY_ONLY_DONE"); return
    if a.arm is None or a.seed is None:
        sys.exit("ABORT: --arm and --seed are required unless --verify-only")

    # A run name suffix, so a longer schedule can be trained without touching, overwriting or
    # skipping the 60-epoch runs the current manuscript reports. Empty by default: with MATCHED_TAG
    # unset this line produces exactly the name it always did, so nothing already published moves.
    name = "m%s_s%d%s" % (a.arm, a.seed, os.environ.get("MATCHED_TAG", ""))
    wp = os.path.join(PROJECT, name, "weights", "best.pt")
    rc = os.path.join(PROJECT, name, "results.csv")

    # 2026-09-04: the skip used to be `best.pt exists`, which is not the same question as
    # "this run finished". Ultralytics writes best.pt on the first epoch that improves, so an
    # INTERRUPTED run has one too. mc4_s1_e150 was killed by the runner's 30-hour cap at epoch
    # 84 of 150; when paper_sym/b8_driver.py correctly re-emitted it, this line reported
    # TRAIN_DONE and the run stayed frozen at 84 epochs -- a silently truncated arm inside a
    # 150-epoch comparison, which is exactly the class of fault the rest of this file guards
    # against. Completeness is now measured the way the driver and the queue guard already
    # measure it: epochs actually recorded in results.csv. The 60-epoch runs the manuscript
    # reports have 60 rows and are still skipped, so nothing published moves.
    def epochs_recorded(path):
        try:
            with open(path) as fh:
                return max(0, sum(1 for line in fh if line.strip()) - 1)
        except OSError:
            return 0

    if os.path.exists(wp) and epochs_recorded(rc) >= a.epochs:
        print("SKIP %s (%d/%d epochs recorded)" % (name, epochs_recorded(rc), a.epochs))
        print("TRAIN_DONE %s" % name); return
    if os.path.exists(wp):
        print("RESTART %s: best.pt exists but only %d of %d epochs are recorded, so the run was "
              "interrupted. There is no usable mid-run checkpoint; training starts again at "
              "epoch 1." % (name, epochs_recorded(rc), a.epochs), flush=True)

    from ultralytics import YOLO
    m = YOLO("configs/fire_nano.yaml")
    m.train(data=a.data, epochs=a.epochs, imgsz=IMGSZ, batch=BATCH, seed=a.seed,
            cos_lr=False, lr0=LR0, momentum=MOMENTUM, optimizer="SGD", patience=0,
            name=name, project=PROJECT, exist_ok=True, verbose=False,
            # PREREG_E1: the noflip arm drops the horizontal flip and changes nothing else, so
            # that on THAT arm the horizontal flip becomes untaught while remaining
            # letterbox-preserving and up-down-preserving -- the element no member of D_4
            # provides, and the one the manuscript says it does not run.
            fliplr=(0.0 if a.arm == "noflip" else 0.5), flipud=0.0, degrees=0.0,
            augmentations=albumentations_for(a.arm))

    if not os.path.exists(wp):
        sys.exit("ABORT: training finished but %s does not exist" % wp)
    print("TRAIN_DONE %s -> %s" % (name, wp))


if __name__ == "__main__":
    main()
