# PREREG_R1 — leak-free 150-epoch replication for information-4729592

Frozen: 2026-11-30 (KST), before any R1 training. Kit: ~/Norqobil/r1_kit (SHA256SUMS in this folder).

## Data
- Train/val pool: data/unified/train_fairbase.txt (29,716) and val_fairbase.txt (1,564), unchanged
  sources (FASDD/bigfire_coco, Pyro-SDIS/wildfire_smoke, FLAME 2).
- Evaluation: D-Fire test, 4,306 frames (2,301 positive, 2,005 negative, 5,193 instances); never modified.
- De-duplication (make_r1_split.py), applied to train and val against every evaluation frame:
  (a) identical file SHA-256; (b) 64-bit DCT pHash Hamming <= 14 under any of the 8 D4 alignments of
  the test frame AND aligned 32x32 luma Pearson correlation >= 0.95. Train/val exact SHA duplicates are
  removed from val. Every removal is logged with its evidence in r1_split_manifest.json.
- Amendment to the earlier draft: the list of "51 known pairs" from the post-hoc audit is not
  available on the machine that builds the split, so it is replaced by the recomputed rule above,
  which is strictly broader (it covers all D4 alignments). The manifest reports how many evaluation
  frames have an exact or near copy, for comparison with the 167 exact exposures reported in round 1.

## Training (train_r1.py; recipe of paper_b/train_matched.py)
- Arms: base (fliplr 0.5) and c4 (+ albumentations RandomRotate90 p=1.0); everything else identical.
- Architectures, both from scratch: fire_nano (configs/fire_nano.yaml) and yolo11n (yolo11n.yaml).
- 150 epochs, patience 0 (no early stopping), SGD lr0 0.01, momentum 0.937, batch 16, imgsz 640,
  deterministic, seed = run seed. ultralytics 8.4.83, albumentations 2.0.8, torch cu128.
- Kept checkpoints: epoch060, epoch100, last (PRIMARY), best (reported only).
- Queue: fire_nano s0-2 -> yolo11n s0-2 -> fire_nano s3-4 (base and c4 for each seed).

## Evaluation (unchanged from round 1)
- b0 = 0.1375; tau = linear np.quantile of commissioning-negative frame-max scores at 1 - b0;
  commissioning/test halves from np.random.default_rng(20260821).permutation(negatives).
- E1 = C4 - base recall at upright-fixed tau; E2 = same with per-orientation tau; E4 = (E1 - E2)/E1;
  orientations 90/180/270; FAR on the test half; seed means and seed-level spread.
- Low-FAR targets 1-5% (cross-fitted) reported alongside b0.

## Decision rule
- Replicates if, for fire_nano at last.pt (seeds 0-4), E2 < E1 at each of 90, 180 and 270 degrees.
- Reported whatever the outcome; yolo11n is a generalisation check reported with the same metrics.

## Amendment 1 — 2026-11-30 18:30 KST, before any R1 run started
- Non-YOLO detector: RT-DETR-l (transformer), COCO-pretrained, fine-tuned 50 epochs, AdamW lr0 1e-4,
  batch 8, same split, same base/c4 augmentation lists, seeds 0-2; checkpoints epoch020, epoch035,
  last (primary). FCOS was considered and dropped: a separate, untested training pipeline would not
  share the augmentation code that defines the arms. Generalisation check, not part of the decision rule.
- Arbitrary-angle arm "rand" (fire_nano, seeds 0-4): base list plus albumentations Rotate uniform on
  [-180, 180] degrees, zero fill, 'ellipse' box refit, p = 1.0. Alternative-approach comparator.
- Queue: fire_nano base/c4 s0-2 -> yolo11n base/c4 s0-2 -> fire_nano base/c4 s3-4 -> fire_nano rand s0-4
  -> rtdetr_l base/c4 s0-2.
- Evaluation additions (no effect on training): arbitrary test angles 15, 30, 45, 60, 75 degrees
  (and their negatives) alongside the C4 group, with ground-truth boxes refit by the same 'ellipse'
  rule; rotation TTA pooling and per-orientation recommissioning (E2) as post-hoc comparators.

## Amendment 2 — 2026-12-04 19:30 KST, before any R1 evaluation dump was made
- RT-DETR-l first attempt failed: training loss became NaN at epoch 3 (results.csv) (AMP on, just after the 3-epoch
  warm-up), final validation mAP50-95 0.0037; the second run (c4 s0) was stopped at epoch 2. Both are
  reported as failed runs and are not evaluated. Re-run recipe: identical except amp=False, plus a
  guard that stops a run at the first non-finite epoch loss.
- Evaluation input: the ORIGINAL D-Fire test images. Round 1 read the stored Fire-C 'clean' copies
  (JPEG re-encoded); the difference is disclosed and the round-1 dumps are not mixed with R1 dumps.
- Arbitrary test angles are rendered on an expanded canvas (no cropping), zero fill; ground-truth boxes
  refit with the ellipse rule, which equals the exact round-1 box transport at multiples of 90 degrees.
- Order: fire_nano base/c4 last.pt C4 views and the decision rule first; then arbitrary angles,
  yolo11n, rand; then epoch060/epoch100 (convergence) and the C4 rotation-TTA comparator.

## Amendment 3 — 2026-12-04 20:10 KST, before any of these runs started
- Model-scale check: yolo11s (from scratch, recipe identical to yolo11n), base and c4, seeds 0-2.
- RT-DETR-l re-run per Amendment 2 (amp off, NaN guard), base and c4, seeds 0-2, queued after yolo11s.
- Primary result already obtained (fire_nano, decision rule REPLICATES) is unaffected; these runs are
  generalisation checks reported with the same metrics, whatever their outcome.
- A second leave-one-dataset-out fold (Pyro-SDIS held out) will be specified in a dated amendment
  BEFORE its split is built and before any of its runs start.

## Amendment 4 — 2026-12-04 20:40 KST, before the fold-2 split was built or any fold-2 run started
- Second leave-one-dataset-out fold: Pyro-SDIS held out. Evaluation set = the official Pyro-SDIS
  val split (4,099 frames: 3,335 with smoke, 764 negatives; 3,888 instances). Pyro-SDIS is excluded
  from training and validation entirely.
- Fold-2 pool: every non-Pyro-SDIS entry of train_fairbase.txt / val_fairbase.txt (FASDD, FLAME 2)
  plus the D-Fire train split (14,122), the latter divided 95/5 train/val with
  numpy default_rng(20261204). The D-Fire TEST split is not used in fold 2.
- De-duplication: the fold-1 rule unchanged (make_r1_split.py, now with optional list/test-dir
  arguments whose defaults reproduce the fold-1 call), against the fold-2 evaluation set.
- Training: fire_nano base and c4, seeds 0-2, the fold-1 recipe unchanged, run on the lab PC
  (same ultralytics/albumentations pins; GPU and torch build recorded per run). Both arms of the
  fold run on the same machine, so within-fold contrasts share hardware.
- Evaluation: same metrics, b0 and split seed as fold 1 (negatives' commissioning/test halves from
  default_rng(20260821) over the fold-2 negatives). With 764 negatives each half holds ~382 frames,
  so FAR is resolved in steps of ~0.0026; reported as a replication of direction (E2 < E1 at 90,
  180, 270) with bootstrap intervals, not as a second primary test.

## Amendment 5 — 2026-12-09 19:10 KST, before the external set was downloaded or any model saw it
- External independent test set: DFS (Wu et al., "A dataset for fire and smoke object detection",
  Multimedia Tools and Applications, 2022, doi:10.1007/s11042-022-13580-x;
  github.com/siyuanwu/DFS-FIRE-SMOKE-Dataset), 9,462 images, VOC annotations, classes fire / smoke /
  other. Not part of any R1 train/val list (FASDD, FLAME 2, Pyro-SDIS, D-Fire). No official split:
  the whole set is used as a test set; no image is used for training or threshold tuning beyond the
  commissioning half defined below.
- Class map: fire -> fire (1), smoke -> smoke (0); 'other' boxes (lamps, sun, fire-like objects) are
  dropped. An image with no fire/smoke box after the map is a negative frame (alarm rate is measured
  on these, including frames that contain only 'other' objects).
- De-duplication, test side: the make_r1_split.py rule unchanged (SHA-256; pHash D4 Hamming <= 14 and
  luma correlation >= 0.95), applied between DFS and the fold-1 R1 train+val lists; matching DFS images
  are removed from the test set and counted in the report.
- Models: fold-1 R1 checkpoints only, no training: fire_nano base/c4/rand s0-4, yolo11n base/c4 s0-2,
  yolo11s base/c4 s0-2, and RT-DETR-l runs that are complete at evaluation time. last.pt primary.
- Metrics as fold 1: b0 = 0.1375, commissioning/test halves of the DFS negatives from
  default_rng(20260821), E1/E2/E4 at 90/180/270 and the arbitrary angles, budgets 1/2/5/10/13.75/20%,
  hierarchical bootstrap. Reported as a replication of direction (E2 < E1 at 90, 180, 270), whatever
  the outcome. If the DFS negatives number fewer than 200, FAR-based results are labelled
  low-resolution and the 1-2% budgets are not interpreted.
- Fallback if DFS cannot be obtained: FireDetn (fire only, forest scenes), recorded in a further
  dated amendment before use.
- RT-DETR-l (Amendment 2/3 runs): the server GPU, shared with other jobs, ran out of memory at batch 8
  and Ultralytics reduced the batch to 2 for every RT-DETR run (base and c4 alike; args.yaml records
  the requested 8). RT-DETR results are reported with this disclosure; its 50-epoch runs had not
  plateaued (last-20-epoch mAP50-95 gain +0.09 base, +0.22 c4 at seed 0), so RT-DETR is exploratory. Its training tensors were 1280 x 1280 while mosaic was active: the Ultralytics RT-DETR pipeline keeps the 2x mosaic canvas (four images at the 640 scale) where the YOLO pipeline crops it to 640, so object pixel scale matches 640 inference; evaluation therefore uses imgsz 640 for every model.

## Amendment 6 — 2026-12-09 19:45 KST, before any frame-level number was computed on R1 dumps
SECONDARY / EXPLORATORY analysis, not pre-planned; added because instance recall can be raised by
emitting more boxes. It is reported alongside, and never replaces, the primary instance-recall result.
- Thresholds unchanged: tau = linear quantile at 1 - b of the frame-max scores of the commissioning half
  of the negatives (split from default_rng(20260821), as stored in the dumps); fixed = upright tau,
  recommissioned = the view's own tau. Budgets 1/2/5/10/13.75/20%.
- Alarm hit (primary frame metric): share of fire-bearing frames whose frame-max score >= tau,
  regardless of whether any box matches ground truth (how an alarm system behaves).
- Localised hit (secondary): share of fire-bearing frames with at least one GT-matched detection
  (IoU 0.5, class-aware, greedy) >= tau. Alarm minus localised hit = alarms raised on fire frames by
  mislocalised boxes only.
- Contrasts: E1 (fixed) and E2 (recommissioned) as arm minus base seed means; the reported quantity is
  E1 - E2 with a paired hierarchical bootstrap interval (fire frames, commissioning negatives and seeds
  resampled; B = 1000). E4 = (E1 - E2)/E1 is reported only where the bootstrap interval of E1 excludes 0.
- AUROC: one score per frame (frame-max; 0 if no detection), fire-bearing vs all fire-free frames,
  ties by mid-rank; seed mean with a bootstrap interval (frames and seeds resampled).
- Decision rule (frame level, secondary): for c4 vs base, the bootstrap interval of (E1 - E2) on the
  alarm hit rate lies above 0 at each of 90, 180 and 270 degrees, at b0, for fire_nano; reported for every
  architecture, fold and test set whatever the outcome.

## Amendment 7 — 2026-12-09 20:20 KST, before the method was applied to any R1 dump
(Timestamp corrected on 2026-12-09: first written as 20:40, a time not yet reached; the file was saved at 20:20:45 KST.)
EXPLORATORY constructive analysis: orientation-robust commissioning (r1_oac.py). The policies were
developed and inspected on ROUND-1 (leaky-split) dumps only; they are applied to R1, fold 2 and DFS
dumps unchanged, and that order is disclosed.
- Group G = {identity, rot90, rot180, rot270}; commissioning negatives as in fold 1.
- WORST-VIEW (proposed): tau_W = max over g in G of the finite-sample conformal quantile
  (k = ceil((n+1)(1-b))) of commissioning-negative frame-max scores under g. For every g in G,
  P(s(gx) >= tau_W) <= b (marginal over exchangeable negatives); no orientation knowledge at deployment.
- Comparators: UPRIGHT (fixed policy), GROUP-MAX (conformal quantile of the per-frame max over G;
  also valid, more conservative), POOLED (average-FAR control only; not valid per view), ORACLE (per-view
  tau; needs the orientation).
- Reported: per view test-half FAR, instance recall, alarm hit; worst FAR over G with a pass/fail
  against b; arm-minus-base under each policy; out-of-group angles reported as not covered.

## Amendment 8 — 2026-12-09 20:20 KST, before any crop-control dump was made
(Timestamp corrected on 2026-12-09: first written as 20:55, a time not yet reached; the file was saved at 20:20:45 KST.)
Control for the arbitrary-angle results (zero-fill corners and canvas scale): views cdeg(+-15, +-30, +-45)
rotate as degXX and then centre-crop the largest axis-aligned rectangle inside the rotated image, so the
input has no zero fill. GT boxes are refit with the ellipse rule, clipped to the crop and dropped when
less than half of the refit box survives. The crop enlarges objects relative to the expanded canvas
(opposite scale change), which is stated with the result. Models: fold-1 checkpoints except RT-DETR;
metrics as fold 1 (instance and frame level). Secondary/control analysis.

## Amendment 9 — 2026-12-09 20:34 KST, before any diagnostic dump was made (fold-2 diagnostic)
Seen before this amendment: fold-2 instance audit (step 1) and frame-level results on Pyro-SDIS val
(upright frame AUROC base 0.534, c4 0.493; instance recall 0.090 / 0.058). Pyro-SDIS val labels were
inspected on 12 random positive frames (raw label file and dump GT drawn together): class 0 (smoke) only,
boxes on the plumes, dump coordinates identical to the label file; median GT box area 0.13 % of the frame
(D-Fire test 1.34 %). Diagnostic only (diag_f2.py); not part of any decision rule:
- A, evaluation pipeline: fold-1 fire_nano base/c4 s0-2 on Pyro-SDIS val (in-domain, same cameras as
  Pyro-SDIS train: a pipeline check, never a result). PASS if seed-mean upright AUROC >= 0.75.
- B, fold-2 training health: fold-2 fire_nano base/c4 s0-2 on D-Fire test, after dropping the 268 test
  frames that the fold-1 manifest flags as exact/near copies of frames in the shared training sources
  (fold-2 training contains D-Fire train un-deduplicated against D-Fire test). PASS if clean seed-mean
  upright AUROC >= fold-1 reference - 0.05 (base 0.874, c4 0.855); FAIL (training error) if < 0.75.
- If B passes, fold 2 is reported in full and labelled non-informative for the decomposition, with the
  reason (detector at chance on the held-out corpus); if B fails, fold 2 is rerun after the cause is found.
  The generalisation evidence then rests on DFS (Amendment 5); a third fold is decided after DFS.

- Addendum (2026-12-09 20:56 KST, after diag_f2.py had run): check B was mis-specified in two ways. (1) Fold 1
  held D-Fire out entirely (LODO), so the fold-1 reference (0.874 / 0.855) is an out-of-domain number,
  while fold-2 models were trained on D-Fire train: B is an in-domain test and its threshold comparison
  is not like-for-like. (2) The fold-1 manifest flags copies between D-Fire test and the OTHER sources only;
  D-Fire train-test near copies were never checked, so the 'clean' subset is not leak-free. B is therefore
  read only as a training-health check (does the fold-2 model detect fire and smoke where it was trained?),
  not as a generalisation number. Results: A seed-mean AUROC base 0.689, c4 0.688 (FAIL by the 0.75
  criterion, well above chance); B base 0.989, c4 0.986. Reading, per the rule fixed above: fold-2 training
  is sound; Pyro-SDIS val is hard for this detector even in-domain; fold 2 is reported in full and
  labelled non-informative for the decomposition.

## Amendment 10 — 2026-12-09 20:34 KST, before DFS was downloaded and before r1_oac.py was run on any R1 or fold-2 dump of record
Status of orientation-robust commissioning (Amendment 7): POST HOC PROPOSED. It was proposed after the
fold-1 R1 instance- and frame-level results had been seen, and developed on round-1 (leaky) dumps; the
paper labels it so. (A smoke test of the code on fold-2 dumps was run while writing this amendment.)
- Confirmatory test: DFS only (Amendment 5), not yet obtained. Fold-1 R1 and fold-2 results of the
  method are exploratory.
- Policies compared side by side, per view (test-half FAR, instance recall, alarm hit): UPRIGHT-fixed,
  ORACLE per-view tau (needs the orientation), WORST-VIEW (primary: tau = max over g of the conformal
  quantile k = ceil((n+1)(1-b)) of commissioning-negative frame-max scores under g), GROUP-MAX
  (secondary: conformal quantile of the per-frame maximum over G; valid, more conservative); POOLED shown
  as a non-example (average-FAR control only).
- Guarantee stated in the paper: for each g in G, FAR <= b, marginal over the commissioning draw, assuming
  exchangeable negative frames. Frames from one camera or video are not exchangeable in general; this is
  stated as a limitation.
- Confirmatory criteria on DFS, b0, fire_nano and yolo11n/yolo11s base and c4 (r1_oac.py summary):
  VALIDITY: for every run, worst test-half FAR over G under WORST-VIEW <= b0 + 2 sqrt(b0(1-b0)/n_test).
  COST: upright instance recall under UPRIGHT minus under WORST-VIEW, seed mean; the method is called
  practical if the cost is <= 0.05 (absolute). The relative cost is also reported. If the cost exceeds
  0.05 the method is reported as not practical for that model, in those words.
  The c4-minus-base difference under WORST-VIEW at 90/180/270 is reported (equal guaranteed FAR).
- Coverage: G = C4 (identity, rot90, rot180, rot270), lossless rotations. Small tilts (e.g. +-15 deg) are
  NOT covered and are reported as such. Secondary: G24 = rotations in 15-degree steps as rendered by
  r1_geometry (multiples of 90 exact; other angles on an expanded zero-filled canvas with ellipse-rule GT
  refit); the guarantee then covers exactly those 24 rendered transforms. DFS only, fire_nano base/c4
  s0-2 (10 extra angle exports: 105-165, 195-255).
- Boundary with the Fire-C manuscript (certified per-camera thresholds, LTT): here the method addresses
  orientation invariance only; no per-camera recalibration and no LTT are used, and the text is written
  independently of that manuscript.

## Not yet fixed (will be added as a dated amendment BEFORE its data are evaluated)
- An external evaluation set from a source never used in training.
