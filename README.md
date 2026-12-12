# Fixed Thresholds Inflate Rotation Augmentation Gains in Fire and Smoke Detection

Code, analysis plan, split manifests and result files for the article of the same title
(resubmission of manuscript information-4729592 to *Information*, MDPI).

Trained checkpoints and per-frame predictions are too large for this repository and are archived at
Zenodo: https://doi.org/10.5281/zenodo.25092397

## What the study shows

Fire and smoke detectors raise alarms when a confidence threshold is exceeded. Rotation augmentation
looks very effective on rotated images when one threshold, fixed on upright images, is used for both the
augmented and the baseline model. When thresholds are instead commissioned per orientation at the same
false-alarm budget, 41-50% of that recall gain disappears for the primary detector (41-49% for YOLO11n,
24-41% for YOLO11s) on the D-Fire test split.

## Contents

| Path | Content |
|---|---|
| `plan/` | Analysis plan with dated amendments (`PREREG_R1.md`), its digest list, and a note on timing discrepancies |
| `splits/` | Split manifests: every training or validation image removed as an exact or near duplicate of an evaluation frame, with the evidence |
| `code/` | Training, export and analysis scripts and the `fire_nano` model configuration |
| `runs/` | Training arguments (`args.yaml`) and validation histories (`results.csv`) of every reported run |
| `results/fold1/` | fire_nano and YOLO11n: contrasts for every view and budget, bootstrap intervals, cross-fitted results, frame-level analysis, upright accuracy, test-time augmentation |
| `results/fold1_yolo11s/` | The same for YOLO11s |
| `results/fold2/`, `results/fold2_diagnostics/` | Pyro-SDIS hold-out fold and its diagnostics |
| `results/training_histories/` | Per-run summary of training histories |

Absolute paths in `args.yaml`, in result files and in twelve scripts under `code/` were replaced by `<ROOT>`. No other content was changed. `plan/SHA256SUMS` lists the digests of the original files, so `PREREG_R1.md` and 22 scripts match it, while the twelve scripts with replaced paths do not.

## Data

No images are redistributed. FASDD, Pyro-SDIS, FLAME 2 and D-Fire are available from their providers
under their own licences. The split manifests identify images by relative path and SHA-256.

## Not included

Runs of a transformer detector (RT-DETR-l) that had not converged, and analyses that were specified in
the plan but are not reported in the article, are described in the article's Supplementary Material.

## Software

Python 3.11, Ultralytics 8.4.83, Albumentations 2.0.8, PyTorch 2.11 (CUDA 12.8).

## Licence

Code: MIT. Result files, manifests and the analysis plan: CC BY 4.0. See `LICENSE`.

## Citation

See `CITATION.cff`.
