#!/bin/bash
# y11s_eval.sh -- YOLO11s fold-1 analyses on the C4 views (instance audit + bootstrap, frame level,
# cross-fit, D8), same scripts and settings as fold 1. Waits for yolo11s_c4_s2 C4 export.
FE=$HOME/mnt/fire-edge; K=$FE/r1_kit; O=$FE/results/r1x_y11s; mkdir -p $O/dumps
say(){ echo "$(date '+%F %T') $*" | tee -a $O/y11s_eval.log; }
say "waiting for yolo11s_c4_s2 C4 export"
until grep -q "EXPORT_DONE yolo11s_c4_s2 last" $FE/results/r1x/r1x_eval.log; do sleep 30; done
for r in base_s0 base_s1 base_s2 c4_s0 c4_s1 c4_s2; do
  for v in identity hflip vflip rot90 rot180 rot270; do cp -n $FE/results/r1x/dumps/preds_yolo11s_${r}__last_${v}.npz $O/dumps/; done
  cp -n $FE/results/r1x/dumps/preds_yolo11s_${r}__last_provenance.json $O/dumps/ 2>/dev/null
done
say "dumps copied: $(ls $O/dumps/*.npz | wc -l) files"
cd $FE
python3 $K/r1_audit.py --dumps $O/dumps --ckpt last --boot 1000 --out $O/r1_audit_last > $O/audit.stdout 2>&1; say "audit rc=$?"
python3 $K/r1_framelevel.py --dumps $O/dumps --ckpt last --boot 1000 --out $O/r1_framelevel_last > $O/framelevel.stdout 2>&1; say "framelevel rc=$?"
python3 $K/r1_crossfit.py --dumps $O/dumps --ckpt last --out $O/r1_crossfit_last > $O/crossfit.stdout 2>&1; say "crossfit rc=$?"
python3 $K/r1_tables.py --dumps $O/dumps --ckpt last --out $O/D8_upright_last > $O/tables.stdout 2>&1; say "tables rc=$?"
say "Y11S_EVAL_DONE"
