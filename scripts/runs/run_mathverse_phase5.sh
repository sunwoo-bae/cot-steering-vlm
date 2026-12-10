#!/bin/bash
# MathVerse Phase 5: held-out [100:200] at L22 (post-hoc robustness check, added 2026-12-06; no dev run, by
# request). L22 alpha=1 is the LLM study's main cell; alpha=0.5 checks whether the threshold effect seen at
# L18 (images lower the reasoning-start rate, own vectors raise it) holds at a later layer.
#   [1] Text Only vector -> 4 versions, alpha 0.5 and 1, cot + random
#   [2] own vectors -> image versions, alpha 0.5 and 1, cot + random
# Launch: nohup bash scripts/runs/run_mathverse_phase5.sh > ~/scratch/cot_vector/nohup_mv_phase5.out 2>&1 &
set -e
cd /root/Project/cot_vector_vlm
source .venv/bin/activate
S=~/scratch/cot_vector
C=configs/baseline_mathverse.yaml
STEER="--injection one_shot --max-new-tokens 1536 --instruction-key direct --conds cot random --skip-baseline"
name() { python -c "print('$1'.replace('_',' ').title())"; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MathVerse phase 5 (held-out L22) $(date) ~4h" > /tmp/GPU_LOCK
trap 'rm -f /tmp/GPU_LOCK' EXIT
VD=$(ls -td $S/*_mv_vectors_rel | head -1)

echo "[1] held-out Exp B L22 a=0.5,1"; date
python scripts/sweep_steer.py --config $C --vectors $VD/vectors_text_only.pt \
    --n 100 --offset 100 --layers 22 --alphas 0.5 1.0 $STEER --tag mv_expB_heldout_L22
echo "[2] held-out Exp A L22 a=0.5,1"; date
for V in text_dominant vision_dominant vision_only; do
  python scripts/sweep_steer.py --config $C --vectors $VD/vectors_$V.pt --versions "$(name $V)" \
      --n 100 --offset 100 --layers 22 --alphas 0.5 1.0 $STEER --tag mv_expA_heldout_L22_$V
done
echo "ALL_MV_PHASE5_DONE"; date
