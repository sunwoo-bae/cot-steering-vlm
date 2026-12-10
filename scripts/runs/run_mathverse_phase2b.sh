#!/bin/bash
# MathVerse Phase 2b: Exp B / Exp A at the chosen Text Only dev cell, L18 alpha=0.5 (CoT-level accuracy at
# the smallest alpha, fewest format breaks, fewest tokens; layer where the version vectors have
# re-converged, cos ~0.9). Replaces phase 2 steps [4]-[5] at L10 alpha=2 (stopped 2026-12-04 11:23).
# Launch: nohup bash scripts/runs/run_mathverse_phase2b.sh > ~/scratch/cot_vector/nohup_mv_phase2b.out 2>&1 &
set -e
cd /root/Project/cot_vector_vlm
source .venv/bin/activate
S=~/scratch/cot_vector
C=configs/baseline_mathverse.yaml
L=18; A=0.5
STEER="--injection one_shot --max-new-tokens 1536 --instruction-key direct"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MathVerse phase 2b (L18 a0.5) $(date) ~45min" > /tmp/GPU_LOCK
trap 'rm -f /tmp/GPU_LOCK' EXIT
VD=$(ls -td $S/*_mv_vectors_rel | head -1)

echo "[1] Exp B L$L a=$A: Text Only vector -> 4 versions"; date
python scripts/sweep_steer.py --config $C --vectors $VD/vectors_text_only.pt \
    --n 50 --offset 0 --layers $L --alphas $A --conds cot random --skip-baseline $STEER --tag mv_expB_dev_L18a05

echo "[2] Exp A L$L a=$A: own vectors"; date
for V in text_dominant vision_dominant vision_only; do
  VN=$(python -c "print('$V'.replace('_',' ').title())")
  python scripts/sweep_steer.py --config $C --vectors $VD/vectors_$V.pt --versions "$VN" \
      --n 50 --offset 0 --layers $L --alphas $A --conds cot random --skip-baseline $STEER --tag mv_expA_dev_L18a05_$V
done
echo "ALL_MV_PHASE2B_DONE"; date
