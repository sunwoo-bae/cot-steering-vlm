#!/bin/bash
# MathVerse Phase 4: held-out [100:200] at L18 alpha=1 (post-hoc, added 2026-12-05 after the held-out primary
# test; does not replace it). Checks the threshold reading on held-out: at alpha=1 both vectors should start
# reasoning on ~all problems, so an own-vs-Text-Only accuracy gap should vanish if the alpha=0.5 gap is
# only threshold crossing (as on dev).
#   [1] Text Only vector -> 4 versions, cot + random
#   [2] own vectors -> image versions, cot + random
# Launch: nohup bash scripts/runs/run_mathverse_phase4.sh > ~/scratch/cot_vector/nohup_mv_phase4.out 2>&1 &
set -e
cd /root/Project/cot_vector_vlm
source .venv/bin/activate
S=~/scratch/cot_vector
C=configs/baseline_mathverse.yaml
STEER="--injection one_shot --max-new-tokens 1536 --instruction-key direct --conds cot random --skip-baseline"
name() { python -c "print('$1'.replace('_',' ').title())"; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MathVerse phase 4 (held-out alpha=1) $(date) ~2h" > /tmp/GPU_LOCK
trap 'rm -f /tmp/GPU_LOCK' EXIT
VD=$(ls -td $S/*_mv_vectors_rel | head -1)

echo "[1] held-out Exp B L18 a=1"; date
python scripts/sweep_steer.py --config $C --vectors $VD/vectors_text_only.pt \
    --n 100 --offset 100 --layers 18 --alphas 1.0 $STEER --tag mv_expB_heldout_L18a1
echo "[2] held-out Exp A L18 a=1"; date
for V in text_dominant vision_dominant vision_only; do
  python scripts/sweep_steer.py --config $C --vectors $VD/vectors_$V.pt --versions "$(name $V)" \
      --n 100 --offset 100 --layers 18 --alphas 1.0 $STEER --tag mv_expA_heldout_L18a1_$V
done
echo "ALL_MV_PHASE4_DONE"; date
