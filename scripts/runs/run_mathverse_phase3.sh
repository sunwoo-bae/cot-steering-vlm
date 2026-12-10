#!/bin/bash
# MathVerse Phase 3 on Qwen2.5-VL-7B. Waits for phase 2b (pid $1), then:
#   [1] dev [0:50], L18 alpha=1 on the three image versions: Text Only vector (Exp B) and own vectors
#       (Exp A), cot + random. alpha=0.5 sits at the reasoning-trigger threshold (66% of Text Only dev
#       problems start reasoning); at alpha=1 all do, so an own-vs-Text-Only gap that survives here is
#       about direction, not threshold crossing.
#   [2] held-out [100:200] x 4 versions: Direct + CoT baselines
#   [3] held-out Exp B at the fixed cell L18 alpha=0.5: Text Only vector -> 4 versions, cot + random
#   [4] held-out Exp A at L18 alpha=0.5: own vectors -> image versions, cot + random
# Launch: nohup bash scripts/runs/run_mathverse_phase3.sh <phase2b_pid> > ~/scratch/cot_vector/nohup_mv_phase3.out 2>&1 &
set -e
cd /root/Project/cot_vector_vlm
source .venv/bin/activate
S=~/scratch/cot_vector
C=configs/baseline_mathverse.yaml
STEER="--injection one_shot --max-new-tokens 1536 --instruction-key direct --conds cot random --skip-baseline"
IMG=(text_dominant vision_dominant vision_only)
name() { python -c "print('$1'.replace('_',' ').title())"; }
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
grep -q ALL_MV_PHASE2B_DONE $S/nohup_mv_phase2b.out || { echo "phase 2b did not finish, not launching"; exit 1; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MathVerse phase 3 (dev alpha=1 + held-out) $(date) ~3h" > /tmp/GPU_LOCK
trap 'rm -f /tmp/GPU_LOCK' EXIT
VD=$(ls -td $S/*_mv_vectors_rel | head -1)

echo "[1a] dev Exp B L18 a=1: Text Only vector -> image versions"; date
python scripts/sweep_steer.py --config $C --vectors $VD/vectors_text_only.pt \
    --versions "Text Dominant" "Vision Dominant" "Vision Only" \
    --n 50 --offset 0 --layers 18 --alphas 1.0 $STEER --tag mv_expB_dev_L18a1
echo "[1b] dev Exp A L18 a=1: own vectors"; date
for V in "${IMG[@]}"; do
  python scripts/sweep_steer.py --config $C --vectors $VD/vectors_$V.pt --versions "$(name $V)" \
      --n 50 --offset 0 --layers 18 --alphas 1.0 $STEER --tag mv_expA_dev_L18a1_$V
done

echo "[2] held-out baselines [100:200]"; date
python scripts/eval_baseline.py --config $C --n 100 --offset 100 --tag mv_heldout_baselines

echo "[3] held-out Exp B L18 a=0.5"; date
python scripts/sweep_steer.py --config $C --vectors $VD/vectors_text_only.pt \
    --n 100 --offset 100 --layers 18 --alphas 0.5 $STEER --tag mv_expB_heldout_L18a05
echo "[4] held-out Exp A L18 a=0.5"; date
for V in "${IMG[@]}"; do
  python scripts/sweep_steer.py --config $C --vectors $VD/vectors_$V.pt --versions "$(name $V)" \
      --n 100 --offset 100 --layers 18 --alphas 0.5 $STEER --tag mv_expA_heldout_L18a05_$V
done
echo "ALL_MV_PHASE3_DONE"; date
