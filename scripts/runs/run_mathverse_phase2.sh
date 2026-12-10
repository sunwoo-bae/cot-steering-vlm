#!/bin/bash
# MathVerse Phase 2 on Qwen2.5-VL-7B: start-vector steering of the Direct prompt (one-shot, plain add).
#   [1] rebuild start vectors (construction [200:250]) with the relative shared-prefix check
#   [2] layer x alpha sweep on Text Only dev [0:50]: cot vs norm-matched random (+ unsteered)
#   [3] pick the best Text Only cell by delta_vs_random (selection uses Text Only dev only)
#   [4] Exp B: Text Only vector -> all 4 versions, dev [0:50], cot + random (+ unsteered)
#   [5] Exp A: each image version's own vector -> that version, dev [0:50], cot + random
# Launch: nohup bash scripts/runs/run_mathverse_phase2.sh > ~/scratch/cot_vector/nohup_mv_phase2.out 2>&1 &
set -e
cd /root/Project/cot_vector_vlm
source .venv/bin/activate
S=~/scratch/cot_vector
C=configs/baseline_mathverse.yaml
STEER="--injection one_shot --max-new-tokens 1536 --instruction-key direct"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MathVerse phase 2 (steering) $(date) ~2h" > /tmp/GPU_LOCK
trap 'rm -f /tmp/GPU_LOCK' EXIT

echo "[1] vectors"; date
python scripts/build_vectors_vlm.py --config $C --offset 200 --n 50 --tag mv_vectors_rel
VD=$(ls -td $S/*_mv_vectors_rel | head -1)

echo "[2] Text Only sweep"; date
python scripts/sweep_steer.py --config $C --vectors $VD/vectors_text_only.pt --versions "Text Only" \
    --n 50 --offset 0 --layers 6 10 14 18 22 --alphas 0.5 1.0 2.0 --conds cot random $STEER --tag mv_sweep_to
SW=$(ls -td $S/*_mv_sweep_to | head -1)

read L A < <(python -c "import json; b=json.load(open('$SW/summary.json'))['best_cot_cell']; print(b['layer'], b['alpha'])")
echo "[3] selected L=$L alpha=$A"; date

echo "[4] Exp B: Text Only vector -> 4 versions"; date
python scripts/sweep_steer.py --config $C --vectors $VD/vectors_text_only.pt \
    --n 50 --offset 0 --layers $L --alphas $A --conds cot random $STEER --tag mv_expB_dev

echo "[5] Exp A: own vectors"; date
for V in text_dominant vision_dominant vision_only; do
  VN=$(python -c "print('$V'.replace('_',' ').title())")
  python scripts/sweep_steer.py --config $C --vectors $VD/vectors_$V.pt --versions "$VN" \
      --n 50 --offset 0 --layers $L --alphas $A --conds cot random --skip-baseline $STEER --tag mv_expA_dev_$V
done
echo "ALL_MV_PHASE2_DONE"; date
