#!/bin/bash
# MathVerse Phase 1 on Qwen2.5-VL-7B (4 versions: Text Only / Text Dominant / Vision Dominant / Vision Only).
#   [0] wait for the model download (pid given as $1, optional)
#   [1] smoke: 1 problem x 4 versions, Direct + CoT (memory / speed check; set -e stops the chain on error)
#   [2] start vectors per version from construction problems [200:250] + 4x4 cosine (forward passes only)
#   [3] dev problems [0:50] x 4 versions: Direct + CoT
# Launch: nohup bash scripts/runs/run_mathverse_phase1.sh <download_pid> > ~/scratch/cot_vector/nohup_mv_phase1.out 2>&1 &
set -e
cd /root/Project/cot_vector_vlm
source .venv/bin/activate
S=~/scratch/cot_vector
C=configs/baseline_mathverse.yaml
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MathVerse phase 1 $(date) ~1.5h" > /tmp/GPU_LOCK
trap 'rm -f /tmp/GPU_LOCK' EXIT
echo "[1] smoke"; date
python scripts/eval_baseline.py --config $C --n 1 --offset 0 --tag mv_smoke
echo "[2] start vectors (construction 200:250)"; date
python scripts/build_vectors_vlm.py --config $C --offset 200 --n 50 --tag mv_vectors_start
echo "[3] dev baselines (0:50)"; date
python scripts/eval_baseline.py --config $C --n 50 --offset 0 --tag mv_dev_baselines
echo "ALL_MV_PHASE1_DONE"; date
