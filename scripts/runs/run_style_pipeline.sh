#!/bin/bash
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
while ! grep -q "BREVITY_DONE\|Traceback" ~/scratch/cot_vector/nohup_brevity.out 2>/dev/null && kill -0 $(cat ~/scratch/cot_vector/nohup_brevity.pid) 2>/dev/null; do sleep 20; done
sleep 5
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo style-vector pipeline $(date) ~60min" > /tmp/GPU_LOCK
# 1. brief-prompt traces for the construction split
python scripts/eval_baseline.py --config configs/baseline_gsm8k.yaml --n 50 --offset 200 --conditions brief --tag construct_brief
BRIEF=$(ls -d ~/scratch/cot_vector/*_construct_brief | tail -1)
# 2. v2 = end of CoT trace - end of brief trace (reasoning vs reasoning)
python scripts/build_vector.py --config configs/baseline_gsm8k.yaml --construct-run ~/scratch/cot_vector/0922_1331_construct \
  --neg-run "$BRIEF" --position end --pos-key cot --neg-key brief --tag vector_style_end
VEC=$(ls -d ~/scratch/cot_vector/*_vector_style_end | tail -1)/vectors.pt
echo "VECTOR=$VEC"
# 3. CoT prompt - beta*v2 at every generated token (ASC-style), plus same-size random
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors "$VEC" --n 50 --offset 0 \
  --layers 22 --alphas 0.05 0.1 0.2 0.3 --injection every_step --max-new-tokens 448 \
  --instruction-key cot --conds neg random --tag cot_minus_style_every
rm -f /tmp/GPU_LOCK
echo PIPELINE_DONE
