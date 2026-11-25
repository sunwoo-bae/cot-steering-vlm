#!/bin/bash
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
python scripts/build_vector.py --config configs/baseline_gsm8k.yaml \
  --construct-run ~/scratch/cot_vector/0922_1331_construct --position start --tag vector_start
VEC=$(ls -d ~/scratch/cot_vector/*_vector_start | tail -1)/vectors.pt
echo "VECTOR=$VEC"
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors "$VEC" \
  --n 50 --offset 0 --layers 6 14 22 --alphas 0.5 1 2 \
  --injection one_shot every_step --max-new-tokens 448 --tag sweep_start
rm -f /tmp/GPU_LOCK
echo PIPELINE_DONE
