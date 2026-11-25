#!/bin/bash
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
VEC=~/scratch/cot_vector/0929_0411_vector_start/vectors.pt
# 1. Direct + alpha*v just above the switch-on threshold
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $VEC --n 50 --offset 0 \
  --layers 22 --alphas 0.55 0.6 0.65 0.7 --injection one_shot --max-new-tokens 448 \
  --instruction-key direct --conds cot random --tag direct_plus_threshold
# 2. CoT prompt - beta*v (condition "neg" = -v), pulling CoT toward Direct
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $VEC --n 50 --offset 0 \
  --layers 22 --alphas 0.25 0.5 0.75 1.0 --injection one_shot --max-new-tokens 448 \
  --instruction-key cot --conds neg random --tag cot_minus
rm -f /tmp/GPU_LOCK
echo PIPELINE_DONE
