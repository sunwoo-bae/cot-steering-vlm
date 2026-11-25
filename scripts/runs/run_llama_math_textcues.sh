#!/bin/bash
# Llama-3.1-8B-Instruct, MATH-500 held-out 100: plain text cues T1 (direct_ts1), T2 (direct_ts2), T3 (ts_post).
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
echo "sunwoo Llama MATH text cues T1-T3 $(date) ~5min-1.5h" > /tmp/GPU_LOCK
python scripts/eval_baseline.py --config configs/baseline_math500.yaml --model meta-llama/Llama-3.1-8B-Instruct --n 100 --offset 100 --conditions direct_ts1 direct_ts2 ts_post --tag llama_m500_heldout_textcues_t123
rm -f /tmp/GPU_LOCK
echo "ALL_LLAMA_MATH_T123_DONE"; date
