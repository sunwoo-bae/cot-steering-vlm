#!/bin/bash
# Llama-3.1-8B-Instruct: the remaining text-cue controls T1 T2 T3 T5 T6 (T4 = ts_post_strong already run),
# GSM8K then MATH-500 held-out 100, same budgets as the vector runs.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
M=meta-llama/Llama-3.1-8B-Instruct
C="direct_ts1 direct_ts2 ts_post ts_pre_strong ts_system"
echo "sunwoo Llama text-cue controls $(date) ~0.5-3h" > /tmp/GPU_LOCK
python scripts/eval_baseline.py --config configs/baseline_gsm8k.yaml --model $M --n 100 --offset 100 --conditions $C --tag llama_gsm8k_heldout_textcues
python scripts/eval_baseline.py --config configs/baseline_math500.yaml --model $M --n 100 --offset 100 --conditions $C --tag llama_m500_heldout_textcues
rm -f /tmp/GPU_LOCK
echo "ALL_LLAMA_TEXTCUES_DONE"; date
