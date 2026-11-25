#!/bin/bash
# Fairer text-switch controls (cue after the question / explicit override / system prompt), held-out 100.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
echo "sunwoo fair text-switch controls $(date) ~30-90min" > /tmp/GPU_LOCK
C="ts_post ts_post_strong ts_pre_strong ts_system"
python scripts/eval_baseline.py --config configs/baseline_gsm8k.yaml --n 100 --offset 100 --conditions $C --tag gsm8k_heldout_textswitch_fair
python scripts/eval_baseline.py --config configs/baseline_math500.yaml --n 100 --offset 100 --conditions $C --tag m500_heldout_textswitch_fair
rm -f /tmp/GPU_LOCK
echo "ALL_TSFAIR_DONE"; date
