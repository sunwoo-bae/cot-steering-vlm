#!/bin/bash
# Text-switch control: Direct instruction + appended reasoning cue (two wordings), held-out 100,
# compared per problem with Direct + v1 (layer 22, alpha=1).
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
echo "sunwoo text-switch control $(date) ~50min" > /tmp/GPU_LOCK
python scripts/eval_baseline.py --config configs/baseline_gsm8k.yaml --n 100 --offset 100 --conditions direct_ts1 direct_ts2 --tag gsm8k_heldout_textswitch
python scripts/eval_baseline.py --config configs/baseline_math500.yaml --n 100 --offset 100 --conditions direct_ts1 direct_ts2 --tag m500_heldout_textswitch
rm -f /tmp/GPU_LOCK
echo "ALL_TEXTSWITCH_DONE"; date
