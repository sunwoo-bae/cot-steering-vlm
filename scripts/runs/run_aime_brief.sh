#!/bin/bash
# AIME brief-prompt baseline, queued behind run_aime_alpha.sh (PID 95279).
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
while kill -0 95279 2>/dev/null; do sleep 30; done
echo "sunwoo AIME brief baseline $(date) ~25min" > /tmp/GPU_LOCK
python scripts/eval_baseline.py --config configs/baseline_aime.yaml --n 60 --offset 0 --conditions brief --tag aime_brief
rm -f /tmp/GPU_LOCK
echo "AIME_BRIEF_DONE"; date
