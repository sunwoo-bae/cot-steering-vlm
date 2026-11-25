#!/bin/bash
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
while ! grep -q "PIPELINE_DONE\|Traceback" ~/scratch/cot_vector/nohup_thr_cm.out 2>/dev/null && kill -0 $(cat ~/scratch/cot_vector/nohup_thr_cm.pid) 2>/dev/null; do sleep 20; done
sleep 5
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo oracle_patch $(date) ~15min" > /tmp/GPU_LOCK
python scripts/oracle_patch.py --config configs/baseline_gsm8k.yaml --baseline-run ~/scratch/cot_vector/0922_1233_baseline_gsm8k
rm -f /tmp/GPU_LOCK
