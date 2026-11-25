#!/bin/bash
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
while ! grep -q "CONFIRM_DONE\|Traceback" ~/scratch/cot_vector/nohup_confirm.out 2>/dev/null && kill -0 $(cat ~/scratch/cot_vector/nohup_confirm.pid) 2>/dev/null; do sleep 30; done
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo add_sub $(date) ~15min" > /tmp/GPU_LOCK
python scripts/add_sub_steer.py --config configs/baseline_gsm8k.yaml \
  --vectors ~/scratch/cot_vector/0929_0411_vector_start/vectors.pt
rm -f /tmp/GPU_LOCK
