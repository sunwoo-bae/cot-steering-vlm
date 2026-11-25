#!/bin/bash
# After CoT + v2': CoT + alpha*v1 (one-shot, last prompt token), extrapolating past CoT in the "reason" direction.
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
while kill -0 $(cat ~/scratch/cot_vector/nohup_math500_cot_plus.pid) 2>/dev/null; do sleep 30; done
sleep 5
V1DIR=$(ls -d ~/scratch/cot_vector/*_m500_vector_start 2>/dev/null | tail -1)
if [ -z "$V1DIR" ] || [ ! -f "$V1DIR/vectors.pt" ]; then echo "no MATH v1 vector, not launching"; exit 1; fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MATH-500 CoT+v1 $(date) ~1h" > /tmp/GPU_LOCK
python scripts/sweep_steer.py --config configs/baseline_math500.yaml --vectors "$V1DIR/vectors.pt" --n 50 --offset 0 \
  --layers 22 --alphas 0.5 1.0 --injection one_shot --max-new-tokens 2048 \
  --instruction-key cot --conds cot random --skip-baseline --tag m500_cot_plus_v1
rm -f /tmp/GPU_LOCK
echo "COT_PLUS_V1_DONE"; date
