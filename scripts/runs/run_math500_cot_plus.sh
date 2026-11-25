#!/bin/bash
# After the MATH-500 pipeline: CoT + beta*v2' at every token (extrapolate past CoT, away from mathcentric).
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
while kill -0 $(cat ~/scratch/cot_vector/nohup_math500_all.pid) 2>/dev/null; do sleep 30; done
sleep 5
V2DIR=$(ls -d ~/scratch/cot_vector/*_m500_vector_style_math 2>/dev/null | tail -1)
if [ -z "$V2DIR" ] || [ ! -f "$V2DIR/vectors.pt" ]; then echo "no MATH v2' vector, not launching"; exit 1; fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo MATH-500 CoT+v2' $(date) ~2h" > /tmp/GPU_LOCK
python scripts/sweep_steer.py --config configs/baseline_math500.yaml --vectors "$V2DIR/vectors.pt" --n 50 --offset 0 \
  --layers 22 --alphas 0.1 0.2 0.3 --injection every_step --max-new-tokens 2048 \
  --instruction-key cot --conds cot random --skip-baseline --tag m500_cot_plus_v2
rm -f /tmp/GPU_LOCK
echo "COT_PLUS_DONE"; date
