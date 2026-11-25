#!/bin/bash
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
while ! grep -q "LATE_DONE\|Traceback" ~/scratch/cot_vector/nohup_latelayers.out 2>/dev/null; do sleep 15; done
sleep 5
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy, not launching"; exit 1; fi
echo "sunwoo v2prime L26 beta0.75 $(date) ~12min" > /tmp/GPU_LOCK
VEC=$(ls -d ~/scratch/cot_vector/*_vector_style_math | tail -1)/vectors.pt
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors "$VEC" --n 50 --offset 0 \
  --layers 26 --alphas 0.75 --injection every_step --max-new-tokens 448 \
  --instruction-key cot --conds neg random --skip-baseline --tag cot_minus_mathstyle_every_L26_075
rm -f /tmp/GPU_LOCK
echo L26_DONE
