#!/bin/bash
# Llama-3.1-8B-Instruct stage 1 (dev only): Direct/CoT baselines, GSM8K v1, layer x alpha sweep for the switch.
# Layer selection happens here on GSM8K dev; held-out evaluation is a separate, later stage.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
S=~/scratch/cot_vector
M=meta-llama/Llama-3.1-8B-Instruct
C=configs/baseline_gsm8k.yaml
last() { ls -d $S/*_$1 2>/dev/null | tail -1; }
echo "sunwoo Llama stage 1 (GSM8K dev) $(date) ~1.5h" > /tmp/GPU_LOCK
echo "[1] GSM8K dev 50 baselines + construction 50 CoT"; date
python scripts/eval_baseline.py --config $C --model $M --n 50 --offset 0 --conditions direct cot --tag llama_gsm8k_dev_baselines
python scripts/eval_baseline.py --config $C --model $M --n 50 --offset 200 --conditions cot --tag llama_gsm8k_construct
echo "[2] build GSM8K v1"; date
python scripts/build_vector.py --config $C --model $M --construct-run $(last llama_gsm8k_construct) --position start --pos-key cot --neg-key direct --no-trace-filter --tag llama_gsm8k_vector_start
echo "[3] layer x alpha sweep on GSM8K dev"; date
python scripts/sweep_steer.py --config $C --model $M --vectors $(last llama_gsm8k_vector_start)/vectors.pt --n 50 --offset 0 --layers 12 16 20 22 24 25 26 28 --alphas 0.5 1.0 --injection one_shot --max-new-tokens 768 --instruction-key direct --conds cot random --skip-baseline --tag llama_gsm8k_dev_sweep
rm -f /tmp/GPU_LOCK
echo "ALL_LLAMA_STAGE1_DONE"; date
