#!/bin/bash
# Start-of-reasoning switch v1 at layer 21 (neighbor of the chosen layer 22). Same settings as the
# layer-22 results: alpha=1, one-shot at the last prompt token, Direct prompt, norm-matched random control.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
S=~/scratch/cot_vector
V1G=$S/0929_0411_vector_start/vectors.pt         # GSM8K v1
V1=$S/0929_1628_m500_vector_start/vectors.pt     # MATH-500 v1
echo "sunwoo layer-21 switch runs $(date) ~1h" > /tmp/GPU_LOCK
echo "[1] GSM8K dev 50"; date
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $V1G --n 50 --offset 0 --layers 21 --alphas 1.0 --injection one_shot --max-new-tokens 768 --instruction-key direct --conds cot random --skip-baseline --tag gsm8k_dev_L21
echo "[2] GSM8K held-out 100"; date
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $V1G --n 100 --offset 100 --layers 21 --alphas 1.0 --injection one_shot --max-new-tokens 768 --instruction-key direct --conds cot random --skip-baseline --tag gsm8k_heldout_L21
echo "[3] MATH-500 held-out 100"; date
python scripts/sweep_steer.py --config configs/baseline_math500.yaml --vectors $V1 --n 100 --offset 100 --layers 21 --alphas 1.0 --injection one_shot --max-new-tokens 1536 --instruction-key direct --conds cot random --skip-baseline --tag m500_heldout_L21
echo "[4] AIME 60"; date
python scripts/sweep_steer.py --config configs/baseline_aime.yaml --vectors $V1 --n 60 --offset 0 --layers 21 --alphas 1.0 --injection one_shot --max-new-tokens 4096 --instruction-key direct --conds cot random --skip-baseline --tag aime_L21
rm -f /tmp/GPU_LOCK
echo "ALL_L21_DONE"; date
