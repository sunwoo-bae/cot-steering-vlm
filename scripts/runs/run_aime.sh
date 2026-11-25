#!/bin/bash
# AIME 2024+2025 (60 problems): transfer test of the start-of-reasoning switch v1 (no AIME-built vectors).
# Settings fixed in advance from MATH-500 held-out: layer 22, alpha=1, one-shot at the last prompt token.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
C=configs/baseline_aime.yaml
S=~/scratch/cot_vector
V1=$S/0929_1628_m500_vector_start/vectors.pt     # MATH-500 v1
V1G=$S/0929_0411_vector_start/vectors.pt         # GSM8K v1
echo "sunwoo AIME pipeline $(date) ~3-4h" > /tmp/GPU_LOCK
echo "[1] baselines: direct cot mathcentric brief"; date
python scripts/eval_baseline.py --config $C --n 60 --offset 0 --conditions direct cot mathcentric brief --tag aime_baselines
echo "[2] Direct + v1 (MATH vector) and random"; date
python scripts/sweep_steer.py --config $C --vectors $V1 --n 60 --offset 0 --layers 22 --alphas 1.0 --injection one_shot --max-new-tokens 4096 --instruction-key direct --conds cot random --skip-baseline --tag aime_switch
echo "[3] Direct + v1 (GSM8K vector)"; date
python scripts/sweep_steer.py --config $C --vectors $V1G --n 60 --offset 0 --layers 22 --alphas 1.0 --injection one_shot --max-new-tokens 4096 --instruction-key direct --conds cot --skip-baseline --tag aime_switch_gsm8kvec
rm -f /tmp/GPU_LOCK
echo "ALL_AIME_DONE"; date
