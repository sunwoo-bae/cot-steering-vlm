#!/bin/bash
# AIME 2024+2025 (60): Direct / CoT baselines, then Direct + alpha*v1 (MATH-500 v1, layer 22, one-shot)
# for alpha in {1, 1.5, 2, 3}, plus a norm-matched random control at alpha=1.
# Waits for the GSM8K held-out CoT run to release the GPU.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
C=configs/baseline_aime.yaml
S=~/scratch/cot_vector
V1=$S/0929_1628_m500_vector_start/vectors.pt     # MATH-500 v1
while kill -0 $(cat $S/nohup_gsm8k_heldout_cot.pid) 2>/dev/null; do sleep 30; done
echo "sunwoo AIME alpha sweep $(date) ~4h" > /tmp/GPU_LOCK
echo "[1] baselines: direct cot"; date
python scripts/eval_baseline.py --config $C --n 60 --offset 0 --conditions direct cot --tag aime_baselines
echo "[2] Direct + alpha*v1, alpha 1 1.5 2 3"; date
python scripts/sweep_steer.py --config $C --vectors $V1 --n 60 --offset 0 --layers 22 --alphas 1.0 1.5 2.0 3.0 --injection one_shot --max-new-tokens 4096 --instruction-key direct --conds cot --skip-baseline --tag aime_switch_alpha
echo "[3] random control, alpha 1"; date
python scripts/sweep_steer.py --config $C --vectors $V1 --n 60 --offset 0 --layers 22 --alphas 1.0 --injection one_shot --max-new-tokens 4096 --instruction-key direct --conds random --skip-baseline --tag aime_switch_random
rm -f /tmp/GPU_LOCK
echo "ALL_AIME_DONE"; date
