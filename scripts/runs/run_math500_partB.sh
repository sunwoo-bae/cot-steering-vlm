#!/bin/bash
# MATH-500 part B rerun with the answer-line anchor (traces end with \boxed, not a "Final answer" line).
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
C=configs/baseline_math500.yaml
S=~/scratch/cot_vector
last() { ls -d $S/*_$1 | tail -1; }
CON=$(last m500_construct)
V1=$(last m500_vector_start)/vectors.pt
V2G=$S/0929_0955_vector_style_math/vectors.pt
echo "sunwoo MATH-500 part B $(date) ~6h" > /tmp/GPU_LOCK
echo "[B1] v2' (CoT end - mathcentric end, answer-line anchor)"; date
python scripts/build_vector.py --config $C --construct-run $CON --neg-run $CON --position end --anchor answer_line --pos-key cot --neg-key mathcentric --tag m500_vector_style_math_al
V2=$(last m500_vector_style_math_al)/vectors.pt
echo "[B2] step 1 dev: CoT - beta*v2' every token (+ GSM8K v2' transfer)"; date
python scripts/sweep_steer.py --config $C --vectors $V2 --n 50 --offset 0 --layers 22 --alphas 0.3 0.5 0.75 --injection every_step --max-new-tokens 1536 --instruction-key cot --conds neg random --skip-baseline --tag m500_step1
python scripts/sweep_steer.py --config $C --vectors $V2G --n 50 --offset 0 --layers 22 --alphas 0.5 --injection every_step --max-new-tokens 1536 --instruction-key cot --conds neg --skip-baseline --tag m500_step1_gsm8kvec
echo "[B3] step 2 dev: Direct + v1 - beta*v2'"; date
python scripts/switch_dial.py --config $C --v1 $V1 --v2 $V2 --betas 0.3 0.5 --n 50 --offset 0 --max-new-tokens 1536 --tag m500_step2
echo "[B4] held-out 100: step 1 (beta 0.5) and step 2 (beta 0.3)"; date
python scripts/sweep_steer.py --config $C --vectors $V2 --n 100 --offset 100 --layers 22 --alphas 0.5 --injection every_step --max-new-tokens 1536 --instruction-key cot --conds neg random --skip-baseline --tag m500_heldout_step1
python scripts/switch_dial.py --config $C --v1 $V1 --v2 $V2 --betas 0.3 --n 100 --offset 100 --max-new-tokens 1536 --tag m500_heldout_step2
echo "[B5] CoT + beta*v2' (extrapolate past CoT)"; date
python scripts/sweep_steer.py --config $C --vectors $V2 --n 50 --offset 0 --layers 22 --alphas 0.1 0.2 0.3 --injection every_step --max-new-tokens 2048 --instruction-key cot --conds cot random --skip-baseline --tag m500_cot_plus_v2
rm -f /tmp/GPU_LOCK
echo "ALL_B_DONE"; date
