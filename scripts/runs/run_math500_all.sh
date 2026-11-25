#!/bin/bash
# Full MATH-500 pipeline. Held-out settings fixed in advance (alpha=1, step1 beta=0.5, step2 beta=0.3).
# Part A needs only v1; part B needs v2' (end-of-trace vector), which can fail if too few traces keep
# the "Final answer" format, so it runs last.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
C=configs/baseline_math500.yaml
S=~/scratch/cot_vector
last() { ls -d $S/*_$1 | tail -1; }
V1G=$S/0929_0411_vector_start/vectors.pt; V2G=$S/0929_0955_vector_style_math/vectors.pt
echo "sunwoo MATH-500 full pipeline $(date) ~7-8h" > /tmp/GPU_LOCK
echo "[A0] baselines dev50"; date
python scripts/eval_baseline.py --config $C --n 50 --offset 0 --conditions direct cot brief mathcentric --tag m500_dev_baselines
echo "[A1] construction traces"; date
python scripts/eval_baseline.py --config $C --n 50 --offset 200 --conditions cot mathcentric --tag m500_construct
CON=$(last m500_construct)
echo "[A2] v1 (start vector)"; date
python scripts/build_vector.py --config $C --construct-run $CON --position start --pos-key cot --neg-key direct --no-trace-filter --tag m500_vector_start
V1=$(last m500_vector_start)/vectors.pt
echo "[A3] switch check dev (MATH v1, GSM8K v1 transfer)"; date
python scripts/sweep_steer.py --config $C --vectors $V1 --n 50 --offset 0 --layers 22 --alphas 0.75 1.0 --injection one_shot --max-new-tokens 1536 --instruction-key direct --conds cot random --skip-baseline --tag m500_switch
python scripts/sweep_steer.py --config $C --vectors $V1G --n 50 --offset 0 --layers 22 --alphas 1.0 --injection one_shot --max-new-tokens 1536 --instruction-key direct --conds cot --skip-baseline --tag m500_switch_gsm8kvec
echo "[A4] held-out 100: baselines + switch"; date
python scripts/eval_baseline.py --config $C --n 100 --offset 100 --conditions direct cot --tag m500_heldout_baselines
python scripts/sweep_steer.py --config $C --vectors $V1 --n 100 --offset 100 --layers 22 --alphas 1.0 --injection one_shot --max-new-tokens 1536 --instruction-key direct --conds cot random --skip-baseline --tag m500_heldout_switch
echo "PART_A_DONE"; date
echo "[B1] v2' (CoT end - mathcentric end)"; date
python scripts/build_vector.py --config $C --construct-run $CON --neg-run $CON --position end --pos-key cot --neg-key mathcentric --tag m500_vector_style_math
V2=$(last m500_vector_style_math)/vectors.pt
echo "[B2] step 1 dev: CoT - beta*v2' every token (MATH v2', GSM8K v2' transfer)"; date
python scripts/sweep_steer.py --config $C --vectors $V2 --n 50 --offset 0 --layers 22 --alphas 0.3 0.5 0.75 --injection every_step --max-new-tokens 1536 --instruction-key cot --conds neg random --skip-baseline --tag m500_step1
python scripts/sweep_steer.py --config $C --vectors $V2G --n 50 --offset 0 --layers 22 --alphas 0.5 --injection every_step --max-new-tokens 1536 --instruction-key cot --conds neg --skip-baseline --tag m500_step1_gsm8kvec
echo "[B3] step 2 dev: Direct + v1 - beta*v2'"; date
python scripts/switch_dial.py --config $C --v1 $V1 --v2 $V2 --betas 0.3 0.5 --n 50 --offset 0 --max-new-tokens 1536 --tag m500_step2
echo "[B4] held-out 100: step 1 and step 2 (pre-specified beta)"; date
python scripts/sweep_steer.py --config $C --vectors $V2 --n 100 --offset 100 --layers 22 --alphas 0.5 --injection every_step --max-new-tokens 1536 --instruction-key cot --conds neg random --skip-baseline --tag m500_heldout_step1
python scripts/switch_dial.py --config $C --v1 $V1 --v2 $V2 --betas 0.3 --n 100 --offset 100 --max-new-tokens 1536 --tag m500_heldout_step2
rm -f /tmp/GPU_LOCK
echo "ALL_DONE"; date
