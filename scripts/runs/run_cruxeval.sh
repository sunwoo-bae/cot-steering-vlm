#!/bin/bash
# CRUXEval-O cross-domain transfer of the start-of-reasoning switch v1 (layer 22, alpha=1, one-shot at the
# last prompt token, Direct prompt; settings fixed in advance from GSM8K/MATH).
#   forward: math v1 (GSM8K, MATH) -> CRUXEval      reverse: CRUXEval v1 -> GSM8K / MATH held-out
# Waits for the layer-21 runs to release the GPU.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
C=configs/baseline_cruxeval.yaml
S=~/scratch/cot_vector
last() { ls -d $S/*_$1 | tail -1; }
V1G=$S/0929_0411_vector_start/vectors.pt         # GSM8K v1
V1M=$S/0929_1628_m500_vector_start/vectors.pt    # MATH-500 v1
while kill -0 $(cat $S/nohup_layer21.pid) 2>/dev/null; do sleep 30; done
echo "sunwoo CRUXEval transfer pipeline $(date) ~2h" > /tmp/GPU_LOCK
STEER="--layers 22 --alphas 1.0 --injection one_shot --instruction-key direct --skip-baseline"

echo "[1] CRUXEval dev 50 baselines + construction 50 CoT"; date
python scripts/eval_baseline.py --config $C --n 50 --offset 0 --conditions direct cot --tag crux_dev_baselines
python scripts/eval_baseline.py --config $C --n 50 --offset 200 --conditions cot --tag crux_construct
echo "[2] build CRUXEval v1 (start position)"; date
python scripts/build_vector.py --config $C --construct-run $(last crux_construct) --position start --pos-key cot --neg-key direct --no-trace-filter --tag crux_vector_start
V1C=$(last crux_vector_start)/vectors.pt

echo "[3] forward, CRUXEval dev: Direct + {GSM8K, MATH, CRUXEval} v1, random"; date
python scripts/sweep_steer.py --config $C --vectors $V1G --n 50 --offset 0 $STEER --max-new-tokens 1536 --conds cot --tag crux_dev_v1gsm8k
python scripts/sweep_steer.py --config $C --vectors $V1M --n 50 --offset 0 $STEER --max-new-tokens 1536 --conds cot random --tag crux_dev_v1math
python scripts/sweep_steer.py --config $C --vectors $V1C --n 50 --offset 0 $STEER --max-new-tokens 1536 --conds cot --tag crux_dev_v1crux

echo "[4] reverse: CRUXEval v1 on GSM8K / MATH held-out"; date
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $V1C --n 100 --offset 100 $STEER --max-new-tokens 768 --conds cot --tag gsm8k_heldout_v1crux
python scripts/sweep_steer.py --config configs/baseline_math500.yaml --vectors $V1C --n 100 --offset 100 $STEER --max-new-tokens 1536 --conds cot --tag m500_heldout_v1crux

echo "[5] CRUXEval held-out 100: baselines, Direct + {MATH, CRUXEval} v1, random"; date
python scripts/eval_baseline.py --config $C --n 100 --offset 100 --conditions direct cot --tag crux_heldout_baselines
python scripts/sweep_steer.py --config $C --vectors $V1M --n 100 --offset 100 $STEER --max-new-tokens 1536 --conds cot random --tag crux_heldout_v1math
python scripts/sweep_steer.py --config $C --vectors $V1C --n 100 --offset 100 $STEER --max-new-tokens 1536 --conds cot --tag crux_heldout_v1crux
rm -f /tmp/GPU_LOCK
echo "ALL_CRUX_DONE"; date
