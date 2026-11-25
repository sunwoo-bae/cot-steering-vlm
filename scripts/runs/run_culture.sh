#!/bin/bash
# Non-math domains for the start-of-reasoning switch v1 (layer 22, alpha=1, one-shot at the last prompt
# token, Direct prompt): CulturalBench-Easy (knowledge recall) and StrategyQA (commonsense multi-hop).
#   forward: GSM8K / MATH / CRUXEval v1 -> each domain      own: domain v1 -> same domain
#   reverse: culture / StrategyQA v1 -> GSM8K and CRUXEval held-out
# Waits for run_cruxeval.sh (it builds the CRUXEval v1 used here).
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
S=~/scratch/cot_vector
last() { ls -d $S/*_$1 2>/dev/null | tail -1; }
V1G=$S/0929_0411_vector_start/vectors.pt         # GSM8K v1
V1M=$S/0929_1628_m500_vector_start/vectors.pt    # MATH-500 v1
while kill -0 $(cat $S/nohup_cruxeval.pid) 2>/dev/null; do sleep 30; done
V1C=$(last crux_vector_start)/vectors.pt         # CRUXEval v1 (skipped below if the CRUXEval run failed)
echo "sunwoo culture/StrategyQA transfer pipeline $(date) ~2.5h" > /tmp/GPU_LOCK
STEER="--layers 22 --alphas 1.0 --injection one_shot --instruction-key direct --skip-baseline --max-new-tokens 1024"

for D in culturalbench strategyqa; do
  C=configs/baseline_$D.yaml
  echo "[$D 1] construction 50 CoT + build $D v1"; date
  python scripts/eval_baseline.py --config $C --n 50 --offset 200 --conditions cot --tag ${D}_construct
  python scripts/build_vector.py --config $C --construct-run $(last ${D}_construct) --position start --pos-key cot --neg-key direct --no-trace-filter --tag ${D}_vector_start
  V1D=$(last ${D}_vector_start)/vectors.pt
  echo "[$D 2] held-out 100 baselines"; date
  python scripts/eval_baseline.py --config $C --n 100 --offset 100 --conditions direct cot --tag ${D}_heldout_baselines
  echo "[$D 3] held-out 100: Direct + {GSM8K, MATH, CRUXEval, $D} v1, random"; date
  python scripts/sweep_steer.py --config $C --vectors $V1G --n 100 --offset 100 $STEER --conds cot --tag ${D}_heldout_v1gsm8k
  python scripts/sweep_steer.py --config $C --vectors $V1M --n 100 --offset 100 $STEER --conds cot random --tag ${D}_heldout_v1math
  [ -f "$V1C" ] && python scripts/sweep_steer.py --config $C --vectors $V1C --n 100 --offset 100 $STEER --conds cot --tag ${D}_heldout_v1crux
  python scripts/sweep_steer.py --config $C --vectors $V1D --n 100 --offset 100 $STEER --conds cot --tag ${D}_heldout_v1own
done

echo "[reverse] culture / StrategyQA v1 -> GSM8K and CRUXEval held-out"; date
for D in culturalbench strategyqa; do
  V1D=$(last ${D}_vector_start)/vectors.pt
  python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $V1D --n 100 --offset 100 --layers 22 --alphas 1.0 --injection one_shot --instruction-key direct --skip-baseline --max-new-tokens 768 --conds cot --tag gsm8k_heldout_v1$D
  python scripts/sweep_steer.py --config configs/baseline_cruxeval.yaml --vectors $V1D --n 100 --offset 100 --layers 22 --alphas 1.0 --injection one_shot --instruction-key direct --skip-baseline --max-new-tokens 1536 --conds cot --tag crux_heldout_v1$D
done
rm -f /tmp/GPU_LOCK
echo "ALL_CULTURE_DONE"; date
