#!/bin/bash
# Llama-3.1-8B-Instruct stage 2: held-out evaluation at the setting fixed on GSM8K dev in stage 1
# (layer 22, alpha=1, one-shot at the last prompt token, Direct prompt). Mirrors the Qwen experiments.
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
S=~/scratch/cot_vector
M=meta-llama/Llama-3.1-8B-Instruct
G=configs/baseline_gsm8k.yaml; MA=configs/baseline_math500.yaml; CR=configs/baseline_cruxeval.yaml; CU=configs/baseline_culturalbench.yaml
last() { ls -d $S/*_$1 2>/dev/null | tail -1; }
HO="--n 100 --offset 100"
STEER="--model $M --layers 22 --alphas 1.0 --injection one_shot --instruction-key direct --skip-baseline $HO"
V1G=$(last llama_gsm8k_vector_start)/vectors.pt
echo "sunwoo Llama stage 2 (held-out) $(date) ~4h" > /tmp/GPU_LOCK

echo "[1] GSM8K held-out: Direct, CoT, strongest text switch; Direct + GSM8K v1, random"; date
python scripts/eval_baseline.py --config $G --model $M $HO --conditions direct cot ts_post_strong --tag llama_gsm8k_heldout_baselines
python scripts/sweep_steer.py --config $G --vectors $V1G $STEER --max-new-tokens 768 --conds cot random --tag llama_gsm8k_heldout_v1gsm8k

echo "[2] construction 50 + start vectors for MATH, CRUXEval, culture"; date
for P in "m500 $MA" "crux $CR" "culturalbench $CU"; do
  set -- $P
  python scripts/eval_baseline.py --config $2 --model $M --n 50 --offset 200 --conditions cot --tag llama_${1}_construct
  python scripts/build_vector.py --config $2 --model $M --construct-run $(last llama_${1}_construct) --position start --pos-key cot --neg-key direct --no-trace-filter --tag llama_${1}_vector_start
done
V1M=$(last llama_m500_vector_start)/vectors.pt; V1C=$(last llama_crux_vector_start)/vectors.pt; V1U=$(last llama_culturalbench_vector_start)/vectors.pt

echo "[3] GSM8K held-out: Direct + {culture, CRUXEval} v1"; date
python scripts/sweep_steer.py --config $G --vectors $V1U $STEER --max-new-tokens 768 --conds cot --tag llama_gsm8k_heldout_v1culturalbench
python scripts/sweep_steer.py --config $G --vectors $V1C $STEER --max-new-tokens 768 --conds cot --tag llama_gsm8k_heldout_v1crux

echo "[4] MATH held-out: Direct, CoT, text switch; Direct + {MATH, GSM8K} v1, random"; date
python scripts/eval_baseline.py --config $MA --model $M $HO --conditions direct cot ts_post_strong --tag llama_m500_heldout_baselines
python scripts/sweep_steer.py --config $MA --vectors $V1M $STEER --max-new-tokens 1536 --conds cot random --tag llama_m500_heldout_v1math
python scripts/sweep_steer.py --config $MA --vectors $V1G $STEER --max-new-tokens 1536 --conds cot --tag llama_m500_heldout_v1gsm8k

echo "[5] CRUXEval held-out: Direct, CoT; Direct + {GSM8K, CRUXEval} v1, random"; date
python scripts/eval_baseline.py --config $CR --model $M $HO --conditions direct cot --tag llama_crux_heldout_baselines
python scripts/sweep_steer.py --config $CR --vectors $V1G $STEER --max-new-tokens 1536 --conds cot random --tag llama_crux_heldout_v1gsm8k
python scripts/sweep_steer.py --config $CR --vectors $V1C $STEER --max-new-tokens 1536 --conds cot --tag llama_crux_heldout_v1crux

echo "[6] culture held-out: Direct, CoT; Direct + {GSM8K, culture} v1, random"; date
python scripts/eval_baseline.py --config $CU --model $M $HO --conditions direct cot --tag llama_culturalbench_heldout_baselines
python scripts/sweep_steer.py --config $CU --vectors $V1G $STEER --max-new-tokens 1024 --conds cot random --tag llama_culturalbench_heldout_v1gsm8k
python scripts/sweep_steer.py --config $CU --vectors $V1U $STEER --max-new-tokens 1024 --conds cot --tag llama_culturalbench_heldout_v1own

echo "[7] contrast controls on GSM8K held-out: cross-question (1-B), code-minus-math (2)"; date
for N in cross_question code_minus_math; do
  python scripts/build_contrast_vector.py --config configs/contrast_vectors.yaml --name $N --model $M --tag llama_contrast_vector
done
VC=$(last llama_contrast_vector_code_minus_math)
NAT=$(python -c "import json; print(round(json.load(open('$VC/natural_alpha.json'))['natural_alpha'][22], 3))")
echo "code_minus_math natural alpha at L22: $NAT"
python scripts/sweep_steer.py --config $G --vectors $(last llama_contrast_vector_cross_question)/vectors.pt $STEER --max-new-tokens 768 --conds cot --tag llama_gsm8k_heldout_v_crossq
python scripts/sweep_steer.py --config $G --vectors $VC/vectors.pt --model $M --layers 22 --alphas $NAT 1.0 --injection one_shot --instruction-key direct --skip-baseline $HO --max-new-tokens 768 --conds cot --tag llama_gsm8k_heldout_v_codemath
rm -f /tmp/GPU_LOCK
echo "ALL_LLAMA_STAGE2_DONE"; date
