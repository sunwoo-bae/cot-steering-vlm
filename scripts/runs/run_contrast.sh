#!/bin/bash
# Contrast-vector controls (layer 22, one-shot at the last prompt token, Direct prompt):
#   1-A instruction-only CoT-vs-Direct vector   -> GSM8K, CRUXEval held-out
#   1-B CoT+culture questions vs Direct+math questions -> GSM8K held-out
#   2   Direct+code questions vs Direct+math questions (same wording) -> GSM8K, MATH held-out
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
S=~/scratch/cot_vector
CC=configs/contrast_vectors.yaml
last() { ls -d $S/*_$1 2>/dev/null | tail -1; }
echo "sunwoo contrast-vector controls $(date) ~1h" > /tmp/GPU_LOCK
echo "[0] build vectors"; date
for N in repro_math_v1 instr_only cross_question code_minus_math; do
  python scripts/build_contrast_vector.py --config $CC --name $N
done
python - <<EOF
import torch
a = torch.load("$(last contrast_vector_repro_math_v1)/vectors.pt")["v_mean"]
b = torch.load("$S/0929_1628_m500_vector_start/vectors.pt")["v_mean"]
c = torch.nn.functional.cosine_similarity(a, b, dim=-1)
print("repro vs MATH v1 cosine: min %.4f  L22 %.4f" % (c.min(), c[22]))
assert c.min() > 0.99, "contrast builder does not reproduce build_vector.py"
EOF
STEER="--layers 22 --injection one_shot --instruction-key direct --skip-baseline"
VA=$(last contrast_vector_instr_only)/vectors.pt
VB=$(last contrast_vector_cross_question)/vectors.pt
VC=$(last contrast_vector_code_minus_math)
NAT=$(python -c "import json; print(round(json.load(open('$VC/natural_alpha.json'))['natural_alpha'][22], 3))")
echo "code_minus_math natural alpha at L22: $NAT"

echo "[1-A] instruction-only vector"; date
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $VA --n 100 --offset 100 $STEER --alphas 1.0 --max-new-tokens 768 --conds cot --tag gsm8k_heldout_v_instronly
python scripts/sweep_steer.py --config configs/baseline_cruxeval.yaml --vectors $VA --n 100 --offset 100 $STEER --alphas 1.0 --max-new-tokens 1536 --conds cot --tag crux_heldout_v_instronly
echo "[1-B] cross-question vector"; date
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $VB --n 100 --offset 100 $STEER --alphas 1.0 --max-new-tokens 768 --conds cot --tag gsm8k_heldout_v_crossq
echo "[2] code-minus-math vector"; date
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors $VC/vectors.pt --n 100 --offset 100 $STEER --alphas $NAT 1.0 --max-new-tokens 768 --conds cot random --tag gsm8k_heldout_v_codemath
python scripts/sweep_steer.py --config configs/baseline_math500.yaml --vectors $VC/vectors.pt --n 100 --offset 100 $STEER --alphas $NAT 1.0 --max-new-tokens 1536 --conds cot --tag m500_heldout_v_codemath
rm -f /tmp/GPU_LOCK
echo "ALL_CONTRAST_DONE"; date
