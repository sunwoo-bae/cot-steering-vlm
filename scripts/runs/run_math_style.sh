#!/bin/bash
set -e
cd /home/sunwoo/proj/cot_vector
source .venv/bin/activate
NEG=$(ls -d ~/scratch/cot_vector/*_construct_concise_candidates | tail -1)
python scripts/build_vector.py --config configs/baseline_gsm8k.yaml --construct-run ~/scratch/cot_vector/0922_1331_construct \
  --neg-run "$NEG" --position end --pos-key cot --neg-key mathcentric --tag vector_style_math
VEC=$(ls -d ~/scratch/cot_vector/*_vector_style_math | tail -1)/vectors.pt
echo "VECTOR=$VEC"
python - <<PY
import torch
cs=torch.nn.functional.cosine_similarity
V=torch.load("$VEC"); V1=torch.load("/home/sunwoo/scratch/cot_vector/0929_0411_vector_start/vectors.pt")
V2=torch.load("/home/sunwoo/scratch/cot_vector/0929_0808_vector_style_end/vectors.pt")
l=22; v=V['v_mean'][l]
print("DIAG L22 consistency=%.3f norm_ratio=%.2f cos_v_on=%+.3f cos_v2_brief_end=%+.3f" % (
  v.norm()/V['per_example'][:,l].norm(dim=-1).mean(), v.norm()/V['h_direct'][:,l].norm(dim=-1).mean(),
  cs(v,V1['v_mean'][l],dim=0), cs(v,V2['v_mean'][l],dim=0)))
PY
python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml --vectors "$VEC" --n 50 --offset 0 \
  --layers 22 --alphas 0.05 0.1 0.2 0.3 --injection every_step --max-new-tokens 448 \
  --instruction-key cot --conds neg random --tag cot_minus_mathstyle_every
rm -f /tmp/GPU_LOCK
echo PIPELINE_DONE
