"""Independent re-implementation check of the start-vector result (layer 22, alpha=1, one-shot).

Does NOT import cot_vector.hooks, the project parser, or any other experiment script. It
re-derives everything from the config's prompt text and the saved run files, and checks:

  A. splits      : dev ids and construction ids recomputed from the seed; disjoint
  B. prompts     : the exact Direct / CoT strings the model sees
  C. baseline    : Direct on dev reproduces 0.340, and matches the earlier 200-run per id
  D. vector      : v_l recomputed with HF output_hidden_states (no hooks), from the prompt
                   alone (no trace), equals the saved vector for layers 0-26
  E. injection   : a freshly written hook (plain add, last prompt token, prefill only) on
                   layer 22 reproduces the steered outputs token-for-token; alpha=0 is a no-op;
                   random control reproduces
  F. scoring     : an independent strict parser ("Final answer:" then first number) agrees
                   with the logged correctness
"""
import json, os, random, re, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

CFG = "configs/baseline_gsm8k.yaml"
VEC = os.path.expanduser("~/scratch/cot_vector/0929_0411_vector_start/vectors.pt")
SWEEP = os.path.expanduser("~/scratch/cot_vector/0929_0411_sweep_start/metrics.jsonl")
BASE200 = os.path.expanduser("~/scratch/cot_vector/0922_1233_baseline_gsm8k/metrics.jsonl")
LAYER, ALPHA = 22, 1.0

cfg = yaml.safe_load(open(CFG))
out = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_verify_start"
out.mkdir(parents=True, exist_ok=False)
logf = open(out / "stdout.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
yaml.safe_dump({**cfg, "verify": {"vector": VEC, "sweep": SWEEP, "layer": LAYER, "alpha": ALPHA}},
               open(out / "config.yaml", "w"), sort_keys=False)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
checks = {}

# ---------- A. splits ----------
ds = load_dataset("openai/gsm8k", "main", split="test")
perm = list(range(len(ds))); random.Random(cfg["seed"]).shuffle(perm)
dev, construct = perm[:50], perm[200:250]
blob = torch.load(VEC)
vec_ids = blob["ids"]
checks["A_vector_ids_in_construction"] = set(vec_ids) <= set(construct)
checks["A_dev_construction_disjoint"] = set(dev).isdisjoint(construct)
log(f"A. dev[:5]={dev[:5]}  construct[:5]={construct[:5]}  vector ids={len(vec_ids)} "
    f"subset_of_construct={checks['A_vector_ids_in_construction']}  disjoint={checks['A_dev_construction_disjoint']}")
gold = {i: str(ds[i]["answer"]).split("####")[-1].strip().replace(",", "") for i in dev}

# ---------- B. prompts ----------
tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
def prompt_ids(kind, q):
    msgs = [{"role": "user", "content": f"{cfg['conditions'][kind]['instruction']}\n\n{q}"}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"]
q0 = ds[dev[0]]["question"]
for k in ["direct", "cot"]:
    ids = prompt_ids(k, q0)
    log(f"B. {k} prompt ({len(ids)} tok, last={tok.decode([ids[-1]])!r}):\n" + tok.decode(ids))

# ---------- model ----------
torch.cuda.set_per_process_memory_fraction(cfg["model"]["gpu_memory_fraction"])
model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], dtype=torch.bfloat16).to("cuda").eval()
def T(ids): t = torch.tensor([ids], device="cuda"); return {"input_ids": t, "attention_mask": torch.ones_like(t)}

# ---------- D. vector recomputed without hooks, prompt only ----------
t0 = time.time()
HC, HD = [], []
with torch.no_grad():
    for i in vec_ids:
        q = ds[i]["question"]
        hc = model(**T(prompt_ids("cot", q)), output_hidden_states=True).hidden_states
        hd = model(**T(prompt_ids("direct", q)), output_hidden_states=True).hidden_states
        HC.append(torch.stack([hc[l + 1][0, -1].float().cpu() for l in range(28)]))
        HD.append(torch.stack([hd[l + 1][0, -1].float().cpu() for l in range(28)]))
HC, HD = torch.stack(HC), torch.stack(HD)
v_re = (HC - HD).mean(0)
cs = torch.nn.functional.cosine_similarity
for l in [0, 6, 14, 22, 26, 27]:
    c = cs(v_re[l], blob["v_mean"][l], dim=0).item()
    d = (v_re[l] - blob["v_mean"][l]).abs().max().item()
    log(f"D. layer {l:>2}: cos(recomputed, saved)={c:.6f}  max|diff|={d:.2e}"
        + ("   (layer 27: HF applies final RMSNorm to hidden_states[-1]; saved = raw block output, mismatch expected)" if l == 27 else ""))
checks["D_vector_layer22_matches"] = cs(v_re[22], blob["v_mean"][22], dim=0).item() > 0.9999
checks["D_layers0_26_match"] = all(cs(v_re[l], blob["v_mean"][l], dim=0).item() > 0.9999 for l in range(27))
log(f"D. done in {time.time()-t0:.0f}s  ||v22||={v_re[22].norm():.2f}")

# ---------- E. independent injection hook ----------
class Add:
    def __init__(self, v, alpha): self.v = v / v.norm(); self.alpha = alpha; self.n = 0
    def __call__(self, mod, args, output):
        h = output[0] if isinstance(output, tuple) else output
        if self.n or h.shape[1] == 1: return output          # prefill only, once
        h = h.clone()
        last = h[:, -1].float()
        h[:, -1] = (last + self.alpha * last.norm(dim=-1, keepdim=True) * self.v.to(h.device)).to(h.dtype)
        self.n += 1
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

def gen(q, vec=None, alpha=0.0):
    ids = prompt_ids("direct", q)
    hook = Add(vec, alpha) if vec is not None else None
    hd = model.model.layers[LAYER].register_forward_hook(hook) if hook else None
    try:
        with torch.no_grad():
            o = model.generate(**T(ids), max_new_tokens=448, do_sample=False, temperature=None,
                               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    finally:
        if hd: hd.remove()
    return tok.decode(o[0, len(ids):], skip_special_tokens=True), int(o.shape[1] - len(ids)), (hook.n if hook else 0)

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def strict(text):
    m = re.search(r"final answer\s*[:：]?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", text, re.I)
    s = m.group(1) if m else (NUM.findall(text) or [None])[-1]
    if s is None: return None
    s = s.replace(",", "").rstrip(".")
    try: f = float(s)
    except ValueError: return None
    return str(int(f)) if f == int(f) else repr(f)

sweep = [json.loads(l) for l in open(SWEEP)]
S = {(r["condition"], r["layer"], r["alpha"], r["injection"], r["id"]): r for r in sweep}
base200 = {r["id"]: r for r in (json.loads(l) for l in open(BASE200)) if r["condition"] == "direct"}
rnd = torch.randn(3584, generator=torch.Generator().manual_seed(cfg["seed"] + 1000 + LAYER))

mf = open(out / "metrics.jsonl", "w")
res = {}
for name, vec, a in [("none", None, 0.0), ("alpha0", blob["v_mean"][LAYER], 0.0),
                     ("cot", blob["v_mean"][LAYER], ALPHA), ("random", rnd, ALPHA)]:
    t0 = time.time(); acc = 0; toks = []; same = 0; applied = 0
    for i in dev:
        text, n, ap = gen(ds[i]["question"], vec, a)
        ok = strict(text) == gold[i]; acc += ok; toks.append(n); applied += ap
        key = ("none", None, 0.0, "none", i) if name in ("none", "alpha0") else (name, LAYER, ALPHA, "one_shot", i)
        same += (S[key]["output"] == text) if key in S else 0
        mf.write(json.dumps({"condition": name, "id": i, "gold": gold[i], "pred": strict(text), "correct": ok,
                             "generated_tokens": n, "output": text}, ensure_ascii=False) + "\n")
    res[name] = {"acc": acc / 50, "mean_tok": float(np.mean(toks)), "identical_to_sweep": same, "hook_calls": applied}
    log(f"E. {name:<7} acc={acc/50:.3f}  mean_tokens={np.mean(toks):6.1f}  "
        f"outputs identical to logged sweep: {same}/50  hook applied: {applied} times  [{time.time()-t0:.0f}s]")
mf.flush()

checks["C_direct_reproduces_0.34"] = abs(res["none"]["acc"] - 0.34) < 1e-9
none_rows = [json.loads(l) for l in open(out / "metrics.jsonl") if json.loads(l)["condition"] == "none"]
checks["C_direct_matches_200run_per_id"] = all(r["correct"] == base200[r["id"]]["correct"] for r in none_rows)
checks["E_alpha0_is_noop"] = res["alpha0"]["identical_to_sweep"] == 50
checks["E_cot_reproduces_token_for_token"] = res["cot"]["identical_to_sweep"] == 50
checks["E_random_reproduces"] = res["random"]["identical_to_sweep"] == 50
checks["E_hook_once_per_problem"] = res["cot"]["hook_calls"] == 50
cot_rows = [json.loads(l) for l in open(out / "metrics.jsonl") if json.loads(l)["condition"] == "cot"]
checks["F_strict_parser_agrees_with_log"] = all(r["correct"] == S[("cot", LAYER, ALPHA, "one_shot", r["id"])]["correct"] for r in cot_rows)

log("\n=== CHECKS ===")
for k, v in checks.items(): log(f"  {'PASS' if v else 'FAIL'}  {k}")
log(f"max_memory_allocated={torch.cuda.max_memory_allocated()/2**30:.2f}GB")
json.dump({"checks": checks, "results": res}, open(out / "summary.json", "w"), indent=2)
log(f"wrote {out}")
