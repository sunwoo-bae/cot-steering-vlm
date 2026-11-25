"""Oracle patching at the answer position: does a problem's OWN post-reasoning state, placed
where the answer is chosen, make the model answer correctly with zero reasoning tokens?

Receiver: Direct prompt + prefilled "Final answer: "  (next token = first answer digit)
Donor:    CoT prompt + the model's own CoT trace (from the 200-problem baseline run) + "Final answer: "
Both are read at the trailing space of the marker. Qwen tokenizes "Final answer: 240" as
Final | answer | : | ' ' | 2 | 4 | 0, so the token after ":" is a space; the first digit is chosen
at the space position, and that is where the patch must go. At layer L of the receiver's ":" the residual is REPLACED
by a donor state (one-shot, prefill only). No reasoning tokens are generated.

Conditions per layer (dev 50):
  none      no patch
  oracle    donor = the same problem's CoT state
  shuffled  donor = a different dev problem's CoT state (fixed derangement)
  mean      h + mean_{j != i}(h_CoT_j - h_Direct_j)   (problem-independent part only)

Besides accuracy, each cell records how often the prediction equals the DONOR's CoT answer. If
"shuffled" outputs the donor's answer, the patched state carries a readable answer and "oracle"
succeeding is answer copying, not computation. The layer where copying starts shows where the
answer becomes readable in the CoT state.

Usage:
    python scripts/oracle_patch.py --config configs/baseline_gsm8k.yaml \
        --baseline-run ~/scratch/cot_vector/0922_1233_baseline_gsm8k
"""
import argparse, json, logging, os, random, re, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot_vector.gsm8k import load_subset, normalize  # noqa: E402
from cot_vector.hooks import ResidualCapture  # noqa: E402
from eval_baseline import load_model  # noqa: E402

log = logging.getLogger("oracle")
MARKER = "Final answer: "
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


class Replace:
    """Replace the residual at the last position of `layer` with `target` (prefill only, once)."""
    def __init__(self, model, layer, target, add=False):
        self.model, self.layer, self.target, self.add, self.n, self.h = model, layer, target, add, 0, None
    def _hook(self, mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.n or h.shape[1] == 1:
            return out
        h = h.clone()
        t = self.target.to(h.device, torch.float32)
        h[:, -1] = ((h[:, -1].float() + t) if self.add else t).to(h.dtype)
        self.n += 1
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    def __enter__(self):
        self.h = self.model.model.layers[self.layer].register_forward_hook(self._hook); return self
    def __exit__(self, *e):
        self.h.remove(); return False


def first_number(text):
    m = _NUM.search(text.split("\n")[0])
    return normalize(m.group()) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--baseline-run", required=True, help="run holding the dev problems' CoT traces")
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(0, 27, 2)) + [27])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--tag", default="oracle_patch")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "oracle": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    d = cfg["data"]
    ex = load_subset(d["name"], d["config"], d["split"], args.n, seed, offset=0)
    rows = [json.loads(l) for l in open(Path(os.path.expanduser(args.baseline_run)) / "metrics.jsonl")]
    cot = {r["id"]: r for r in rows if r["condition"] == "cot"}
    assert all(e["id"] in cot for e in ex), "dev problems must have CoT traces in the baseline run"
    n = len(ex)
    perm = list(range(n)); rng = random.Random(seed)
    while True:                                   # derangement: nobody gets their own donor
        rng.shuffle(perm)
        if all(perm[k] != k for k in range(n)): break
    log.info("seed=%d out_dir=%s n=%d layers=%s", seed, out_dir, n, args.layers)

    tok, model = load_model(cfg["model"])
    L_all = list(range(model.config.num_hidden_layers))
    marker_ids = tok(MARKER, add_special_tokens=False)["input_ids"]

    def prompt_ids(kind, q):
        msgs = [{"role": "user", "content": f"{cfg['conditions'][kind]['instruction']}\n\n{q}"}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"]

    def T(ids):
        t = torch.tensor([ids], device="cuda"); return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    # ---- states at ":" for every dev problem, all layers ----
    recv_ids, HC, HD, n_appended = [], [], [], 0
    for e in ex:
        trace = cot[e["id"]]["output"]
        k = trace.lower().rfind("final answer")
        if k >= 0:
            prefix = trace[:k]
        else:                                     # no marker in the trace: append one after it
            prefix = trace.rstrip() + "\n\n"; n_appended += 1
        donor = prompt_ids("cot", e["question"]) + tok(prefix, add_special_tokens=False)["input_ids"] + marker_ids
        recv = prompt_ids("direct", e["question"]) + marker_ids
        with torch.no_grad(), ResidualCapture(model, L_all) as c:
            model(**T(donor))
        HC.append(torch.stack([c.acts[l][0, -1] for l in L_all]))
        with torch.no_grad(), ResidualCapture(model, L_all) as c:
            model(**T(recv))
        HD.append(torch.stack([c.acts[l][0, -1] for l in L_all]))
        recv_ids.append(recv)
    HC, HD = torch.stack(HC), torch.stack(HD)       # [n, L, d]
    log.info("extracted answer-position states for %d problems (%d traces had no marker; one was appended)", n, n_appended)
    assert tok.decode([recv_ids[0][-1]]) == " ", "receiver must end on the space after ':'"

    cot_pred = {e["id"]: cot[e["id"]]["pred"] for e in ex}
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    cells, mf = [], open(out_dir / "metrics.jsonl", "w")

    def run(name, layer, make):
        t0, recs = time.perf_counter(), []
        for k, e in enumerate(ex):
            ctx = make(k)
            with torch.no_grad():
                if ctx is None:
                    o = model.generate(**T(recv_ids[k]), **gen)
                else:
                    with ctx:
                        o = model.generate(**T(recv_ids[k]), **gen)
            text = tok.decode(o[0, len(recv_ids[k]):], skip_special_tokens=True)
            pred = first_number(text)
            donor_id = ex[perm[k]]["id"] if name == "shuffled" else e["id"]
            r = {"condition": name, "layer": layer, "id": e["id"], "gold": e["gold"], "pred": pred,
                 "correct": pred == e["gold"], "cot_pred": cot_pred[e["id"]],
                 "donor_id": donor_id, "donor_cot_pred": cot_pred[donor_id],
                 "matches_donor_cot": pred is not None and pred == cot_pred[donor_id],
                 "first_digit_matches_donor": bool(pred and cot_pred[donor_id] and pred[0] == cot_pred[donor_id][0]),
                 "output": text}
            recs.append(r); mf.write(json.dumps(r, ensure_ascii=False) + "\n")
        mf.flush()
        c = {"condition": name, "layer": layer, "accuracy": float(np.mean([r["correct"] for r in recs])),
             "matches_donor_cot": float(np.mean([r["matches_donor_cot"] for r in recs])),
             "first_digit_matches_donor": float(np.mean([r["first_digit_matches_donor"] for r in recs])),
             "unparseable": int(sum(r["pred"] is None for r in recs))}
        cells.append(c)
        log.info("%-9s L%-4s acc=%.2f  matches_donor_answer=%.2f  first_digit_matches_donor=%.2f  unparseable=%d  [%.0fs]",
                 name, layer, c["accuracy"], c["matches_donor_cot"], c["first_digit_matches_donor"],
                 c["unparseable"], time.perf_counter() - t0)

    run("none", None, lambda k: None)
    for L in args.layers:
        diff = HC[:, L] - HD[:, L]
        run("oracle", L, lambda k, L=L: Replace(model, L, HC[k, L]))
        run("shuffled", L, lambda k, L=L: Replace(model, L, HC[perm[k], L]))
        run("mean", L, lambda k, L=L, diff=diff: Replace(
            model, L, diff[torch.arange(n) != k].mean(0), add=True))

    mf.close()
    cot_acc = float(np.mean([cot[e["id"]]["correct"] for e in ex]))
    summary = {"cells": cells, "cot_accuracy_dev": cot_acc, "n_marker_appended": n_appended,
               "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("CoT accuracy on these problems (the oracle ceiling if answers are copied) = %.2f", cot_acc)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir / "summary.json")
    log.info("ORACLE_DONE")


if __name__ == "__main__":
    main()
