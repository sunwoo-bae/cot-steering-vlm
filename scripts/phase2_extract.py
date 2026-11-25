"""Phase 2: verify residual-stream extraction.

Checks (README Phase 2):
  1. hook locations           -> capture at every decoder block
  2. extract one layer        -> shapes reported
  3. tensor shape/semantics   -> hook output == HF output_hidden_states[l+1], exactly, for
                                 layers 0..n-2. The last layer is excluded: HF applies the
                                 final RMSNorm before appending hidden_states[-1], so the raw
                                 block output (what we steer) differs there by construction.
  4. hooks do not alter generation -> greedy token ids identical with and without hooks

Also dumps the (b)-alignment token positions (end of CoT reasoning vs end of Direct prompt)
with decoded context, so the choice of comparison position can be inspected before Phase 4.

Usage:
    python scripts/phase2_extract.py --config configs/baseline_gsm8k.yaml \
        --baseline-run ~/scratch/cot_vector/0922_1233_baseline_gsm8k --n 3
"""
import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot_vector.hooks import ResidualCapture  # noqa: E402
from eval_baseline import load_model  # noqa: E402

log = logging.getLogger("phase2")


def direct_inputs(tok, instruction, question):
    msgs = [{"role": "user", "content": f"{instruction}\n\n{question}"}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True,
                                   return_tensors="pt", return_dict=True).to("cuda")


def cot_forced_inputs(tok, instruction, question, trace):
    """Teacher-force the CoT prompt plus the model's own generated trace.

    Returns (inputs, n_prompt, marker_tok_start) where marker_tok_start is the index of
    the first token of the last 'Final answer' marker inside the trace.
    """
    msgs = [{"role": "user", "content": f"{instruction}\n\n{question}"}]
    prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"]
    enc = tok(trace, add_special_tokens=False, return_offsets_mapping=True)
    low = trace.lower()
    char = low.rfind("final answer")
    marker = None
    if char >= 0:
        for i, (s, e) in enumerate(enc["offset_mapping"]):
            if s <= char < e or s == char:
                marker = len(prompt_ids) + i
                break
    ids = torch.tensor([prompt_ids + enc["input_ids"]], device="cuda")
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, len(prompt_ids), marker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--baseline-run", required=True, help="dir with metrics.jsonl holding CoT traces")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--tag", default="phase2")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "phase2": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    log.info("seed=%d out_dir=%s", seed, out_dir)

    rows = [json.loads(l) for l in open(Path(os.path.expanduser(args.baseline_run)) / "metrics.jsonl")]
    cot = {r["id"]: r for r in rows if r["condition"] == "cot"}
    direct = {r["id"]: r for r in rows if r["condition"] == "direct"}
    ids = [i for i in sorted(cot) if cot[i]["correct"]][: args.n]
    log.info("using %d CoT-correct examples: %s", len(ids), ids)

    tok, model = load_model(cfg["model"])
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    log.info("n_layers=%d d_model=%d", n_layers, d_model)

    ds = __import__("datasets").load_dataset(cfg["data"]["name"], cfg["data"]["config"],
                                             split=cfg["data"]["split"])
    results = {"checks": {}}

    # ---- checks 1-3: shape + semantics against HF's own hidden_states ----
    q = ds[ids[0]]["question"]
    inp = direct_inputs(tok, cfg["conditions"]["direct"]["instruction"], q)
    layers = list(range(n_layers))
    with torch.no_grad(), ResidualCapture(model, layers) as cap:
        out = model(**inp, output_hidden_states=True)
    hs = out.hidden_states
    log.info("captured layers=%d shape=%s (expect [1, %d, %d])",
             len(cap.acts), tuple(cap.acts[0].shape), inp["input_ids"].shape[1], d_model)
    devs = [(cap.acts[l] - hs[l + 1].detach().to(torch.float32).cpu()).abs().max().item() for l in layers]
    max_dev = max(devs[:-1])
    log.info("CHECK semantics: max|hook - hidden_states[l+1]| = %.3e over layers 0..%d "
             "(layer %d excluded, final-RMSNorm dev=%.3e)", max_dev, n_layers - 2, n_layers - 1, devs[-1])
    results["checks"]["semantics_max_abs_dev"] = max_dev
    results["checks"]["semantics_last_layer_dev"] = devs[-1]
    results["checks"]["semantics_ok"] = max_dev == 0.0

    norms = [cap.acts[l][0, -1].norm().item() for l in layers]
    log.info("residual norm at last prompt token, layers 0/7/14/21/27: %s",
             [round(norms[l], 1) for l in [0, 7, 14, 21, n_layers - 1]])
    results["residual_norm_last_prompt_token_by_layer"] = norms

    # ---- check 4: hooks must not alter generation ----
    same = True
    for i in ids:
        inp = direct_inputs(tok, cfg["conditions"]["direct"]["instruction"], ds[i]["question"])
        gen = dict(max_new_tokens=cfg["conditions"]["direct"]["max_new_tokens"], do_sample=False,
                   temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        with torch.no_grad():
            base = model.generate(**inp, **gen)
        with torch.no_grad(), ResidualCapture(model, layers):
            hooked = model.generate(**inp, **gen)
        ok = base.shape == hooked.shape and torch.equal(base, hooked)
        same &= ok
        log.info("CHECK no-interference id=%d identical=%s (%d tokens)", i, ok, base.shape[1] - inp["input_ids"].shape[1])
    results["checks"]["generation_unchanged"] = bool(same)

    # ---- (b) alignment positions ----
    align = []
    for i in ids:
        trace = cot[i]["output"]
        inp_c, n_prompt, marker = cot_forced_inputs(
            tok, cfg["conditions"]["cot"]["instruction"], ds[i]["question"], trace)
        if marker is None:
            log.warning("id=%d: no 'Final answer' marker found in trace", i)
            continue
        with torch.no_grad(), ResidualCapture(model, layers) as cap_c:
            model(**inp_c)
        inp_d = direct_inputs(tok, cfg["conditions"]["direct"]["instruction"], ds[i]["question"])
        with torch.no_grad(), ResidualCapture(model, layers) as cap_d:
            model(**inp_d)

        ids_c = inp_c["input_ids"][0].tolist()
        p_last_reason = marker - 1                      # end of reasoning, before the marker
        p_marker_end = marker + 2                       # ':' of 'Final answer:' -> next token is the answer
        rec = {
            "id": i, "n_prompt_cot": n_prompt, "seq_len_cot": len(ids_c),
            "seq_len_direct": int(inp_d["input_ids"].shape[1]), "marker_tok": marker,
            "ctx_before_marker": tok.decode(ids_c[max(0, marker - 12):marker]),
            "tok_at_last_reason": tok.decode([ids_c[p_last_reason]]),
            "ctx_at_marker_end": tok.decode(ids_c[marker:p_marker_end + 1]),
            "tok_after_marker_end": tok.decode([ids_c[p_marker_end + 1]]) if p_marker_end + 1 < len(ids_c) else None,
        }
        for name, p in [("last_reason", p_last_reason), ("marker_end", p_marker_end)]:
            for l in [7, 14, 21]:
                hc = cap_c.acts[l][0, p]
                hd = cap_d.acts[l][0, -1]
                rec[f"L{l}_{name}_norm_cot"] = round(hc.norm().item(), 2)
                rec[f"L{l}_{name}_norm_direct"] = round(hd.norm().item(), 2)
                rec[f"L{l}_{name}_norm_diff"] = round((hc - hd).norm().item(), 2)
        align.append(rec)
        log.info("id=%d seq_cot=%d marker_tok=%d | before marker: ...%r | marker: %r -> next %r",
                 i, len(ids_c), marker, rec["ctx_before_marker"][-60:], rec["ctx_at_marker_end"],
                 rec["tok_after_marker_end"])
        log.info("   L14 ||h_cot||=%.1f ||h_direct||=%.1f ||diff||=%.1f (last_reason)",
                 rec["L14_last_reason_norm_cot"], rec["L14_last_reason_norm_direct"],
                 rec["L14_last_reason_norm_diff"])
    results["alignment"] = align

    results["max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
    log.info("max_memory_allocated=%.2fGB", results["max_memory_allocated_gb"])
    with open(out_dir / "summary.json", "w") as f:
        json.dump(results, f, indent=2)
    log.info("PASS=%s wrote %s", results["checks"]["semantics_ok"] and results["checks"]["generation_unchanged"],
             out_dir / "summary.json")


if __name__ == "__main__":
    main()
