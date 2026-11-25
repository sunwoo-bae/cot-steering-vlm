"""Phase 4c: give the model non-verbal thinking slots and steer DURING them.

Neither one-shot nor every-step injection touches a "reasoning moment": the Direct condition
emits ~7 tokens ("Final answer: 17.5"), so one-shot hits the position before the answer and
every-step hits the answer tokens themselves. There is no reasoning phase to steer.

This script creates one. The input is

    <Direct prompt> <slot> x K  "Final answer:"

so the model is given K filler positions to compute in, the CoT direction is injected at
exactly those K positions, and the answer is forced by prefilling the marker. Consequences:
  - the intervention lands on "thinking" positions, not on answer tokens;
  - the answer tokens are never perturbed, so format collapse is structurally impossible
    (this is what broke the every-step runs);
  - no reasoning text can be emitted, so the zero-token condition is enforced by construction.

Sweeping K gives an accuracy-vs-budget curve for a training-free latent intervention.

Conditions: cot (+v), random (norm-matched), and slots_only (alpha=0, the control that says
whether filler positions alone do anything without a direction).

Usage:
    python scripts/slots_steer.py --config configs/baseline_gsm8k.yaml \
        --vectors ~/scratch/cot_vector/<run>/vectors.pt --n 50 \
        --slots 0 1 2 4 8 16 32 --layers 6 14 22 --alphas 0.5 1 2
"""
import argparse
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import re

from cot_vector.gsm8k import load_subset, normalize  # noqa: E402

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
from cot_vector.hooks import ResidualSteer  # noqa: E402
from eval_baseline import load_model  # noqa: E402

log = logging.getLogger("slots")

SLOT = "."
MARKER = "Final answer:"


def build_inputs(tok, instruction, question, n_slots):
    """Return (inputs, slot_positions). Answer generation starts right after MARKER."""
    msgs = [{"role": "user", "content": f"{instruction}\n\n{question}"}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"]
    slot_ids = tok(SLOT * n_slots, add_special_tokens=False)["input_ids"] if n_slots else []
    if n_slots and len(slot_ids) != n_slots:      # keep one slot == one token
        slot_ids = tok(SLOT, add_special_tokens=False)["input_ids"] * n_slots
    marker_ids = tok(MARKER, add_special_tokens=False)["input_ids"]
    ids = prompt + slot_ids + marker_ids
    positions = list(range(len(prompt), len(prompt) + len(slot_ids)))
    t = torch.tensor([ids], device="cuda")
    return {"input_ids": t, "attention_mask": torch.ones_like(t)}, positions


@torch.no_grad()
def run_one(tok, model, instr, ex, n_slots, gen, make_steer):
    inp, pos = build_inputs(tok, instr, ex["question"], n_slots)
    n_in = inp["input_ids"].shape[1]
    steer = make_steer(pos) if pos else None
    t0 = time.perf_counter()
    if steer is None:
        out = model.generate(**inp, **gen)
    else:
        with steer:
            out = model.generate(**inp, **gen)
    latency = time.perf_counter() - t0
    gen_text = tok.decode(out[0, n_in:], skip_special_tokens=True)
    # The answer is prefilled as "Final answer:", so the prediction is the FIRST number on
    # the first generated line. Without a format instruction the model may answer in prose
    # and then start a reasoning trace ("... 12 novels.\n\nStep-by-step: 1. ..."), and the
    # generic last-number parser would then read a number from that trace.
    first_line = gen_text.split("\n")[0]
    m = _NUM_RE.search(first_line)
    pred = normalize(m.group()) if m else None
    return {"pred": pred, "correct": pred is not None and pred == ex["gold"],
            "generated_tokens": int(out.shape[1] - n_in), "n_slots": n_slots,
            "latency_s": round(latency, 3), "output": gen_text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--slots", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16, 32])
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 14, 22])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--instruction-key", default="direct",
                    help="which config condition's instruction to use for the prompt")
    ap.add_argument("--tag", default="slots")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "slots": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    d = cfg["data"]
    examples = load_subset(d["name"], d["config"], d["split"], args.n, seed, offset=args.offset)
    log.info("seed=%d out_dir=%s n=%d offset=%d", seed, out_dir, len(examples), args.offset)
    v_mean = torch.load(os.path.expanduser(args.vectors))["v_mean"]

    tok, model = load_model(cfg["model"])
    instr = cfg["conditions"][args.instruction_key]["instruction"]
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)

    cells = []
    mf = open(out_dir / "metrics.jsonl", "w")

    def record(name, K, layer, alpha, make_steer):
        t0 = time.perf_counter()
        recs = []
        for ex in examples:
            r = run_one(tok, model, instr, ex, K, gen, make_steer)
            r.update(condition=name, layer=layer, alpha=alpha, id=ex["id"], gold=ex["gold"])
            recs.append(r); mf.write(json.dumps(r, ensure_ascii=False) + "\n")
        mf.flush()
        cell = {"condition": name, "n_slots": K, "layer": layer, "alpha": alpha, "n": len(recs),
                "accuracy": sum(r["correct"] for r in recs) / len(recs),
                "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in recs])),
                "unparseable": int(sum(r["pred"] is None for r in recs))}
        cells.append(cell)
        log.info("%-10s K=%-3d L%-4s a=%-5s acc=%.3f  gen_tok=%4.1f  unparseable=%d  [%.0fs]",
                 name, K, layer, alpha, cell["accuracy"], cell["mean_generated_tokens"],
                 cell["unparseable"], time.perf_counter() - t0)
        return cell

    # K=0 with no steering: the forced-answer zero-token baseline
    base = record("slots_only", 0, None, 0.0, lambda pos: None)

    for K in args.slots:
        if K == 0:
            continue
        record("slots_only", K, None, 0.0, lambda pos: None)
        for l in args.layers:
            v = v_mean[l]
            r = torch.randn(v.shape[0], generator=torch.Generator().manual_seed(seed + 1000 + l))
            for a in args.alphas:
                for name, vec in [("cot", v), ("random", r)]:
                    record(name, K, l, a, lambda pos, vec=vec, l=l, a=a: ResidualSteer(
                        model, l, vec, alpha=a, pos=pos, norm_preserving=True))

    mf.close()
    summary = {"baseline_K0": base, "cells": cells,
               "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    best = max((c for c in cells if c["condition"] == "cot"), key=lambda c: c["accuracy"], default=None)
    if best:
        log.info("BEST cot cell: K=%d L%d alpha=%s acc=%.3f (K=0 baseline=%.3f)",
                 best["n_slots"], best["layer"], best["alpha"], best["accuracy"], base["accuracy"])
        summary["best_cot_cell"] = best
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir)


if __name__ == "__main__":
    main()
