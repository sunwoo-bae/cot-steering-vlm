"""Phase 4b: steer Direct generation with the CoT vector and sweep layer x alpha.

Conditions per (layer, alpha):
    cot     h' = rotate(h, +v_l)      the CoT direction (end of reasoning)
    neg     h' = rotate(h, -v_l)      directional control
    random  h' = rotate(h,  r_l)      norm-matched random direction, same seed per layer
    mid     h' = rotate(h, +m_l)      position control: same contrast taken at an arbitrary
                                      position inside the trace instead of at the end of
                                      reasoning. cos(v_l, m_l) is ~0.7 in mid layers, so if
                                      `mid` steers as well as `cot`, the end-of-reasoning
                                      position carries no reasoning-specific signal.

alpha=0 is run once as `none` and must reproduce the Direct baseline exactly.

Injection is one-shot at the final Direct-prompt token and norm-preserving, so alpha is a
rotation angle rather than a magnitude change (plain addition takes the model
off-distribution past alpha~2 and confounds direction with magnitude).

Both accuracy AND reasoning-token counts are recorded: a vector that raises accuracy by
making the model emit a reasoning trace is triggering CoT, not recovering a latent state,
and only the token counts distinguish the two.

Usage:
    python scripts/sweep_steer.py --config configs/baseline_gsm8k.yaml \
        --vectors ~/scratch/cot_vector/<run>/vectors.pt --n 50 --offset 0 \
        --layers 6 10 14 18 22 --alphas 0.5 1 2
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
from cot_vector.tasks import GSM8K, get_task  # noqa: E402

TASK = GSM8K   # set from the config (main() here, or by scripts that import run_one)
from cot_vector.hooks import ResidualSteer  # noqa: E402
from eval_baseline import build_inputs, load_model  # noqa: E402

log = logging.getLogger("sweep")


@torch.no_grad()
def run_one(tok, model, instr, ex, gen, steer):
    if "answer_form" in ex:   # MathVerse: option letter vs value, same as eval_baseline
        instr = instr.replace("<answer>", ex["answer_form"])
    inp = build_inputs(tok, instr, ex["question"], image=ex.get("image"))   # VLM: [image, text]
    tok = getattr(tok, "tokenizer", tok)
    n_prompt = inp["input_ids"].shape[1]
    t0 = time.perf_counter()
    if steer is None:
        out = model.generate(**inp, **gen)
    else:
        with steer:
            out = model.generate(**inp, **gen)
    latency = time.perf_counter() - t0
    norm_ratio = getattr(steer, "last_norm_ratio", None) if steer is not None else None
    text = tok.decode(out[0, n_prompt:], skip_special_tokens=True)
    pred = TASK.extract_last(text)
    n_reason = len(tok(TASK.reasoning_prefix(text), add_special_tokens=False)["input_ids"])
    pred_first = TASK.extract_first(text)
    return {"pred": pred, "correct": TASK.is_correct(pred, ex["gold"]), "norm_ratio": norm_ratio,
            "pred_first": pred_first, "correct_first": TASK.is_correct(pred_first, ex["gold"]),
            "n_markers": TASK.count_markers(text),
            "generated_tokens": int(out.shape[1] - n_prompt), "reasoning_tokens": n_reason,
            "latency_s": round(latency, 3), "output": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--control-vectors", default=None,
                    help="control_vectors.pt from vector_controls.py; adds the `mid` condition")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 10, 14, 18, 22])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 2.0])
    ap.add_argument("--injection", nargs="+", default=["one_shot", "every_step"],
                    choices=["one_shot", "every_step"],
                    help="when the vector is applied: once at the last prompt token, or at "
                         "every decoding step")
    ap.add_argument("--norm-preserving", action="store_true",
                    help="rescale the steered residual to its original norm (default: plain add)")
    ap.add_argument("--max-new-tokens", type=int, default=768,
                    help="open budget: a steered run that starts reasoning must not be truncated")
    ap.add_argument("--instruction-key", default="direct",
                    help="config condition whose instruction is the prompt being steered")
    ap.add_argument("--conds", nargs="+", default=["cot", "neg", "random"],
                    choices=["cot", "neg", "random"], help="which steering directions to run")
    ap.add_argument("--skip-baseline", action="store_true",
                    help="skip the unsteered cell (greedy decoding makes it identical across runs)")
    ap.add_argument("--model", default=None, help="override model.name, e.g. meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--versions", nargs="+", default=None,
                    help="MathVerse versions to evaluate (default: all in the config)")
    ap.add_argument("--tag", default="sweep")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.model:
        cfg["model"]["name"] = args.model
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "sweep": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    d = cfg["data"]
    global TASK
    TASK = get_task(d)
    versions = args.versions or d.get("versions")
    examples = TASK.load_subset(d["name"], d["config"], d["split"], args.n, seed, offset=args.offset,
                                **({"versions": versions} if versions else {}))
    log.info("seed=%d out_dir=%s | dev split offset=%d n=%d ids[:5]=%s",
             seed, out_dir, args.offset, len(examples), [e["id"] for e in examples[:5]])

    blob = torch.load(os.path.expanduser(args.vectors))
    v_mean = blob["v_mean"]
    log.info("loaded vectors from %s built on %d examples", args.vectors, len(blob["ids"]))
    m_mean = None
    if args.control_vectors:
        m_mean = torch.load(os.path.expanduser(args.control_vectors))["mid_trace"]
        log.info("loaded mid_trace control vectors from %s", args.control_vectors)

    tok, model = load_model(cfg["model"])
    instr = cfg["conditions"][args.instruction_key]["instruction"]
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=getattr(tok, "tokenizer", tok).eos_token_id)

    def summarize(name, layer, alpha, inj, recs):
        acc = sum(r["correct"] for r in recs) / len(recs)
        return {"condition": name, "layer": layer, "alpha": alpha, "injection": inj,
                "n": len(recs), "accuracy": acc,
                # same outputs scored on the first 'Final answer' marker; differs from accuracy
                # only when an output answers, then revises the answer in a post-hoc solution
                "accuracy_first_marker": sum(r["correct_first"] for r in recs) / len(recs),
                "n_multi_marker": int(sum(r["n_markers"] > 1 for r in recs)),
                "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in recs])),
                "mean_reasoning_tokens": float(np.mean([r["reasoning_tokens"] for r in recs])),
                "frac_with_reasoning": float(np.mean([r["reasoning_tokens"] > 0 for r in recs])),
                # an output with no "Final answer:" marker is a format break, not reasoning;
                # reasoning_prefix() returns the whole text in that case, so count it separately
                "frac_format_broken": float(np.mean(["final answer" not in r["output"].lower()
                                                     for r in recs])),
                "truncated": int(sum(r["generated_tokens"] >= args.max_new_tokens for r in recs)),
                **({"by_version": {v: {"n": len(g), "accuracy": float(np.mean([r["correct"] for r in g])),
                                       "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in g]))}
                                   for v in dict.fromkeys(r["version"] for r in recs)
                                   for g in [[r for r in recs if r["version"] == v]]}}
                   if "version" in recs[0] else {})}

    cells = []
    mf = open(out_dir / "metrics.jsonl", "w")

    def record(name, layer, alpha, inj, make_steer):
        t0 = time.perf_counter()
        recs = []
        for ex in examples:
            r = run_one(tok, model, instr, ex, gen, make_steer())
            r.update(condition=name, layer=layer, alpha=alpha, injection=inj,
                     id=ex["id"], gold=ex["gold"],
                     **{k: ex[k] for k in ("problem_index", "version", "question_type") if k in ex})
            recs.append(r); mf.write(json.dumps(r, ensure_ascii=False) + "\n")
        mf.flush()
        cell = summarize(name, layer, alpha, inj, recs)
        cells.append(cell)
        log.info("%-10s %-7s L%-2s a=%-5s acc=%.3f  acc_first=%.3f  multi_marker=%d  reason_tok=%6.1f  "
                 "frac_reason=%.2f  fmt_broken=%.2f  gen_tok=%6.1f  [%.0fs]",
                 inj, name, layer, alpha, cell["accuracy"], cell["accuracy_first_marker"],
                 cell["n_multi_marker"], cell["mean_reasoning_tokens"],
                 cell["frac_with_reasoning"], cell["frac_format_broken"],
                 cell["mean_generated_tokens"], time.perf_counter() - t0)
        for v, b in cell.get("by_version", {}).items():
            log.info("    %-16s acc=%.3f gen_tok=%6.1f", v, b["accuracy"], b["mean_generated_tokens"])
        return cell

    base = {"accuracy": float("nan")} if args.skip_baseline else record("none", None, 0.0, "none", lambda: None)

    for inj in args.injection:
        every = inj == "every_step"
        for l in args.layers:
            v = v_mean[l]
            r = torch.randn(v.shape[0], generator=torch.Generator().manual_seed(seed + 1000 + l))
            for a in args.alphas:
                conds = [(c, vec) for c, vec in [("cot", v), ("neg", -v), ("random", r)] if c in args.conds]
                if m_mean is not None:
                    conds.append(("mid", m_mean[l]))
                for name, vec in conds:
                    record(name, l, a, inj, lambda vec=vec, l=l, a=a, every=every: ResidualSteer(
                        model, l, vec, alpha=a, norm_preserving=args.norm_preserving,
                        every_step=every))

    mf.close()
    summary = {"baseline": base, "cells": cells,
               "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    # signal = how much the CoT direction beats a norm-matched random rotation
    for c in cells:
        if c["condition"] == "cot":
            rnd = next((x for x in cells if x["condition"] == "random"
                        and x["layer"] == c["layer"] and x["alpha"] == c["alpha"]
                        and x["injection"] == c["injection"]), None)
            c["delta_vs_random"] = c["accuracy"] - rnd["accuracy"] if rnd else None
            c["delta_vs_direct"] = c["accuracy"] - base["accuracy"]
    best = max((c for c in cells if c["condition"] == "cot" and c["delta_vs_random"] is not None),
               key=lambda c: c["delta_vs_random"], default=None)
    if best:
        log.info("BEST cot cell by delta_vs_random: %s L%d alpha=%s acc=%.3f (direct=%.3f, "
                 "delta_vs_random=%+.3f, reason_tok=%.1f)", best["injection"], best["layer"],
                 best["alpha"], best["accuracy"], base["accuracy"], best["delta_vs_random"],
                 best["mean_reasoning_tokens"])
        summary["best_cot_cell"] = best
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"],
             out_dir / "summary.json")


if __name__ == "__main__":
    main()
