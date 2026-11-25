"""Phase 4a: build the CoT activation direction v_l from a construction split.

Alignment (b): for each construction problem i,
    h^CoT_{i,l}    = residual after block l at the last reasoning token, i.e. the token just
                     before the "Final answer" marker in the model's own CoT trace,
                     teacher-forced back through the model.
    h^Direct_{i,l} = residual after block l at the last token of the Direct prompt
                     (the position from which the Direct answer is generated).
    v_l            = mean_i (h^CoT_{i,l} - h^Direct_{i,l})

Only CoT-correct traces whose marker starts a line (preceded by "\\n") are used, so the
comparison position is the end of a reasoning sentence rather than a LaTeX formatting token.

Diagnostics written alongside the vectors, per layer:
  consistency = ||mean_i v_i|| / mean_i ||v_i||   (1 = all examples agree on a direction)
  norms of the mean CoT / Direct states and of v_l, for setting alpha later.

Usage:
    python scripts/build_vector.py --config configs/baseline_gsm8k.yaml \
        --construct-run ~/scratch/cot_vector/0922_1331_construct
"""
import argparse
import json
import logging
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot_vector.hooks import ResidualCapture  # noqa: E402
from cot_vector.tasks import get_task  # noqa: E402
from eval_baseline import load_model  # noqa: E402
from phase2_extract import cot_forced_inputs, direct_inputs  # noqa: E402

log = logging.getLogger("build_vector")


def answer_line_start(trace):
    """Char index where the line holding the final answer starts, or None.

    The final answer is the last 'Final answer' marker if present, else the last \\boxed. MATH traces
    often end with "... is \\(\\boxed{13}\\)" and no marker, so the marker-based anchor finds nothing.
    Returns None when there is no answer or it sits on the first line of the trace.
    """
    k = trace.lower().rfind("final answer")
    if k < 0:
        k = trace.rfind("\\boxed")
    if k < 0:
        return None
    ls = trace.rfind("\n", 0, k) + 1
    # if the answer is wrapped in a display-math block, skip the opening "\\[" / "$$" line so the
    # anchor is the end of the reasoning sentence, not the block delimiter
    while ls > 0:
        prev = trace.rfind("\n", 0, ls - 1) + 1
        if trace[prev:ls].strip() in ("\\[", "$$"):
            ls = prev
        else:
            break
    return ls if ls > 0 else None


def forced_inputs_answer_line(tok, instruction, question, trace):
    """Teacher-force prompt + trace; return (inputs, n_prompt, pos) with pos = the last token before
    the final answer's line (the newline ending the reasoning), or pos=None if not locatable."""
    msgs = [{"role": "user", "content": f"{instruction}\n\n{question}"}]
    prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"]
    enc = tok(trace, add_special_tokens=False, return_offsets_mapping=True)
    ls, pos = answer_line_start(trace), None
    if ls is not None:
        for i, (a, b) in enumerate(enc["offset_mapping"]):
            if a <= ls - 1 < b:
                pos = len(prompt_ids) + i
                break
    ids = torch.tensor([prompt_ids + enc["input_ids"]], device="cuda")
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, len(prompt_ids), pos


def marker_starts_line(trace):
    """True if the last 'Final answer' marker begins a line (not embedded in LaTeX/prose)."""
    m = list(re.finditer(r"[Ff]inal answer", trace))
    if not m:
        return False
    before = trace[: m[-1].start()]
    return before.endswith("\n") or bool(re.search(r"\n\s*\**\s*$", before))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--construct-run", required=True)
    ap.add_argument("--pos-key", default="cot",
                    help="config condition for the + side (its trace is used for --position end)")
    ap.add_argument("--neg-key", default="direct", help="config condition for the - side")
    ap.add_argument("--neg-run", default=None,
                    help="run dir holding the - side's own traces (condition = --neg-key). If given,"
                         " the - side is read at the end of its trace (token before its 'Final answer'"
                         " marker) instead of at the end of its prompt: reasoning vs reasoning.")
    ap.add_argument("--position", choices=["end", "start"], default="end",
                    help="CoT-side position: 'end' = last reasoning token before the "
                         "'Final answer' marker; 'start' = last CoT-prompt token, just before "
                         "the first reasoning token (same token as the Direct side)")
    ap.add_argument("--no-trace-filter", action="store_true",
                    help="with --position start: use every construction problem (the vector does not read "
                         "the trace, so correctness and marker placement are irrelevant)")
    ap.add_argument("--anchor", choices=["marker", "answer_line"], default="marker",
                    help="--position end: 'marker' = token before a line-start 'Final answer' (GSM8K); "
                         "'answer_line' = last token before the line holding the final answer "
                         "(marker or \\boxed), for traces that end with \\boxed and no marker (MATH)")
    ap.add_argument("--model", default=None, help="override model.name, e.g. meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--tag", default="vector")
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
        yaml.safe_dump({**cfg, "build_vector": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    log.info("seed=%d out_dir=%s", seed, out_dir)

    rows = [json.loads(l) for l in open(Path(os.path.expanduser(args.construct_run)) / "metrics.jsonl")]
    cot = {r["id"]: r for r in rows if r["condition"] == "cot"}
    n_total = len(cot)
    correct = [i for i in sorted(cot) if cot[i]["correct"]]
    ok_trace = marker_starts_line if args.anchor == "marker" else (lambda t: answer_line_start(t) is not None)
    usable = [i for i in correct if ok_trace(cot[i]["output"])]
    if args.no_trace_filter:
        assert args.position == "start", "--no-trace-filter only makes sense for --position start"
        usable = sorted(cot)
    neg = None
    if args.neg_run:
        nrows = [json.loads(l) for l in open(Path(os.path.expanduser(args.neg_run)) / "metrics.jsonl")]
        neg = {r["id"]: r for r in nrows if r["condition"] == args.neg_key}
        usable = [i for i in usable if i in neg and neg[i]["correct"] and ok_trace(neg[i]["output"])]
    log.info("construction split: %d examples, %d CoT-correct, %d usable after marker filter "
             "(dropped %d)", n_total, len(correct), len(usable), len(correct) - len(usable))

    tok, model = load_model(cfg["model"])
    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers))
    # question text as the task formats it (CRUXEval composes it from code + input), keyed by row id
    d = cfg["data"]
    Q = {e["id"]: e["question"]
         for e in get_task(d).load_subset(d["name"], d["config"], d["split"], 10**9, seed)}

    def end_inputs(instruction, question, trace):
        """(inputs, n_prompt, end_pos): end_pos is the extraction position for --position end."""
        if args.anchor == "answer_line":
            return forced_inputs_answer_line(tok, instruction, question, trace)
        inp, n_p, marker = cot_forced_inputs(tok, instruction, question, trace)
        return inp, n_p, (marker - 1 if marker is not None and marker >= 1 else None)

    diffs, h_cots, h_dirs, used = [], [], [], []
    for i in usable:
        inp_c, n_prompt, end_c = end_inputs(cfg["conditions"][args.pos_key]["instruction"],
                                            Q[i], cot[i]["output"])
        if args.position == "end" and end_c is None:
            log.warning("id=%d: end position not locatable in token space, skipping", i)
            continue
        with torch.no_grad(), ResidualCapture(model, layers) as cap_c:
            model(**inp_c)
        if neg is None:
            inp_d = direct_inputs(tok, cfg["conditions"][args.neg_key]["instruction"], Q[i])
            p_d = -1
        else:
            inp_d, _, p_d = end_inputs(cfg["conditions"][args.neg_key]["instruction"],
                                       Q[i], neg[i]["output"])
            if p_d is None:
                log.warning("id=%d: - side end position not locatable, skipping", i)
                continue
        with torch.no_grad(), ResidualCapture(model, layers) as cap_d:
            model(**inp_d)
        p_c = end_c if args.position == "end" else n_prompt - 1
        hc = torch.stack([cap_c.acts[l][0, p_c] for l in layers])   # [L, d]
        hd = torch.stack([cap_d.acts[l][0, p_d] for l in layers])
        h_cots.append(hc); h_dirs.append(hd); diffs.append(hc - hd); used.append(i)
        if len(used) % 10 == 0:
            log.info("extracted %d/%d", len(used), len(usable))

    V = torch.stack(diffs)                      # [N, L, d]
    HC, HD = torch.stack(h_cots), torch.stack(h_dirs)
    v_mean = V.mean(0)                          # [L, d]
    log.info("built v from N=%d examples, shape=%s", V.shape[0], tuple(v_mean.shape))

    diag = []
    for l in layers:
        per_ex = V[:, l]
        consistency = v_mean[l].norm().item() / per_ex.norm(dim=-1).mean().item()
        diag.append({
            "layer": l,
            "consistency": round(consistency, 4),
            "v_norm": round(v_mean[l].norm().item(), 2),
            "mean_per_example_diff_norm": round(per_ex.norm(dim=-1).mean().item(), 2),
            "h_cot_norm": round(HC[:, l].norm(dim=-1).mean().item(), 2),
            "h_direct_norm": round(HD[:, l].norm(dim=-1).mean().item(), 2),
            "v_over_h_direct": round(v_mean[l].norm().item() / HD[:, l].norm(dim=-1).mean().item(), 3),
        })
    log.info("layer consistency ||mean v|| / mean||v_i||:")
    for d in diag:
        log.info("  L%-2d consistency=%.3f  ||v||=%7.2f  mean||v_i||=%7.2f  ||h_cot||=%6.2f  "
                 "||h_direct||=%6.2f", d["layer"], d["consistency"], d["v_norm"],
                 d["mean_per_example_diff_norm"], d["h_cot_norm"], d["h_direct_norm"])

    torch.save({"v_mean": v_mean, "per_example": V, "h_cot": HC, "h_direct": HD,
                "ids": used, "layers": layers}, out_dir / "vectors.pt")
    summary = {"n_construction": n_total, "n_cot_correct": len(correct), "n_usable": len(usable),
               "n_used": len(used), "ids": used, "diagnostics": diag,
               "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"],
             out_dir / "vectors.pt")


if __name__ == "__main__":
    main()
