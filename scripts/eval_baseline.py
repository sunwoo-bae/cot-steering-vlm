"""Phase 1 baseline: Direct vs Explicit-CoT accuracy and token counts on GSM8K.

Also runs image+text tasks (MathVerse) on a VLM: when model.max_pixels is set, the model is loaded with
its processor, and examples carrying an "image" are fed as [image, text] in one user turn (image first,
so image-token states do not depend on the instruction).

Usage:
    python scripts/eval_baseline.py --config configs/baseline_gsm8k.yaml [--n 5] [--tag smoke]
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
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cot_vector.tasks import GSM8K, get_task  # noqa: E402

TASK = GSM8K   # set from the config in main(); dataset-specific loading, parsing and scoring

log = logging.getLogger("eval")


def setup(cfg, args):
    if args.n is not None:
        cfg["data"]["n_examples"] = args.n
    if args.offset is not None:
        cfg["data"]["offset"] = args.offset
    if args.tag:
        cfg["tag"] = args.tag
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{cfg['tag']}"
    out_dir.mkdir(parents=True, exist_ok=False)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")],
    )
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    log.info("seed=%d out_dir=%s", seed, out_dir)
    return out_dir


def load_model(mcfg):
    torch.cuda.set_per_process_memory_fraction(mcfg["gpu_memory_fraction"])
    dtype = getattr(torch, mcfg["dtype"])
    if "max_pixels" in mcfg:   # VLM: `tok` is the processor (its .tokenizer is the text tokenizer)
        tok = AutoProcessor.from_pretrained(mcfg["name"], min_pixels=mcfg["min_pixels"],
                                            max_pixels=mcfg["max_pixels"])
        model = AutoModelForImageTextToText.from_pretrained(mcfg["name"], dtype=dtype).to("cuda").eval()
    else:
        tok = AutoTokenizer.from_pretrained(mcfg["name"])
        model = AutoModelForCausalLM.from_pretrained(mcfg["name"], dtype=dtype).to("cuda").eval()
    log.info("loaded %s dtype=%s params=%.2fB gpu_alloc=%.2fGB",
             mcfg["name"], dtype, sum(p.numel() for p in model.parameters()) / 1e9,
             torch.cuda.memory_allocated() / 2**30)
    return tok, model


def build_inputs(tok, instruction, question, suffix=None, system=None, image=None):
    """Chat-formatted prompt tensors on cuda. With a VLM processor as `tok`, the user turn is a content
    list, [image, text] when `image` (PIL) is given and [text] otherwise (Text Only)."""
    content = f"{instruction}\n\n{question}" + (f"\n\n{suffix}" if suffix else "")
    if hasattr(tok, "tokenizer"):
        content = ([{"type": "image", "image": image}] if image is not None else []) + \
                  [{"type": "text", "text": content}]
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                   return_tensors="pt", return_dict=True).to("cuda")


@torch.no_grad()
def generate(tok, model, instruction, question, max_new_tokens, do_sample, suffix=None, system=None,
             image=None):
    """Optional `suffix` is appended after the question, `system` becomes a system message
    (used by the text-switch controls; absent for every other condition). With `image` (PIL), the
    user turn is [image, text] and `tok` must be the VLM processor."""
    inputs = build_inputs(tok, instruction, question, suffix, system, image)
    tok = getattr(tok, "tokenizer", tok)
    n_prompt = inputs["input_ids"].shape[1]
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
                         temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    latency = time.perf_counter() - t0
    new_ids = out[0, n_prompt:]
    text = tok.decode(new_ids, skip_special_tokens=True)
    return text, int(new_ids.shape[0]), n_prompt, latency


def run_condition(name, ccfg, examples, tok, model, dcfg, metrics_f):
    correct, gen_tokens, reason_tokens, t_start = 0, [], [], time.perf_counter()
    correct_first, n_multi, by_version = 0, 0, {}
    for k, ex in enumerate(examples):
        instruction = ccfg["instruction"]
        if "answer_form" in ex:   # per-example answer slot (MathVerse: option letter vs value)
            instruction = instruction.replace("<answer>", ex["answer_form"])
        text, n_new, n_prompt, latency = generate(
            tok, model, instruction, ex["question"], ccfg["max_new_tokens"], dcfg["do_sample"],
            ccfg.get("suffix"), ccfg.get("system"), ex.get("image"))
        pred = TASK.extract_last(text)
        ok = TASK.is_correct(pred, ex["gold"])
        pred_first, n_mk = TASK.extract_first(text), TASK.count_markers(text)
        ok_first = TASK.is_correct(pred_first, ex["gold"])
        correct_first += ok_first; n_multi += n_mk > 1
        n_reason = len(getattr(tok, "tokenizer", tok)(TASK.reasoning_prefix(text), add_special_tokens=False)["input_ids"])
        correct += ok; gen_tokens.append(n_new); reason_tokens.append(n_reason)
        if "version" in ex:
            by_version.setdefault(ex["version"], []).append((ok, n_new))
        row = {"condition": name, "id": ex["id"], "gold": ex["gold"], "pred": pred, "correct": ok,
               "pred_first": pred_first, "correct_first": ok_first, "n_markers": n_mk,
               **({"level": ex["level"]} if "level" in ex else {}),
               **{k: ex[k] for k in ("problem_index", "version", "question_type", "subfield") if k in ex},
               "prompt_tokens": n_prompt, "generated_tokens": n_new, "reasoning_tokens": n_reason,
               "truncated": n_new >= ccfg["max_new_tokens"], "latency_s": round(latency, 3), "output": text}
        metrics_f.write(json.dumps(row, ensure_ascii=False) + "\n"); metrics_f.flush()
        if (k + 1) % 10 == 0 or k == 0:
            log.info("[%s] %d/%d acc=%.3f mean_gen_tok=%.1f", name, k + 1, len(examples),
                     correct / (k + 1), float(np.mean(gen_tokens)))
    n = len(examples)
    return {"accuracy": correct / n, "n_correct": correct, "n": n,
            "accuracy_first_marker": correct_first / n, "n_multi_marker": n_multi,
            "mean_generated_tokens": float(np.mean(gen_tokens)),
            "mean_reasoning_tokens": float(np.mean(reason_tokens)),
            "truncated": int(sum(t >= ccfg["max_new_tokens"] for t in gen_tokens)),
            **({"by_version": {v: {"accuracy": float(np.mean([o for o, _ in r])), "n": len(r),
                                   "mean_generated_tokens": float(np.mean([t for _, t in r]))}
                               for v, r in by_version.items()}} if by_version else {}),
            "total_time_s": round(time.perf_counter() - t_start, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=None, help="override data.n_examples")
    ap.add_argument("--offset", type=int, default=None, help="start index into the seeded permutation")
    ap.add_argument("--tag", default=None, help="override run tag")
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="subset of config conditions to run (default: all)")
    ap.add_argument("--model", default=None, help="override model.name, e.g. meta-llama/Llama-3.1-8B-Instruct")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.model:
        cfg["model"]["name"] = args.model
    out_dir = setup(cfg, args)

    d = cfg["data"]
    global TASK
    TASK = get_task(d)
    examples = TASK.load_subset(d["name"], d["config"], d["split"], d["n_examples"], cfg["seed"],
                           offset=d.get("offset", 0), **({"versions": d["versions"]} if "versions" in d else {}))
    log.info("loaded %d examples from %s/%s ids[:5]=%s", len(examples), d["name"], d["split"],
             [e["id"] for e in examples[:5]])
    tok, model = load_model(cfg["model"])

    summary = {"example_ids": [e["id"] for e in examples], "conditions": {}}
    with open(out_dir / "metrics.jsonl", "w") as mf:
        for name, ccfg in cfg["conditions"].items():
            if args.conditions and name not in args.conditions:
                continue
            summary["conditions"][name] = run_condition(name, ccfg, examples, tok, model, cfg["decoding"], mf)
            log.info("[%s] DONE %s", name, json.dumps(summary["conditions"][name]))

    c = summary["conditions"]
    if "direct" in c and "cot" in c:
        summary["delta_cot"] = c["cot"]["accuracy"] - c["direct"]["accuracy"]
        log.info("Acc_Direct=%.3f Acc_CoT=%.3f Delta_CoT=%+.3f",
                 c["direct"]["accuracy"], c["cot"]["accuracy"], summary["delta_cot"])
    summary["max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
    log.info("max_memory_allocated=%.2fGB", summary["max_memory_allocated_gb"])
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("wrote %s", out_dir / "summary.json")


if __name__ == "__main__":
    main()
