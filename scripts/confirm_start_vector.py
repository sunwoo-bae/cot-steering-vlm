"""Confirmation runs for the start-vector result (Direct + v at layer 22, alpha=1, one-shot).

  1. held-out   : problems [100:200] of the seeded permutation, never used for any choice.
                  Direct, Direct + v, Direct + random.
  2. brief      : prompt-only baseline "Solve the problem briefly ..." on dev and held-out.
                  Does one prompt line give the same accuracy and length as the vector?
  3. neutral+v  : v added under the neutral prompt ("Solve the problem."), which carries no
                  "answer only" instruction. If outputs grow to CoT length, the brevity of
                  Direct + v came from the Direct instruction, not from the vector.
  4. random x10 : ten norm-matched random directions on dev. Does any of them turn on reasoning?

Injection is identical to the 86% run: ResidualSteer, plain add, layer 22, alpha 1.0, last
prompt token, prefill only.

Usage:
    python scripts/confirm_start_vector.py --config configs/baseline_gsm8k.yaml \
        --vectors ~/scratch/cot_vector/0929_0411_vector_start/vectors.pt
"""
import argparse, json, logging, os, random, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot_vector.gsm8k import load_subset  # noqa: E402
from cot_vector.hooks import ResidualSteer  # noqa: E402
from eval_baseline import load_model  # noqa: E402
from sweep_steer import run_one  # noqa: E402

log = logging.getLogger("confirm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--tag", default="confirm_start")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "confirm": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    d = cfg["data"]
    dev = load_subset(d["name"], d["config"], d["split"], 50, seed, offset=0)
    held = load_subset(d["name"], d["config"], d["split"], 100, seed, offset=100)
    log.info("seed=%d out_dir=%s dev=%d held-out=%d held[:5]=%s", seed, out_dir, len(dev), len(held),
             [e["id"] for e in held[:5]])

    v = torch.load(os.path.expanduser(args.vectors))["v_mean"][args.layer]
    tok, model = load_model(cfg["model"])
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    L, A = args.layer, args.alpha
    steer = lambda vec: (lambda: ResidualSteer(model, L, vec, alpha=A))   # plain add, one-shot

    cells, mf = [], open(out_dir / "metrics.jsonl", "w")

    def record(block, name, split_name, examples, instr_key, make_steer):
        t0, recs = time.perf_counter(), []
        instr = cfg["conditions"][instr_key]["instruction"]
        for ex in examples:
            r = run_one(tok, model, instr, ex, gen, make_steer())
            r.update(block=block, condition=name, split=split_name, prompt=instr_key, id=ex["id"], gold=ex["gold"])
            recs.append(r); mf.write(json.dumps(r, ensure_ascii=False) + "\n")
        mf.flush()
        c = {"block": block, "condition": name, "split": split_name, "prompt": instr_key, "n": len(recs),
             "accuracy": sum(r["correct"] for r in recs) / len(recs),
             "accuracy_first_marker": sum(r["correct_first"] for r in recs) / len(recs),
             "n_multi_marker": int(sum(r["n_markers"] > 1 for r in recs)),
             "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in recs])),
             "frac_reasoning": float(np.mean([r["generated_tokens"] > 30 for r in recs])),
             "truncated": int(sum(r["generated_tokens"] >= args.max_new_tokens for r in recs))}
        cells.append(c)
        log.info("[%s] %-14s %-8s prompt=%-7s acc=%.3f acc_first=%.3f multi=%d tokens=%6.1f reasoning=%.2f trunc=%d [%.0fs]",
                 block, name, split_name, instr_key, c["accuracy"], c["accuracy_first_marker"], c["n_multi_marker"],
                 c["mean_generated_tokens"], c["frac_reasoning"], c["truncated"], time.perf_counter() - t0)
        return c

    none = lambda: None
    r0 = torch.randn(v.shape[0], generator=torch.Generator().manual_seed(seed + 1000 + L))  # same as sweep

    # 1. held-out
    record("1_heldout", "direct", "heldout", held, "direct", none)
    record("1_heldout", "direct+v", "heldout", held, "direct", steer(v))
    record("1_heldout", "direct+random", "heldout", held, "direct", steer(r0))
    # 2. brief-prompt baseline
    record("2_brief", "brief", "dev", dev, "brief", none)
    record("2_brief", "brief", "heldout", held, "brief", none)
    # 3. neutral + v (no "answer only" instruction)
    record("3_neutral", "neutral+v", "dev", dev, "neutral", steer(v))
    # 4. random x N on dev
    for k in range(args.n_random):
        g = torch.Generator().manual_seed(seed + 1000 + L if k == 0 else 5000 + k)
        record("4_random", f"random_{k}", "dev", dev, "direct", steer(torch.randn(v.shape[0], generator=g)))

    mf.close()
    summary = {"cells": cells, "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir / "summary.json")
    log.info("CONFIRM_DONE")


if __name__ == "__main__":
    main()
