"""Reasoning on, then shorter: Direct + v_on - beta * u_brief, all at one position and layer.

  v_on    = CoT - Direct  at the last prompt token (turns reasoning on; 86% / 134 tok at alpha=1)
  v_brief = CoT - brief   at the last prompt token (both sides reason; differ only in "briefly")

v_brief shares cos ~0.53 with v_on at layer 22, so subtracting it raw partly turns reasoning OFF.
The orthogonalized variant removes the v_on component, leaving a candidate pure-brevity direction.

Delta added to the Direct residual at the last prompt token of layer L (one-shot, plain add):
    delta = ||h|| * (alpha * v_on_hat - beta * u_hat),   u in {v_brief, v_brief_perp, random}

Per cell: accuracy (last / first answer), multi-answer outputs, mean tokens, and separately the
number of problems that reasoned (>30 tokens) and their MEDIAN length, so "shorter reasoning" is
not confused with "fewer problems reasoning".

Usage:
    python scripts/brevity_steer.py --config configs/baseline_gsm8k.yaml \
        --v-on ~/scratch/cot_vector/0929_0411_vector_start/vectors.pt \
        --v-brief ~/scratch/cot_vector/0929_0741_vector_cot_minus_brief/vectors.pt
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

log = logging.getLogger("brevity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--v-on", required=True)
    ap.add_argument("--v-brief", required=True)
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--tag", default="brevity")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "brevity": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    d = cfg["data"]
    examples = load_subset(d["name"], d["config"], d["split"], args.n, seed, offset=args.offset)
    L = args.layer
    unit = lambda x: x / x.norm()
    v_on = unit(torch.load(os.path.expanduser(args.v_on))["v_mean"][L].float())
    v_b = unit(torch.load(os.path.expanduser(args.v_brief))["v_mean"][L].float())
    v_perp = unit(v_b - (v_b @ v_on) * v_on)
    r = unit(torch.randn(v_on.shape[0], generator=torch.Generator().manual_seed(seed + 3000 + L)))
    log.info("seed=%d out_dir=%s L=%d cos(v_brief, v_on)=%.3f cos(v_perp, v_on)=%.1e",
             seed, out_dir, L, (v_b @ v_on).item(), (v_perp @ v_on).item())

    tok, model = load_model(cfg["model"])
    instr = cfg["conditions"]["direct"]["instruction"]
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)

    def steer_of(u_vec):
        # ResidualSteer adds alpha' * ||h|| * u/||u||; with alpha' = ||u|| this is ||h|| * u
        return lambda: ResidualSteer(model, L, u_vec, alpha=u_vec.norm().item())

    cells, mf = [], open(out_dir / "metrics.jsonl", "w")

    def record(name, beta, make):
        t0, recs = time.perf_counter(), []
        for ex in examples:
            rr = run_one(tok, model, instr, ex, gen, make())
            rr.update(condition=name, beta=beta, id=ex["id"], gold=ex["gold"])
            recs.append(rr); mf.write(json.dumps(rr, ensure_ascii=False) + "\n")
        mf.flush()
        on = [x for x in recs if x["generated_tokens"] > 30]
        c = {"condition": name, "beta": beta, "n": len(recs),
             "accuracy": float(np.mean([x["correct"] for x in recs])),
             "accuracy_first_marker": float(np.mean([x["correct_first"] for x in recs])),
             "n_multi_marker": int(sum(x["n_markers"] > 1 for x in recs)),
             "mean_tokens": float(np.mean([x["generated_tokens"] for x in recs])),
             "n_reasoned": len(on),
             "median_tokens_reasoned": float(np.median([x["generated_tokens"] for x in on])) if on else None,
             "accuracy_reasoned": float(np.mean([x["correct"] for x in on])) if on else None}
        cells.append(c)
        log.info("%-8s beta=%-5s acc=%.2f acc_first=%.2f multi=%d mean_tok=%6.1f | reasoned %2d/50 "
                 "median_tok=%s acc_reasoned=%s [%.0fs]", name, beta, c["accuracy"], c["accuracy_first_marker"],
                 c["n_multi_marker"], c["mean_tokens"], c["n_reasoned"],
                 f"{c['median_tokens_reasoned']:.0f}" if on else "-",
                 f"{c['accuracy_reasoned']:.2f}" if on else "-", time.perf_counter() - t0)

    A = args.alpha
    record("direct", 0.0, lambda: None)
    record("on", 0.0, steer_of(A * v_on))
    for name, u in [("raw", v_b), ("orth", v_perp), ("random", r)]:
        for b in args.betas:
            record(name, b, steer_of(A * v_on - b * u))

    mf.close()
    summary = {"cells": cells, "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir / "summary.json")
    log.info("BREVITY_DONE")


if __name__ == "__main__":
    main()
