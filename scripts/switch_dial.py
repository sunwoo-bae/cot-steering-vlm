"""Step 2: switch reasoning on, then turn the length dial down, from the Direct prompt.

    Direct prompt  +  alpha * v1   (one-shot, last prompt token, layer L1)      -> reasoning on
                   -  beta  * v2'  (every GENERATED token, layer L2)            -> shorter writing

  v1  = CoT - Direct at the last prompt token           (0929_0411_vector_start)
  v2' = CoT trace end - mathcentric trace end           (0929_0955_vector_style_math)

v2' is applied only to generated tokens so it never meets v1 at the last prompt token.

Conditions (dev 50): on (v1 only), dial_b{beta}, rand_b{beta} (same-size random in place of v2'),
and the mathcentric prompt without steering (prompt baseline). Per cell: accuracy (last / first
answer), multi-answer outputs, mean tokens, problems that reasoned and their median length.

Usage:
    python scripts/switch_dial.py --config configs/baseline_gsm8k.yaml \
        --v1 ~/scratch/cot_vector/0929_0411_vector_start/vectors.pt \
        --v2 ~/scratch/cot_vector/0929_0955_vector_style_math/vectors.pt
"""
import argparse, json, logging, os, random, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_steer  # noqa: E402
from cot_vector.tasks import get_task  # noqa: E402
from cot_vector.hooks import ResidualSteer  # noqa: E402
from eval_baseline import load_model  # noqa: E402
from sweep_steer import run_one  # noqa: E402

log = logging.getLogger("switch_dial")


class Steers:
    def __init__(self, *steers): self.steers = steers
    def __enter__(self):
        for s in self.steers: s.__enter__()
        return self
    def __exit__(self, *exc):
        for s in reversed(self.steers): s.__exit__(*exc)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--v1", required=True)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--l1", type=int, default=22)
    ap.add_argument("--l2", type=int, default=22)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.3, 0.5, 0.75])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--tag", default="switch_dial")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "switch_dial": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    d = cfg["data"]
    task = get_task(d)
    sweep_steer.TASK = task      # run_one scores with the task of this config
    examples = task.load_subset(d["name"], d["config"], d["split"], args.n, seed, offset=args.offset)
    v1 = torch.load(os.path.expanduser(args.v1))["v_mean"][args.l1]
    v2 = torch.load(os.path.expanduser(args.v2))["v_mean"][args.l2]
    r2 = torch.randn(v2.shape[0], generator=torch.Generator().manual_seed(seed + 1000 + args.l2))
    log.info("seed=%d out_dir=%s v1@L%d alpha=%s  v2'@L%d betas=%s", seed, out_dir, args.l1, args.alpha,
             args.l2, args.betas)

    tok, model = load_model(cfg["model"])
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    on = lambda: ResidualSteer(model, args.l1, v1, alpha=args.alpha)
    dial = lambda vec, b: ResidualSteer(model, args.l2, vec, alpha=-b, every_step=True, generated_only=True)

    cells, mf = [], open(out_dir / "metrics.jsonl", "w")

    def record(name, beta, instr_key, make):
        t0, recs = time.perf_counter(), []
        instr = cfg["conditions"][instr_key]["instruction"]
        for ex in examples:
            r = run_one(tok, model, instr, ex, gen, make())
            w = r["output"].split()
            r.update(condition=name, beta=beta, prompt=instr_key, id=ex["id"], gold=ex["gold"],
                     first_word=w[0] if w else "")
            recs.append(r); mf.write(json.dumps(r, ensure_ascii=False) + "\n")
        mf.flush()
        rs = [x for x in recs if x["generated_tokens"] > 30]
        c = {"condition": name, "beta": beta, "prompt": instr_key, "n": len(recs),
             "accuracy": float(np.mean([x["correct"] for x in recs])),
             "accuracy_first_marker": float(np.mean([x["correct_first"] for x in recs])),
             "n_multi_marker": int(sum(x["n_markers"] > 1 for x in recs)),
             "frac_no_marker": float(np.mean(["final answer" not in x["output"].lower() for x in recs])),
             "mean_tokens": float(np.mean([x["generated_tokens"] for x in recs])),
             "n_reasoned": len(rs),
             "median_tokens_reasoned": float(np.median([x["generated_tokens"] for x in rs])) if rs else None,
             "first_words": Counter(x["first_word"] for x in recs).most_common(3)}
        cells.append(c)
        log.info("%-18s acc=%.2f acc_first=%.2f multi=%d no_marker=%.2f mean_tok=%6.1f | reasoned %2d/50 "
                 "median=%s first=%s [%.0fs]", name, c["accuracy"], c["accuracy_first_marker"], c["n_multi_marker"],
                 c["frac_no_marker"], c["mean_tokens"], c["n_reasoned"],
                 f"{c['median_tokens_reasoned']:.0f}" if rs else "-", c["first_words"], time.perf_counter() - t0)

    record("prompt_mathcentric", 0.0, "mathcentric", lambda: None)
    record("on", 0.0, "direct", on)
    for b in args.betas:
        record(f"dial_b{b}", b, "direct", lambda b=b: Steers(on(), dial(v2, b)))
    for b in args.betas:
        record(f"rand_b{b}", b, "direct", lambda b=b: Steers(on(), dial(r2, b)))

    mf.close()
    summary = {"cells": cells, "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir / "summary.json")
    log.info("SWITCH_DIAL_DONE")


if __name__ == "__main__":
    main()
