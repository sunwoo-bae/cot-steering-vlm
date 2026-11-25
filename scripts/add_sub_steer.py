"""Add the CoT direction early, subtract it at the last layer: reasoning state without the trace?

All vectors come from the same file: v_l = mean_i[h_CoT(last prompt token, l) - h_Direct(last
prompt token, l)] over the construction split. All interventions are one-shot, plain add, at the
LAST PROMPT TOKEN of the Direct input, during prefill.

Adding v_22 at layer 22 turns reasoning on (86% on dev, ~134 tokens): the first generated token
flips from "Final" to "Let"/"To"/"Step". The idea here, analogous to MRRE's second
(output-anchoring) vector, is to also subtract v_27 at layer 27 of the same position:
  - layer 27 of the last prompt token only decides the FIRST generated token, so subtracting
    there should flip it back to "Final" (no trace);
  - the answer tokens that follow still attend to this position's layer 23-27 keys/values,
    which were computed from the layer-22-modified state and are not touched by the layer-27
    edit. If the "reasoning state" carries anything useful for the answer, it can show up here.

Conditions (dev 50):
  direct                      no intervention
  add22                       +v_22 at layer 22 (reproduces the 86% cell)
  sub27_a{a2}                 -v_27 at layer 27 only
  add22_sub27_a{a2}           +v_22 at 22 and -v_27 at 27            <- the experiment
  add22_subrand27_a{a2}       +v_22 at 22 and -random at 27 (same size): is v_27 special?

Recorded per output: accuracy (last and first 'Final answer'), number of markers, generated
tokens, and the first generated word.

Usage:
    python scripts/add_sub_steer.py --config configs/baseline_gsm8k.yaml \
        --vectors ~/scratch/cot_vector/0929_0411_vector_start/vectors.pt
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
from cot_vector.gsm8k import load_subset  # noqa: E402
from cot_vector.hooks import ResidualSteer  # noqa: E402
from eval_baseline import load_model  # noqa: E402
from sweep_steer import run_one  # noqa: E402

log = logging.getLogger("addsub")


class Steers:
    """Enter several ResidualSteer hooks at once (they act on different layers)."""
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
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--add-layer", type=int, default=22)
    ap.add_argument("--add-alpha", type=float, default=1.0)
    ap.add_argument("--sub-layer", type=int, default=27)
    ap.add_argument("--sub-alphas", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--tag", default="add_sub")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "add_sub": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    d = cfg["data"]
    examples = load_subset(d["name"], d["config"], d["split"], args.n, seed, offset=args.offset)
    V = torch.load(os.path.expanduser(args.vectors))["v_mean"]
    v_add, v_sub = V[args.add_layer], V[args.sub_layer]
    r_sub = torch.randn(v_sub.shape[0], generator=torch.Generator().manual_seed(seed + 2000 + args.sub_layer))
    log.info("seed=%d out_dir=%s n=%d offset=%d | add L%d a=%s  sub L%d a=%s", seed, out_dir, len(examples),
             args.offset, args.add_layer, args.add_alpha, args.sub_layer, args.sub_alphas)

    tok, model = load_model(cfg["model"])
    instr = cfg["conditions"]["direct"]["instruction"]
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    add = lambda: ResidualSteer(model, args.add_layer, v_add, alpha=args.add_alpha)
    sub = lambda vec, a: ResidualSteer(model, args.sub_layer, vec, alpha=-a)

    cells, mf = [], open(out_dir / "metrics.jsonl", "w")

    def record(name, make_steer):
        t0, recs = time.perf_counter(), []
        for ex in examples:
            r = run_one(tok, model, instr, ex, gen, make_steer())
            words = r["output"].split()
            r.update(condition=name, id=ex["id"], gold=ex["gold"], first_word=words[0] if words else "")
            recs.append(r); mf.write(json.dumps(r, ensure_ascii=False) + "\n")
        mf.flush()
        c = {"condition": name, "n": len(recs),
             "accuracy": sum(r["correct"] for r in recs) / len(recs),
             "accuracy_first_marker": sum(r["correct_first"] for r in recs) / len(recs),
             "n_multi_marker": int(sum(r["n_markers"] > 1 for r in recs)),
             "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in recs])),
             "frac_long": float(np.mean([r["generated_tokens"] > 30 for r in recs])),
             "first_words": Counter(r["first_word"] for r in recs).most_common(3)}
        cells.append(c)
        log.info("%-24s acc=%.3f acc_first=%.3f multi=%d tokens=%6.1f long=%.2f first_words=%s [%.0fs]",
                 name, c["accuracy"], c["accuracy_first_marker"], c["n_multi_marker"],
                 c["mean_generated_tokens"], c["frac_long"], c["first_words"], time.perf_counter() - t0)

    record("direct", lambda: None)
    record("add22", add)
    for a2 in args.sub_alphas:
        record(f"sub27_a{a2}", lambda a2=a2: sub(v_sub, a2))
    for a2 in args.sub_alphas:
        record(f"add22_sub27_a{a2}", lambda a2=a2: Steers(add(), sub(v_sub, a2)))
    for a2 in args.sub_alphas:
        record(f"add22_subrand27_a{a2}", lambda a2=a2: Steers(add(), sub(r_sub, a2)))

    mf.close()
    summary = {"cells": cells, "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir / "summary.json")
    log.info("ADDSUB_DONE")


if __name__ == "__main__":
    main()
