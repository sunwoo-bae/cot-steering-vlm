"""Phase 3: verify the activation intervention plumbing with a synthetic vector.

Checks (README Phase 3):
  1. add a synthetic vector          -> random unit vector, fixed seed
  2. intervention changes the intended hidden state -> delta is exact at (layer, pos), zero
                                        elsewhere at that layer, and propagates downstream only
  3. generation remains stable       -> decode outputs across an alpha sweep, report tokens
  4. alpha=0 reproduces the baseline -> greedy token ids identical to the unhooked run

Usage:
    python scripts/phase3_inject.py --config configs/baseline_gsm8k.yaml --layer 14 --n 3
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
from cot_vector.hooks import ResidualCapture, ResidualSteer  # noqa: E402
from eval_baseline import load_model  # noqa: E402
from phase2_extract import direct_inputs  # noqa: E402

log = logging.getLogger("phase3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--norm-preserving", action="store_true",
                    help="rescale the steered residual back to its original norm (pure rotation)")
    ap.add_argument("--tag", default="phase3")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "phase3": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    log.info("seed=%d layer=%d out_dir=%s", seed, args.layer, out_dir)

    tok, model = load_model(cfg["model"])
    n_layers, d_model = model.config.num_hidden_layers, model.config.hidden_size
    ds = __import__("datasets").load_dataset(cfg["data"]["name"], cfg["data"]["config"],
                                             split=cfg["data"]["split"])
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    ids = idx[: args.n]
    instr = cfg["conditions"]["direct"]["instruction"]
    gen = dict(max_new_tokens=cfg["conditions"]["direct"]["max_new_tokens"], do_sample=False,
               temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)

    v = torch.randn(d_model, generator=torch.Generator().manual_seed(seed))   # synthetic vector
    log.info("synthetic v: d=%d ||v||=%.3f", d_model, v.norm().item())
    results = {"layer": args.layer, "checks": {}, "sweep": []}

    # ---- check 2: the intervention changes exactly the intended hidden state ----
    i = ids[0]
    inp = direct_inputs(tok, instr, ds[i]["question"])
    layers = list(range(n_layers))
    with torch.no_grad(), ResidualCapture(model, layers) as base_cap:
        model(**inp)
    with torch.no_grad(), ResidualSteer(model, args.layer, v, alpha=1.0,
                                       norm_preserving=args.norm_preserving) as st, \
            ResidualCapture(model, layers) as cap:
        model(**inp)
    L = args.layer
    d_target = (cap.acts[L][0, -1] - base_cap.acts[L][0, -1])
    expected = st.alpha * base_cap.acts[L][0, -1].norm() * (v / v.norm())
    rel_err = ((d_target - expected).norm().item() / expected.norm().item()
               if not args.norm_preserving else float("nan"))
    other_pos = (cap.acts[L][0, :-1] - base_cap.acts[L][0, :-1]).abs().max().item()
    upstream = max((cap.acts[l] - base_cap.acts[l]).abs().max().item() for l in range(L))
    downstream = (cap.acts[L + 1][0, -1] - base_cap.acts[L + 1][0, -1]).norm().item()
    log.info("CHECK injection: rel_err vs expected delta = %.3e | other positions max|d| = %.3e | "
             "upstream layers max|d| = %.3e | downstream L%d ||d|| = %.2f",
             rel_err, other_pos, upstream, L + 1, downstream)
    results["checks"].update(injection_rel_err=rel_err, other_positions_max_abs=other_pos,
                             upstream_max_abs=upstream, downstream_delta_norm=downstream,
                             injection_ok=bool((rel_err < 1e-2 or args.norm_preserving)
                                               and other_pos == 0.0 and upstream == 0.0
                                               and downstream > 0))

    # ---- check 4: alpha=0 must reproduce the unhooked baseline exactly ----
    same = True
    for i in ids:
        inp = direct_inputs(tok, instr, ds[i]["question"])
        with torch.no_grad():
            base = model.generate(**inp, **gen)
        with torch.no_grad(), ResidualSteer(model, args.layer, v, alpha=0.0,
                                            norm_preserving=args.norm_preserving):
            zero = model.generate(**inp, **gen)
        ok = base.shape == zero.shape and torch.equal(base, zero)
        same &= ok
        log.info("CHECK alpha=0 id=%d identical=%s", i, ok)
    results["checks"]["alpha0_reproduces_baseline"] = bool(same)

    # ---- check 3: generation stability across alphas ----
    for a in args.alphas:
        for i in ids:
            inp = direct_inputs(tok, instr, ds[i]["question"])
            n_prompt = inp["input_ids"].shape[1]
            with torch.no_grad(), ResidualSteer(model, args.layer, v, alpha=a,
                                                norm_preserving=args.norm_preserving) as st:
                out = model.generate(**inp, **gen)
            text = tok.decode(out[0, n_prompt:], skip_special_tokens=True)
            rec = {"alpha": a, "id": i, "n_new": int(out.shape[1] - n_prompt),
                   "delta_norm": st.last_delta_norm, "norm_ratio": getattr(st, "last_norm_ratio", None),
                   "applied": st.applied, "text": text}
            results["sweep"].append(rec)
            if i == ids[0]:
                log.info("alpha=%-5.2f ||delta||=%7.2f ||h'||/||h||=%.2f n_new=%2d out=%r",
                         a, st.last_delta_norm or 0.0, rec["norm_ratio"] or 1.0, rec["n_new"], text[:90])

    results["max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
    log.info("max_memory_allocated=%.2fGB", results["max_memory_allocated_gb"])
    with open(out_dir / "summary.json", "w") as f:
        json.dump(results, f, indent=2)
    ok = results["checks"]["injection_ok"] and results["checks"]["alpha0_reproduces_baseline"]
    log.info("PASS=%s wrote %s", ok, out_dir / "summary.json")


if __name__ == "__main__":
    main()
