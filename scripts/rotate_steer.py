"""Rotate the Direct state toward the CoT state instead of adding a vector.

At layer L, last prompt token, one-shot (prefill only), the Direct residual h is replaced by

    h' = s * ||h|| * ( cos(theta) * h_hat + sin(theta) * u_perp )

where u is the shared rotation direction fitted on the construction pairs (mean of the unit
components of h_CoT orthogonal to h_Direct), u_perp is u orthogonalized against the current h,
theta is the rotation angle and s an optional norm scale. theta=53.7 deg and s=1.29 are the
values measured at layer 22 for the start vector (rotation_diagnostic on 0929_0411_vector_start).

Conditions: rotation at the measured angle (s=1), rotation + measured scale, an angle sweep,
and rotation by the same angle toward a random direction.

Usage:
    python scripts/rotate_steer.py --config configs/baseline_gsm8k.yaml \
        --vectors ~/scratch/cot_vector/0929_0411_vector_start/vectors.pt
"""
import argparse, json, logging, math, os, random, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot_vector.gsm8k import load_subset  # noqa: E402
from eval_baseline import load_model  # noqa: E402
from sweep_steer import run_one  # noqa: E402

log = logging.getLogger("rotate")


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class Rotate:
    """Rotate the last-position residual of `layer` by `theta` toward `u` (prefill only, once)."""
    def __init__(self, model, layer, u, theta_deg, scale=1.0, every_step=False):
        self.model, self.layer, self.u = model, layer, unit(u.float())
        self.theta, self.scale, self.n, self.h = math.radians(theta_deg), scale, 0, None
        self.every_step = every_step   # also rotate every generated token, not only the prefill

    def _hook(self, mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if not self.every_step and (self.n or h.shape[1] == 1):
            return out
        h = h.clone()
        x = h[:, -1].float()
        n = x.norm(dim=-1, keepdim=True); xh = x / n
        u = self.u.to(x.device)
        u_perp = unit(u - (xh * u).sum(-1, keepdim=True) * xh)
        h[:, -1] = (self.scale * n * (math.cos(self.theta) * xh + math.sin(self.theta) * u_perp)).to(h.dtype)
        self.n += 1
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def __enter__(self):
        self.h = self.model.model.layers[self.layer].register_forward_hook(self._hook); return self

    def __exit__(self, *e):
        self.h.remove(); return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--angles", type=float, nargs="+", default=[30.0, 45.0, 70.0])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--instruction-key", default="direct", help="config condition used as the prompt")
    ap.add_argument("--every-step", action="store_true", help="rotate at every generated token too")
    ap.add_argument("--reverse", action="store_true",
                    help="rotate from the + side toward the - side of the vector file (e.g. CoT -> mathcentric)")
    ap.add_argument("--random-control", action="store_true", help="add a random-direction cell per angle")
    ap.add_argument("--tag", default="rotate")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    b = torch.load(os.path.expanduser(args.vectors))
    L = args.layer
    HD, HC = b["h_direct"][:, L].float(), b["h_cot"][:, L].float()
    if args.reverse:                       # rotate from the + side toward the - side
        HD, HC = HC, HD
    hd, hc = unit(HD), unit(HC)
    cos = (hd * hc).sum(-1).clamp(-1, 1)
    theta_meas = math.degrees(torch.acos(cos).mean().item())
    u = unit(unit(hc - cos[:, None] * hd).mean(0))
    scale_meas = (HC.norm(dim=-1) / HD.norm(dim=-1)).mean().item()
    r = torch.randn(u.shape[0], generator=torch.Generator().manual_seed(seed + 4000 + L))
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "rotate": {**vars(args), "theta_measured": theta_meas,
                                          "scale_measured": scale_meas}}, f, sort_keys=False)
    log.info("seed=%d out_dir=%s L=%d measured theta=%.1f deg scale=%.3f (from %d construction pairs)",
             seed, out_dir, L, theta_meas, scale_meas, HD.shape[0])

    d = cfg["data"]
    examples = load_subset(d["name"], d["config"], d["split"], args.n, seed, offset=args.offset)
    tok, model = load_model(cfg["model"])
    instr = cfg["conditions"][args.instruction_key]["instruction"]
    gen = dict(max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
               top_p=None, top_k=None, pad_token_id=tok.eos_token_id)

    cells, mf = [], open(out_dir / "metrics.jsonl", "w")

    def record(name, theta, scale, direction, make):
        t0, recs = time.perf_counter(), []
        for ex in examples:
            rr = run_one(tok, model, instr, ex, gen, make())
            w = rr["output"].split()
            rr.update(condition=name, theta=theta, scale=scale, direction=direction, id=ex["id"],
                      gold=ex["gold"], first_word=w[0] if w else "")
            recs.append(rr); mf.write(json.dumps(rr, ensure_ascii=False) + "\n")
        mf.flush()
        rs = [x for x in recs if x["generated_tokens"] > 30]
        c = {"condition": name, "theta": theta, "scale": scale, "direction": direction,
             "accuracy": float(np.mean([x["correct"] for x in recs])),
             "accuracy_first_marker": float(np.mean([x["correct_first"] for x in recs])),
             "mean_tokens": float(np.mean([x["generated_tokens"] for x in recs])),
             "n_reasoned": len(rs),
             "median_tokens_reasoned": float(np.median([x["generated_tokens"] for x in rs])) if rs else None,
             "frac_no_marker": float(np.mean(["final answer" not in x["output"].lower() for x in recs])),
             "first_words": Counter(x["first_word"] for x in recs).most_common(3)}
        cells.append(c)
        log.info("%-22s theta=%5.1f scale=%.2f acc=%.2f acc_first=%.2f mean_tok=%6.1f | reasoned %2d/50 "
                 "median=%s no_marker=%.2f first=%s [%.0fs]", name, theta, scale, c["accuracy"],
                 c["accuracy_first_marker"], c["mean_tokens"], c["n_reasoned"],
                 f"{c['median_tokens_reasoned']:.0f}" if rs else "-", c["frac_no_marker"], c["first_words"],
                 time.perf_counter() - t0)

    T, S, E = theta_meas, scale_meas, args.every_step
    record("rotate_measured", T, 1.0, "vec", lambda: Rotate(model, L, u, T, every_step=E))
    record("rotate_measured_scaled", T, S, "vec", lambda: Rotate(model, L, u, T, S, every_step=E))
    record("rotate_random", T, 1.0, "random", lambda: Rotate(model, L, r, T, every_step=E))
    for a in args.angles:
        record(f"rotate_{a:.0f}deg", a, 1.0, "vec", lambda a=a: Rotate(model, L, u, a, every_step=E))
        if args.random_control:
            record(f"rotate_{a:.0f}deg_random", a, 1.0, "random", lambda a=a: Rotate(model, L, r, a, every_step=E))

    mf.close()
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"theta_measured": T, "scale_measured": S, "cells": cells,
                   "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", torch.cuda.max_memory_allocated() / 2**30, out_dir)
    log.info("ROTATE_DONE")


if __name__ == "__main__":
    main()
