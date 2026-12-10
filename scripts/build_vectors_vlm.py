"""Start-of-reasoning vectors per MathVerse version, on a VLM (no CoT generation needed).

For each construction problem i and version m (Text Only / Text Dominant / Vision Dominant / Vision Only):
    h^CoT_{i,m,l}    = residual after block l at the last token of the CoT prompt
    h^Direct_{i,m,l} = residual after block l at the last token of the Direct prompt
    v_{m,l}          = mean_i (h^CoT - h^Direct)
Same position and definition as build_vector.py --position start (v1). The two prompts share the image
and the question and differ only in the instruction line.

Writes, per version, vectors_<version>.pt with the same fields as build_vector.py (v_mean, per_example,
h_cot, h_direct, ids, layers), so the steering scripts can load any of them. Also writes
cosine.json: per layer, the 4x4 cosine matrix between the version vectors.

Check on the shared prefix: tokens before the instruction (system turn, image tokens) are identical in
the two prompts, and with causal attention their states should be too. The largest ||h_CoT - h_Direct|| / ||h_Direct||
over those positions is logged per version (expected ~0; nonzero only through bf16 kernel numerics).

Usage:
    python scripts/build_vectors_vlm.py --config configs/baseline_mathverse.yaml --offset 200 --n 50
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
from cot_vector.hooks import ResidualCapture  # noqa: E402
from cot_vector.tasks import get_task  # noqa: E402
from eval_baseline import build_inputs, load_model  # noqa: E402

log = logging.getLogger("build_vectors_vlm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--offset", type=int, required=True, help="construction split start (problems)")
    ap.add_argument("--n", type=int, required=True, help="number of construction problems")
    ap.add_argument("--pos-key", default="cot")
    ap.add_argument("--neg-key", default="direct")
    ap.add_argument("--tag", default="vlm_vectors_start")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "build_vectors_vlm": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    log.info("seed=%d out_dir=%s", seed, out_dir)

    d = cfg["data"]
    examples = get_task(d).load_subset(d["name"], d["config"], d["split"], args.n, seed,
                                       offset=args.offset, versions=d["versions"])
    log.info("construction: %d rows, problems %s...", len(examples),
             sorted({e["problem_index"] for e in examples}, key=int)[:5])

    tok, model = load_model(cfg["model"])
    layers = list(range(model.config.get_text_config().num_hidden_layers))
    ins = {k: cfg["conditions"][k]["instruction"] for k in (args.pos_key, args.neg_key)}

    per = {v: {"diffs": [], "hc": [], "hd": [], "ids": [], "prefix_maxdiff": 0.0} for v in d["versions"]}
    for k, ex in enumerate(examples):
        caps, ids = {}, {}
        for key in (args.pos_key, args.neg_key):
            inp = build_inputs(tok, ins[key].replace("<answer>", ex["answer_form"]), ex["question"],
                               image=ex["image"])
            with torch.no_grad(), ResidualCapture(model, layers) as cap:
                model(**inp)
            caps[key], ids[key] = cap.acts, inp["input_ids"][0].tolist()
        # shared prefix: identical token ids at the start of both prompts
        n_pre = next(j for j, (a, b) in enumerate(zip(ids[args.pos_key], ids[args.neg_key])) if a != b)
        hc = torch.stack([caps[args.pos_key][l][0, -1] for l in layers])   # [L, d]
        hd = torch.stack([caps[args.neg_key][l][0, -1] for l in layers])
        # relative per position: ||dh|| / ||h||. An absolute max is dominated by bf16 rounding on the
        # attention-sink token, whose residual norm is orders of magnitude above the rest.
        pre = max(((caps[args.pos_key][l][0, :n_pre] - caps[args.neg_key][l][0, :n_pre]).norm(dim=-1)
                   / caps[args.neg_key][l][0, :n_pre].norm(dim=-1).clamp_min(1e-6)).max().item()
                  for l in layers)
        p = per[ex["version"]]
        p["diffs"].append(hc - hd); p["hc"].append(hc); p["hd"].append(hd); p["ids"].append(ex["id"])
        p["prefix_maxdiff"] = max(p["prefix_maxdiff"], pre)
        if (k + 1) % 20 == 0:
            log.info("extracted %d/%d", k + 1, len(examples))

    summary = {"versions": {}, "n_problems": args.n, "offset": args.offset}
    vmeans = {}
    for v, p in per.items():
        V, HC, HD = torch.stack(p["diffs"]), torch.stack(p["hc"]), torch.stack(p["hd"])
        v_mean = V.mean(0)
        vmeans[v] = v_mean
        fname = f"vectors_{v.lower().replace(' ', '_')}.pt"
        torch.save({"v_mean": v_mean, "per_example": V, "h_cot": HC, "h_direct": HD,
                    "ids": p["ids"], "layers": layers, "version": v}, out_dir / fname)
        diag = [{"layer": l,
                 "consistency": round(v_mean[l].norm().item() / V[:, l].norm(dim=-1).mean().item(), 4),
                 "v_norm": round(v_mean[l].norm().item(), 2),
                 "h_direct_norm": round(HD[:, l].norm(dim=-1).mean().item(), 2),
                 "v_over_h_direct": round(v_mean[l].norm().item() / HD[:, l].norm(dim=-1).mean().item(), 3)}
                for l in layers]
        summary["versions"][v] = {"file": fname, "n": len(p["ids"]),
                                  "shared_prefix_max_rel_diff": p["prefix_maxdiff"], "diagnostics": diag}
        log.info("[%s] N=%d shared-prefix max||dh||/||h||=%.3g  L14/L22 consistency=%.3f/%.3f  ||v||/||h||=%.3f/%.3f",
                 v, len(p["ids"]), p["prefix_maxdiff"], diag[14]["consistency"], diag[22]["consistency"],
                 diag[14]["v_over_h_direct"], diag[22]["v_over_h_direct"])

    names = list(vmeans)
    cos = {}
    for l in layers:
        M = torch.stack([vmeans[v][l] for v in names])
        M = M / M.norm(dim=-1, keepdim=True)
        cos[l] = (M @ M.T).tolist()
    with open(out_dir / "cosine.json", "w") as f:
        json.dump({"versions": names, "by_layer": cos}, f)
    for l in (6, 14, 18, 22, 26):
        log.info("cosine L%d:\n%s", l, "\n".join(
            f"  {names[a]:>15s} " + " ".join(f"{cos[l][a][b]:.3f}" for b in range(len(names)))
            for a in range(len(names))))

    summary["max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir)


if __name__ == "__main__":
    main()
