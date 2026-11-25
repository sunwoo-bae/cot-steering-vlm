"""Build a contrast vector whose two sides may differ in questions, domain, or have no question at all.

    v_l = mean_{prompts in plus} h_l[last prompt token] - mean_{prompts in minus} h_l[last prompt token]

Sides are defined in configs/contrast_vectors.yaml. The output vectors.pt has the same `v_mean` / `ids`
fields as scripts/build_vector.py, so scripts/sweep_steer.py can inject it unchanged. Also written:
natural_alpha.json = ||v_l|| / mean ||h_l(minus)||, the vector's own size in sweep_steer's alpha units.

Usage:
    python scripts/build_contrast_vector.py --config configs/contrast_vectors.yaml --name instr_only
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
from eval_baseline import load_model  # noqa: E402

log = logging.getLogger("contrast")


def side_prompts(side, seed):
    """[(id, user message)] for one side."""
    ins = side["instruction"]
    if isinstance(ins, dict):
        with open(ins["from"]) as f:
            ins = yaml.safe_load(f)["conditions"][ins["key"]]["instruction"]
    if side["questions"] == "none":
        return [("instruction_only", ins)]
    with open(side["data_config"]) as f:
        d = yaml.safe_load(f)["data"]
    q = side["questions"]
    ex = get_task(d).load_subset(d["name"], d["config"], d["split"], q["n"], seed, offset=q["offset"])
    return [(f"{d['name']}:{e['id']}", f"{ins}\n\n{e['question']}") for e in ex]


@torch.no_grad()
def last_token_states(tok, model, prompts, layers):
    out = []
    for _, content in prompts:
        inp = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to("cuda")
        with ResidualCapture(model, layers) as cap:
            model(**inp)
        out.append(torch.stack([cap.acts[l][0, -1] for l in layers]))   # [L, d]
    return torch.stack(out)                                               # [N, L, d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True, help="entry under `vectors:` in the config")
    ap.add_argument("--model", default=None, help="override model.name, e.g. meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--tag", default=None, help="override run tag (default: config tag)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.model:
        cfg["model"]["name"] = args.model
    if args.tag:
        cfg["tag"] = args.tag
    spec = cfg["vectors"][args.name]
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{cfg['tag']}_{args.name}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "build": {"name": args.name, "spec": spec}}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    log.info("seed=%d out_dir=%s", seed, out_dir)

    P, M = side_prompts(spec["plus"], seed), side_prompts(spec["minus"], seed)
    log.info("plus: %d prompts, e.g. %r", len(P), P[0][1][:200])
    log.info("minus: %d prompts, e.g. %r", len(M), M[0][1][:200])
    tok, model = load_model(cfg["model"])
    layers = list(range(model.config.num_hidden_layers))
    HP, HM = last_token_states(tok, model, P, layers), last_token_states(tok, model, M, layers)
    v_mean = HP.mean(0) - HM.mean(0)                                     # [L, d]
    nat = (v_mean.norm(dim=-1) / HM.norm(dim=-1).mean(0)).tolist()
    for l in (14, 20, 21, 22, 24):
        log.info("layer %d: ||v||=%.2f  natural_alpha=||v||/||h_minus||=%.3f", l, v_mean[l].norm(), nat[l])
    torch.save({"v_mean": v_mean, "ids": [p[0] for p in P] + [m[0] for m in M], "h_plus_mean": HP.mean(0),
                "h_minus_mean": HM.mean(0), "layers": layers}, out_dir / "vectors.pt")
    with open(out_dir / "natural_alpha.json", "w") as f:
        json.dump({"natural_alpha": nat}, f)
    log.info("max_memory_allocated=%.2fGB wrote %s", torch.cuda.max_memory_allocated() / 2**30, out_dir)


if __name__ == "__main__":
    main()
