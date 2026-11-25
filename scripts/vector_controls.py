"""Phase 4a-control: is v_l specific to the END of reasoning, or generic to being inside a trace?

The (b) vector compares a token deep inside a long CoT trace against the last token of a short
Direct prompt. That contrast carries a position/mode component ("I am in the middle of a long
math derivation") on top of any reasoning-state component. If the mean difference taken at an
ARBITRARY position inside the trace points the same way as the one taken at the end of
reasoning, then the end-of-reasoning position is doing no work and v_l is a mode direction.

Builds mean difference vectors at four CoT positions against the same h^Direct, and reports
per-layer cosine similarities between them, plus the token identity at each position.

Usage:
    python scripts/vector_controls.py --config configs/baseline_gsm8k.yaml \
        --construct-run ~/scratch/cot_vector/0922_1331_construct
"""
import argparse
import collections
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
from build_vector import marker_starts_line  # noqa: E402
from eval_baseline import load_model  # noqa: E402
from phase2_extract import cot_forced_inputs, direct_inputs  # noqa: E402

log = logging.getLogger("controls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--construct-run", required=True)
    ap.add_argument("--tag", default="vector_controls")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(os.path.expanduser(cfg["output_root"])) / f"{datetime.now():%m%d_%H%M}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out_dir / "stdout.log")])
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "controls": vars(args)}, f, sort_keys=False)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    rows = [json.loads(l) for l in open(Path(os.path.expanduser(args.construct_run)) / "metrics.jsonl")]
    cot = {r["id"]: r for r in rows if r["condition"] == "cot"}
    usable = [i for i in sorted(cot) if cot[i]["correct"] and marker_starts_line(cot[i]["output"])]
    log.info("usable construction examples: %d", len(usable))

    tok, model = load_model(cfg["model"])
    layers = list(range(model.config.num_hidden_layers))
    ds = __import__("datasets").load_dataset(cfg["data"]["name"], cfg["data"]["config"],
                                             split=cfg["data"]["split"])

    names = ["end_of_reasoning", "mid_trace", "early_trace", "marker_end"]
    acc = {n: [] for n in names}
    toks = {n: collections.Counter() for n in names}
    rng = random.Random(seed)
    for i in usable:
        inp_c, n_prompt, marker = cot_forced_inputs(tok, cfg["conditions"]["cot"]["instruction"],
                                                    ds[i]["question"], cot[i]["output"])
        if marker is None or marker <= n_prompt:
            continue
        with torch.no_grad(), ResidualCapture(model, layers) as cap_c:
            model(**inp_c)
        inp_d = direct_inputs(tok, cfg["conditions"]["direct"]["instruction"], ds[i]["question"])
        with torch.no_grad(), ResidualCapture(model, layers) as cap_d:
            model(**inp_d)
        ids_c = inp_c["input_ids"][0].tolist()
        span = marker - n_prompt                       # length of the reasoning trace in tokens
        pos = {
            "end_of_reasoning": marker - 1,
            "mid_trace": n_prompt + span // 2,
            "early_trace": n_prompt + max(1, span // 10),
            "marker_end": min(marker + 2, len(ids_c) - 1),
        }
        hd = torch.stack([cap_d.acts[l][0, -1] for l in layers])
        for n, p in pos.items():
            hc = torch.stack([cap_c.acts[l][0, p] for l in layers])
            acc[n].append(hc - hd)
            toks[n][tok.decode([ids_c[p]])] += 1

    vs = {n: torch.stack(acc[n]).mean(0) for n in names}      # each [L, d]
    N = len(acc["end_of_reasoning"])
    log.info("built %d mean vectors from N=%d examples", len(names), N)

    for n in names:
        log.info("token at %-16s top5: %s", n, toks[n].most_common(5))

    ref = vs["end_of_reasoning"]
    log.info("cosine(v_end_of_reasoning, v_<other>) per layer:")
    table = []
    for l in [0, 2, 6, 10, 14, 18, 22, 26, 27]:
        row = {"layer": l}
        for n in names[1:]:
            row[n] = round(torch.nn.functional.cosine_similarity(
                ref[l], vs[n][l], dim=0).item(), 4)
        table.append(row)
        log.info("  L%-2d  mid=%.3f  early=%.3f  marker_end=%.3f",
                 l, row["mid_trace"], row["early_trace"], row["marker_end"])

    full = {n: [round(torch.nn.functional.cosine_similarity(ref[l], vs[n][l], dim=0).item(), 4)
                for l in layers] for n in names[1:]}
    summary = {"n_used": N, "cosine_table": table, "cosine_full": full,
               "tokens": {n: toks[n].most_common(10) for n in names},
               "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}
    torch.save(vs, out_dir / "control_vectors.pt")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("max_memory_allocated=%.2fGB wrote %s", summary["max_memory_allocated_gb"], out_dir)


if __name__ == "__main__":
    main()
