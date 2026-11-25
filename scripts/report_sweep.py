"""Tabulate a sweep run: accuracy grids per injection mode, plus CIs for the cot condition.

Usage:
    python scripts/report_sweep.py --run ~/scratch/cot_vector/<sweep dir> [--baseline-run <dir>]
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline-run", default="~/scratch/cot_vector/0922_1233_baseline_gsm8k")
    args = ap.parse_args()
    d = Path(os.path.expanduser(args.run))
    s = json.load(open(d / "summary.json"))
    rows = [json.loads(l) for l in open(d / "metrics.jsonl")]

    none = {r["id"]: r["correct"] for r in rows if r["condition"] == "none"}
    dev = sorted(none)
    base = [json.loads(l) for l in open(Path(os.path.expanduser(args.baseline_run)) / "metrics.jsonl")]
    acc_cot = sum(r["correct"] for r in base if r["condition"] == "cot" and r["id"] in none) / len(dev)
    acc_dir = sum(none.values()) / len(dev)
    print(f"dev n={len(dev)}  Direct={acc_dir:.3f}  CoT={acc_cot:.3f}  Delta_CoT={acc_cot-acc_dir:+.3f}\n")

    injs = [i for i in ["one_shot", "every_step"] if any(c.get("injection") == i for c in s["cells"])]
    layers = sorted({c["layer"] for c in s["cells"] if c["layer"] is not None})
    alphas = sorted({c["alpha"] for c in s["cells"] if c["condition"] != "none"})

    def cell(cond, L, a, inj):
        return next((c for c in s["cells"] if c["condition"] == cond and c["layer"] == L
                     and c["alpha"] == a and c.get("injection") == inj), None)

    for inj in injs:
        print(f"=== {inj} ===  (accuracy / mean reasoning tokens)")
        head = "  cond    L   " + "".join(f"  a={a:<9}" for a in alphas)
        print(head)
        for cond in ["cot", "neg", "random", "mid"]:
            for L in layers:
                line = f"  {cond:<7} {L:<3} "
                for a in alphas:
                    c = cell(cond, L, a, inj)
                    line += f"  {c['accuracy']:.2f}/{c['mean_reasoning_tokens']:<5.0f}" if c else "   -  "
                print(line)
            print()

    rng = random.Random(0)
    print("cot condition, delta vs Direct with paired bootstrap 95% CI:")
    print("  inj         L   alpha   acc     delta     95%CI            recovery  fmt_broken  trunc  acc_first  multi")
    best = None
    for inj in injs:
        for L in layers:
            for a in alphas:
                c = cell("cot", L, a, inj)
                if not c:
                    continue
                cc = {r["id"]: r["correct"] for r in rows if r["condition"] == "cot"
                      and r["layer"] == L and r["alpha"] == a and r.get("injection") == inj}
                ds = []
                for _ in range(4000):
                    smp = [dev[rng.randrange(len(dev))] for _ in dev]
                    ds.append((sum(cc[i] for i in smp) - sum(none[i] for i in smp)) / len(smp))
                ds.sort()
                dl = c["accuracy"] - acc_dir
                print(f"  {inj:<11} {L:<3} {a:<6} {c['accuracy']:.3f}  {dl*100:+5.1f}pt  "
                      f"[{ds[100]*100:+5.1f},{ds[3900]*100:+5.1f}]   {dl/(acc_cot-acc_dir):+.3f}    "
                      f"{c.get('frac_format_broken', float('nan')):.2f}       {c['truncated']:<5}  "
                      f"{c.get('accuracy_first_marker', float('nan')):.3f}      {c.get('n_multi_marker', '-')}")
                if best is None or dl > best[0]:
                    best = (dl, inj, L, a, ds[100], ds[3900])
    if best:
        print(f"\nbest cot cell: {best[1]} L{best[2]} alpha={best[3]}  delta={best[0]*100:+.1f}pt  "
              f"CI=[{best[4]*100:+.1f},{best[5]*100:+.1f}]  "
              f"{'SIGNIFICANT' if best[4] > 0 else 'not significant (CI includes 0)'}")


if __name__ == "__main__":
    main()
