"""Paired comparison of MathVerse steering runs, per version (analysis plan: paper/analysis_plan.md).

Per version, per problem: correct under Direct, CoT (eval_baseline run), Text Only vector and its random
control (Exp B sweep_steer run), own vector and its random control (Exp A sweep_steer runs). All rows are
rescored with the current MathVerse grader. CIs: paired bootstrap over problems, percentile 95%.

Primary test: own vector − Text Only vector, per image version; "own > TO" only if the CI excludes 0.

Also reported (descriptive, added 2026-12-04 before any Exp A / held-out result): per condition, the
fraction of problems where the output reasons (reasoning_tokens > 0: text before the "Final answer"
marker; a Direct answer has none), and accuracy / tokens over those problems only. This separates
"the vector failed to start reasoning" from "the reasoning it started was wrong".

Usage:
    python scripts/analyze_mv_steer.py --baselines <dir> --expB <dir> --expA <dir> [<dir> ...] \
        --out ~/scratch/cot_vector/analysis_<tag>.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cot_vector.tasks import MathVerse  # noqa: E402

VERSIONS = ["Text Only", "Text Dominant", "Vision Dominant", "Vision Only"]
N_BOOT, SEED = 10_000, 0


def load(d):
    rows = []
    with open(Path(os.path.expanduser(d)) / "metrics.jsonl") as f:
        for line in f:
            r = json.loads(line)
            r["correct"] = bool(MathVerse.is_correct(r["pred"], r["gold"]))
            rows.append(r)
    return rows


def table(rows, cond):
    """{(version, problem_index): (correct, generated_tokens, reasoned)} for one condition."""
    return {(r["version"], r["problem_index"]): (r["correct"], r["generated_tokens"], r["reasoning_tokens"] > 0)
            for r in rows if r["condition"] == cond}


def boot_ci(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", required=True)
    ap.add_argument("--expB", required=True)
    ap.add_argument("--expA", nargs="+", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=None,
                    help="keep only steering rows with this alpha (for runs that swept several alphas)")
    args = ap.parse_args()

    keep = (lambda rows: rows) if args.alpha is None else (
        lambda rows: [r for r in rows if abs(r["alpha"] - args.alpha) < 1e-9])
    base, b = load(args.baselines), keep(load(args.expB))
    a = keep([r for d in args.expA for r in load(d)])
    conds = {"direct": table(base, "direct"), "cot": table(base, "cot"),
             "to_vec": table(b, "cot"), "to_random": table(b, "random"),
             "own_vec": table(a, "cot"), "own_random": table(a, "random")}
    rng = np.random.default_rng(SEED)
    out = {"n_boot": N_BOOT, "seed": SEED, "runs": vars(args), "versions": {}}

    def paired(v, x, y, probs):
        d = np.array([conds[x][(v, p)][0] - conds[y][(v, p)][0] for p in probs], dtype=float)
        lo, hi = boot_ci(d, rng)
        return {"diff": float(d.mean()), "ci95": [lo, hi], "n": len(d),
                "excludes_0": bool(lo > 0 or hi < 0)}

    for v in VERSIONS:
        have = [c for c in conds if any(k[0] == v for k in conds[c])]
        probs = sorted(set.intersection(*[{p for (vv, p) in conds[c] if vv == v} for c in have]), key=int)
        if not probs:
            continue
        acc = {c: float(np.mean([conds[c][(v, p)][0] for p in probs])) for c in have}
        tok = {c: float(np.mean([conds[c][(v, p)][1] for p in probs])) for c in have}
        reasoned = {c: [p for p in probs if conds[c][(v, p)][2]] for c in have}
        res = {"n": len(probs), "accuracy": acc, "mean_generated_tokens": tok,
               "frac_reasoning": {c: len(reasoned[c]) / len(probs) for c in have},
               "accuracy_when_reasoning": {c: float(np.mean([conds[c][(v, p)][0] for p in reasoned[c]]))
                                           if reasoned[c] else None for c in have},
               "tokens_when_reasoning": {c: float(np.mean([conds[c][(v, p)][1] for p in reasoned[c]]))
                                         if reasoned[c] else None for c in have},
               # CoT accuracy on the same problems where this condition reasoned: is that subset easy?
               "cot_accuracy_on_same_problems": {c: float(np.mean([conds["cot"][(v, p)][0] for p in reasoned[c]]))
                                                 if reasoned[c] and "cot" in have else None for c in have},
               "paired": {}}
        for x, y in [("to_vec", "direct"), ("to_vec", "to_random"), ("to_vec", "cot"),
                     ("own_vec", "direct"), ("own_vec", "own_random"), ("own_vec", "cot"),
                     ("own_vec", "to_vec")]:
            if x in have and y in have:
                res["paired"][f"{x}-{y}"] = paired(v, x, y, probs)
        gap = acc["cot"] - acc["direct"]
        for x in ("to_vec", "own_vec"):
            if x in acc:
                res[f"recovery_{x}"] = (acc[x] - acc["direct"]) / gap if gap >= 0.05 else None
        out["versions"][v] = res

    print(f"{'version':16s} {'n':>3s} " + " ".join(f"{c:>10s}" for c in conds))
    for v, r in out["versions"].items():
        print(f"{v:16s} {r['n']:3d} " + " ".join(
            f"{r['accuracy'][c]:10.3f}" if c in r["accuracy"] else f"{'-':>10s}" for c in conds))
    print("\nreasoning started: fraction | accuracy when reasoning (CoT on the same problems) | tokens")
    for v, r in out["versions"].items():
        print(f"  {v:16s} " + "  ".join(
            f"{c}={r['frac_reasoning'][c]:.2f}|"
            + (f"{r['accuracy_when_reasoning'][c]:.2f}(CoT {r['cot_accuracy_on_same_problems'][c]:.2f})"
               f"|{r['tokens_when_reasoning'][c]:.0f}"
               if r["accuracy_when_reasoning"][c] is not None else "-|-")
            for c in r["frac_reasoning"]))
    print("\npaired differences (95% paired-bootstrap CI):")
    for v, r in out["versions"].items():
        for k, s in r["paired"].items():
            mark = " *" if s["excludes_0"] else ""
            print(f"  {v:16s} {k:22s} {s['diff']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]{mark}")
    print("\nPRIMARY (own_vec − to_vec, image versions):")
    for v in VERSIONS[1:]:
        s = out["versions"].get(v, {}).get("paired", {}).get("own_vec-to_vec")
        if s:
            verdict = ("own > TO" if s["diff"] > 0 else "TO > own") if s["excludes_0"] else "no detectable difference"
            print(f"  {v:16s} {s['diff']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] -> {verdict}")
    out_path = Path(os.path.expanduser(args.out))
    if out_path.exists():
        sys.exit(f"{out_path} exists; not overwriting")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
