# Do Chain-of-Thought Steering Vectors Work in a VLM?

**Yes, with fewer tokens, but harder when information is in the image.**

Course project for CS.49900 Audio-Visual Multimodal AI (KAIST, Fall 2026).
Poster: [`paper/sunwoobae_poster_final.pptx`](paper/sunwoobae_poster_final.pptx)

## Summary

We build a CoT steering vector inside Qwen2.5-VL-7B-Instruct: the mean difference of the residual
state at the last prompt token (layer 18) between a "solve step by step" prompt and an "answer only"
prompt, over 50 problems. We add it once, at prefill, to the Direct ("answer only") prompt
(h ← h + α‖h‖v̂).

On MathVerse (testmini), each problem comes in four versions that move information from the text
into the figure: Text Only (TO), Text Dominant (TD), Vision Dominant (VD), Vision Only (VO). We
compare the Text Only vector with each version's own vector on 100 held-out problems per version.

| Held-out, L18, α = 0.5 | TO | TD | VD | VO |
|---|---|---|---|---|
| Direct accuracy | 0.40 | 0.49 | 0.37 | 0.29 |
| CoT prompt accuracy | 0.47 | 0.57 | 0.45 | 0.40 |
| Direct + own vector accuracy | 0.50* | 0.54 | 0.49 | 0.44 |
| Tokens, CoT prompt → own vector | 443 → 204* | 449 → 307 | 406 → 323 | 419 → 309 |
| Reasoning-start rate, Text Only vector | 67% | 84% | 75% | 39% |
| Reasoning-start rate, own vector | 67%* | 100% | 98% | 89% |

\* For TO, the own vector is the Text Only vector.

- **Yes:** with each version's own vector, one injection reaches CoT-level accuracy on all four
  versions (accuracy − CoT: −0.03 to +0.04, all 95% CIs include 0), with 20–54% fewer tokens.
- **But harder on images:** among image versions, the more information sits in the image, the less
  often the Text Only vector starts reasoning. On VO, the own vector scores +0.08 higher
  (95% CI [+0.01, +0.15], unadjusted for the three per-version tests). At α = 1 (post hoc) both
  vectors always start reasoning and the gap vanishes: the own vector changes *whether* the model
  reasons, not *how well*.

Limits: one model, n = 100 per version; the start-rate gap appears at moderate strength
(L18, α = 0.5) and vanishes at α = 1 or at layer 22 (both post hoc).

The analysis plan was fixed before any held-out result: [`paper/analysis_plan.md`](paper/analysis_plan.md).

## Setup

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

Needs one GPU with ~20 GB memory (bf16). Run outputs go to `output_root` in the config
(`~/scratch/cot_vector/<MMDD_HHMM>_<tag>/`), each with `config.yaml`, `metrics.jsonl`, `stdout.log`.

## Reproduce

The MathVerse pipeline is in `scripts/runs/run_mathverse_phase*.sh`. The scripts `cd` into the
original project path; edit that line to your clone before running.

| Phase | What it runs |
|---|---|
| 1 | Smoke test; per-version vectors from construction problems [200:250]; dev [0:50] Direct + CoT |
| 2, 2b | Layer × α sweep on Text Only dev → L18, α = 0.5; Exp B (Text Only vector → all versions) and Exp A (own vector → its version) on dev |
| 3 | Held-out [100:200]: Direct + CoT baselines, Exp B and Exp A at L18, α = 0.5 (primary test) |
| 4 | Held-out at α = 1 (post hoc) |
| 5 | Held-out at layer 22 (post hoc) |

Key scripts:

- `scripts/build_vectors_vlm.py`: builds the per-version vectors.
- `scripts/eval_baseline.py`: runs Direct / CoT / brief-prompt baselines (`configs/baseline_mathverse*.yaml`).
- `scripts/sweep_steer.py`: runs the steered generations.
- `scripts/analyze_mv_steer.py --baselines <run> --expB <run> --expA <runs...> --out <json>`: paired
  comparisons with bootstrap CIs.
- `scripts/make_poster.py --config configs/poster.yaml`: figures and numbers. It needs the course
  poster template, which is not included in this repository.
- `scripts/tile_poster_a4.py`: splits a poster PDF into A4 tiles for printing.

The other scripts in `scripts/` and `scripts/runs/` are from earlier text-LLM experiments on the
same idea (GSM8K, MATH500, AIME, and others).

## License

MIT. See [LICENSE](LICENSE).

The MathVerse example problem in `paper/poster/fig_example.png` and the poster comes from the
[MathVerse](https://github.com/ZrrSkywalker/MathVerse) dataset and is not covered by this license.
