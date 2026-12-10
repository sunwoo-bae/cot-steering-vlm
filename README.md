# Do Chain-of-Thought Steering Vectors Work in a VLM?

**Yes, with fewer tokens, but harder when information is in the image.**

Course project for CS.49900 Audio-Visual Multimodal AI (KAIST, Fall 2026).
Poster: [`paper/sunwoobae_poster_final.pptx`](paper/sunwoobae_poster_final.pptx)

## Background

Chain-of-thought (CoT) prompting ("solve step by step") makes a language model write out its
reasoning before answering, which improves accuracy on multi-step math. A **CoT steering vector**
tries to get the same effect without the prompt: it is a direction in the model's hidden activations
that separates "about to reason step by step" from "about to answer directly". Adding this vector to
the model's activations at inference time can make the model reason even when the prompt asks for
the answer only. Prior work showed this in text-only language models
([Zhang & Viteri, ICLR 2025 Workshop](https://arxiv.org/abs/2409.14026)), and transferred CoT or
reasoning vectors from text models into VLMs
([L2V-CoT, AAAI 2026](https://arxiv.org/abs/2511.17910); [LIFT, NeurIPS 2026](https://arxiv.org/abs/2609.31140)).

This project builds the vector inside a **vision-language model (VLM)**, separately for each
MathVerse version, and asks how the effect changes when the information needed to solve a problem
moves from the text into the image.

## Setup of the study

- **Model:** Qwen2.5-VL-7B-Instruct, greedy decoding.
- **Data:** [MathVerse](https://github.com/ZrrSkywalker/MathVerse) (testmini). Each math problem
  comes in versions that move its conditions from the text into the figure. We use four:
  **Text Only (TO)** (no image), **Text Dominant (TD)**, **Vision Dominant (VD)**, and
  **Vision Only (VO)** (the whole question is in the image). The versions are the same problem.
- **Two prompts:** a **Direct** prompt ("answer only, no reasoning") and a **CoT** prompt
  ("solve step by step").
- **Steering vector:** for each version, we run 50 problems under both prompts and take the hidden
  state at layer 18 at the last prompt token (just before the model starts answering). The vector is
  the average of (CoT hidden state − Direct hidden state).
- **Steering:** we give the model the Direct prompt and add the vector once, before generation
  starts: h ← h + α‖h‖v̂, where v̂ is the unit vector and **α** sets the strength.
- **Two vectors per version:**
  - **Text Only vector:** built from Text Only problems and used on all four versions (Exp B).
  - **Own vector:** built from each version's own problems and used on that version (Exp A).
- **Data splits** (disjoint problems): 50 problems to build the vectors, 50 Text Only
  **dev** problems to choose the layer and α, and 100 **held-out** problems per version for the
  final test. The held-out problems were not used for any choice.
- **Primary test:** on held-out problems, accuracy with the own vector minus accuracy with the Text
  Only vector, per image version, with a 95% confidence interval (CI) from a paired bootstrap
  (10,000 resamples). This test was fixed in advance: [`paper/analysis_plan.md`](paper/analysis_plan.md).
- **Reasoning-start rate:** the share of problems where the steered model writes reasoning before
  its final answer instead of answering directly.

## Results

All numbers are on the 100 held-out problems per version, with the vector at layer 18, α = 0.5,
unless noted.

### 1. Harder when information is in the image

| | TO | TD | VD | VO |
|---|---|---|---|---|
| Reasoning-start rate, Text Only vector | 67% | 84% | 75% | 39% |
| Reasoning-start rate, own vector | 67%\* | 100% | 98% | 89% |
| Accuracy, Text Only vector | 0.50 | 0.56 | 0.49 | 0.36 |
| Accuracy, own vector | 0.50\* | 0.54 | 0.49 | 0.44 |

\* For TO, the own vector is the Text Only vector.

- **Harder on images:** among the image versions (TD → VD → VO), the more information sits in
  the image, the less often the Text Only vector makes the model start reasoning (84% → 39%).
  On VO, the own vector scores 0.08 higher than the Text Only vector (95% CI [+0.01, +0.15];
  not adjusted for testing three versions).
- **Why:** when we make both vectors stronger (α = 1, a check added after seeing the results,
  i.e. post hoc), both make the model reason on every problem, and their accuracy becomes the same
  (VO: own − Text Only = −0.04, 95% CI [−0.10, +0.02]).
  So the own vector changes *whether* the model reasons, not *how well* it reasons.

### 2. CoT-level accuracy with fewer tokens

| | TO | TD | VD | VO |
|---|---|---|---|---|
| Accuracy, Direct prompt (no vector) | 0.40 | 0.49 | 0.37 | 0.29 |
| Accuracy, CoT prompt | 0.47 | 0.57 | 0.45 | 0.40 |
| Accuracy, Direct prompt + own vector | 0.50\* | 0.54 | 0.49 | 0.44 |
| Generated tokens, CoT prompt | 443 | 449 | 406 | 419 |
| Generated tokens, Direct prompt + own vector | **204 (−54%)**\* | **307 (−32%)** | **323 (−20%)** | **309 (−26%)** |
| Same, only problems where the vector made the model reason (vs CoT on the same problems) | 299 vs 465 (−36%)\* | 307 vs 449 (−32%) | 330 vs 410 (−20%) | 346 vs 424 (−18%) |
| *Post hoc:* accuracy, "Think briefly, then answer" prompt | 0.54 | 0.53 | 0.42 | 0.40 |
| *Post hoc:* generated tokens, "Think briefly, then answer" prompt | 349 (−21%) | 367 (−18%) | 357 (−12%) | 384 (−8%) |

\* For TO, the own vector is the Text Only vector. Percentages are relative to the CoT prompt.

- **Fewer tokens at CoT-level accuracy:** with each version's own vector, one injection reaches
  CoT-level accuracy on all four versions (accuracy − CoT: −0.03 to +0.04, all 95% CIs include 0)
  while generating 20–54% fewer tokens than the CoT prompt.
- **Not only from skipping reasoning:** part of the saving (mainly on TO and VO) comes from problems where
  the model answers without reasoning, but on problems where it does reason, the reasoning itself is 18–36%
  shorter than CoT on the same problems. The saving shrinks as information moves into the image
  (TD −32% → VD −20% → VO −18%).
- **Fewer tokens than simply asking for brevity (post hoc):** a "Think briefly, then answer" prompt
  cuts only 8–21% of CoT tokens. Its accuracy is not different from the vector's (all 95% CIs
  include 0), but the vector uses fewer tokens on all four versions (95% CI excludes 0 for TO, TD,
  and VO). Only one brief prompt wording was tested.

**Limits:** one model, 100 problems per version. The start-rate gap appears at moderate strength
(layer 18, α = 0.5) and disappears at α = 1 or at layer 22 (both post hoc).

## Installation

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

Needs one GPU with about 20 GB of memory (bf16). The model and MathVerse are downloaded from
Hugging Face on first use. Each run writes `config.yaml`, `metrics.jsonl` (one line per problem),
and `stdout.log` to `output_root` from the config (`~/scratch/cot_vector/<MMDD_HHMM>_<tag>/`).

## Reproduce

The experiment runs in phases, one shell script each, in `scripts/runs/run_mathverse_phase*.sh`.
Each script starts with `cd` into the original project path; change that line to your clone.

| Phase | What it runs |
|---|---|
| 1 | Smoke test; build the per-version vectors from problems [200:250]; Direct and CoT prompts on dev problems [0:50] |
| 2, 2b | Layer × α sweep on Text Only dev, which chose layer 18, α = 0.5; Exp B and Exp A on dev |
| 3 | Dev check at α = 1; held-out problems [100:200]: Direct and CoT baselines, Exp B and Exp A at layer 18, α = 0.5 (primary test) |
| 4 | Held-out at α = 1 (post hoc) |
| 5 | Held-out at layer 22 (post hoc) |

Main scripts:

| Script | Purpose |
|---|---|
| `scripts/build_vectors_vlm.py` | Build the per-version steering vectors |
| `scripts/eval_baseline.py` | Run unsteered prompts (Direct, CoT, and a "think briefly" prompt), configs in `configs/baseline_mathverse*.yaml` |
| `scripts/sweep_steer.py` | Run steered generation over layers and α |
| `scripts/analyze_mv_steer.py --baselines <run> --expB <run> --expA <runs...> --out <json>` | Paired comparisons with bootstrap CIs, per version |
| `scripts/make_poster.py --config configs/poster.yaml` | Figures and numbers for the poster (needs the course poster template, not included) |
| `scripts/tile_poster_a4.py` | Split a poster PDF into A4 pages for printing |

Shared code is in `cot_vector/`: activation hooks (`hooks.py`) and dataset loading and answer
grading (`tasks.py`, `gsm8k.py`).

## License

MIT. See [LICENSE](LICENSE).

The MathVerse example problem shown in `paper/poster/fig_example.png` and in the poster comes from the
[MathVerse](https://github.com/ZrrSkywalker/MathVerse) dataset and is not covered by this license.
