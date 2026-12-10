# Poster plan — CS.49900 Audio-Visual Multimodal AI, final term (presentation 2026-12-10)

## Template layout (final-term template.pdf, portrait, KAIST navy header bars)

```
+-----------------------------------------------------------------+
| KAIST           Title is here                                   |
|                 Student name                                    |
|                          CS.49900 Audio-Visual Multimodal AI    |
+--------------------------------+--------------------------------+
| Background                     | Motivation                     |
|  (left half, ~35% height)      |  (right half, ~35% height)     |
+--------------------------------+--------------------------------+
| Methods (full width, ~28% height)                               |
+-----------------------------------------------------------------+
| Results (full width, ~28% height)                               |
+-----------------------------------------------------------------+
```
The template has no box for Related Work, Contributions, Progress Status or System Diagram, which the
guideline requires. Placement below: Related Work -> Background, System Diagram -> Methods,
Contributions -> end of Motivation, Progress Status -> right strip of Results.

## Title (candidates)
1. Does a CoT Vector See? Steering Chain-of-Thought in a VLM Across Text-to-Image Information Shift
2. Reasoning Switch or Perception Aid? CoT Activation Steering on MathVerse
3. Where Does Chain-of-Thought Help a VLM? Text vs. Image Information under Activation Steering

## Background (left top) — CoT, activation steering, related work
- CoT prompting improves multi-step math but costs hundreds of tokens (here: 7 -> ~410 tokens/problem).
- Activation steering: add a direction to the residual stream to change behavior without changing
  the prompt or weights.
- Prior (my LLM study, Qwen2.5-7B): a "start vector" (CoT − Direct at the last prompt token)
  injected once into the Direct prompt recovered the CoT gain on GSM8K (34% -> 86%), but by
  triggering a reasoning trace (~134 tokens) — a reasoning switch, not a latent shortcut.
- Closest prior work (checked 2026-12-04; position our work against these):
  - Zhang & Viteri, arXiv 2409.14026 (ICLR 2025): CoT steering vector ("step by step" − "answer
    immediately") induces CoT in text LLMs. -> our vector is this idea; not new by itself.
  - LIFT, arXiv 2609.31140 (NeurIPS 2026): reasoning vectors from text-only data/LLM improve
    Qwen2.5-VL-7B on MathVista/MathVision (+1–2 pts). No length/trigger measurement, no text-vs-image
    analysis, no MathVerse.
  - Viscot-steer, arXiv 2611.11209: last-input-token contrast vectors (grounding / reasoning) in VLMs,
    incl. Qwen2.5-VL-7B and MathVerse; reasoning vector lengthens outputs. No text-vs-image analysis.
  - Gan et al., ACL 2026 ("Textual Steering Vectors Can Improve Visual Understanding in MLLMs"):
    text-backbone vectors steer MLLMs on perception tasks (CV-Bench, CLEVR).
  - Our gap: what a CoT vector does as the problem's information moves from text into the image
    (MathVerse versions, same problems), split into trigger rate vs accuracy once reasoning starts.
- Related work (one line each; verify citations before printing):
  - Chain-of-Thought prompting — Wei et al., 2022
  - Activation Addition / steering vectors — Turner et al., 2023; Rimsky et al., 2024 (CAA)
  - Representation Engineering — Zou et al., 2023; multilingual reasoning in LLMs/LVLMs via
    RepE (paper/ folder) — closest work on steering a VLM's reasoning
  - Function / task vectors — Todd et al., 2024; Hendel et al., 2023
  - MathVerse (Zhang et al., ECCV 2024): same problem in versions that move information from text
    into the diagram
- Small figure: 4 versions of one MathVerse problem side by side (TO / TD / VD / VO).

## Motivation (right top) — question, why multimodal, contributions
- Research question: in a VLM, does the CoT gain (and the CoT vector) come from reasoning over
  information already given as text, or also from extracting information from the image?
- Why MathVerse: holds the problem fixed and only moves information text -> image, so the
  modality's contribution is isolated (Text Only -> Text Dominant -> Vision Dominant -> Vision Only).
- Two modalities and their interaction:
  - Image tokens precede the instruction, so with causal attention the image encoding is the same
    under Direct and CoT; CoT/vectors can only change how image information is read out.
  - The vector is built per version, so its geometry shows how the image changes the
    "reason now" direction.
- Contributions (3 bullets, final wording after results):
  1. Version-controlled measurement of CoT gain in a VLM: the largest gain is Vision Only (+0.24),
     where CoT first transcribes the problem from the image.
  2. Start vectors per modality condition: diverge in middle layers (TO vs image versions cos
     0.56–0.67 at L10), re-converge in later layers (≥0.86 from L14).
  3. Steering results: a Text Only vector restores CoT-level accuracy on Text Only (0.34 -> 0.48,
     random 0.34), and transfer to the image versions is [Exp B / Exp A results].

## Methods (full width) — system diagram + pipeline
- System diagram (left 60%), one row per stage:
  `[image + question] -> Qwen2.5-VL-7B (vision encoder -> LLM decoder, 28 layers)`
  - Two prompts, Direct vs CoT instruction, same image and question.
  - Take the residual at the last prompt token, layer l: v_l = mean_i (h_CoT − h_Direct),
    50 construction problems, per version.
  - Steering: Direct prompt + α·‖h‖·v̂ injected once at layer l, last token. Controls: norm-matched
    random vector, α = 0.
- Protocol box (right 40%):
  - Model Qwen2.5-VL-7B-Instruct, bf16, greedy.
  - MathVerse testmini, 4 versions.
  - Disjoint problem splits: construction [200:250], dev [0:50], held-out [100:200].
  - Layer and α chosen on Text Only dev only. Sweep: L ∈ {6, 10, 14, 18, 22}, α ∈ {0.5, 1, 2}.
  - Exp A: own-version vector. Exp B: Text Only vector -> all versions.
  - Metric: accuracy, generated tokens, Recovery Ratio = (Acc_vec − Acc_Direct)/(Acc_CoT − Acc_Direct).

## Results (full width) — 3–4 figures + progress strip
- F1. Direct vs CoT by version (bar chart). Have it (dev 50):

  | version | Direct | CoT | gain |
  |---|---|---|---|
  | Text Only | 0.34 | 0.46 | +0.12 |
  | Text Dominant | 0.44 | 0.52 | +0.08 |
  | Vision Dominant | 0.36 | 0.44 | +0.08 |
  | Vision Only | 0.26 | 0.50 | +0.24 |

  Inset: Vision Only Direct answer-letter distribution (A 1 / B 12 / C 12 / D 4 vs gold
  A 11 / B 9 / C 5 / D 4) — Direct guesses without reading the question in the image.
- F2. Cosine between version vectors vs layer (line plot, 6 pairs). Have it.
- F3. Text Only sweep heatmap: accuracy and generated tokens, layer × α, vector vs random. Have it
  (best: L18 α=0.5, 0.48 vs random 0.34; CoT 0.46).
- F4. Exp B / Exp A by version: Direct, CoT, +TO vector, +own vector, +random. PENDING
  (2026-12-04 ~12:50), then held-out [100:200].
- Takeaway box (1–2 sentences, after F4).
- Progress status strip (right edge): done = baselines, vectors, sweep; in progress = Exp A/B;
  next = held-out, error analysis (perception vs reasoning), TD vs VD same/different-image subsets.

## Figure / data sources (~/scratch/cot_vector)
- Baselines: 1204_0843_mv_dev_baselines (rescore with the fixed MathVerse._clean grader)
- Vectors and cosine: 1204_1010_mv_vectors_rel/cosine.json
- Sweep: *_mv_sweep_to/summary.json
- Exp B / A: *_mv_expB_dev*, *_mv_expA_dev_*
