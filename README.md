# cot_vector

## Setup
```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run
```bash
python train.py --config configs/base.yaml
```
CoT Activation Steering for Token-Efficient Reasoning

1. Project Goal

We want to investigate the following research question:

Can the performance gain of explicit Chain-of-Thought (CoT) be partially recovered through activation intervention while generating zero or substantially fewer intermediate reasoning tokens?

The central scientific question is not merely whether activation steering can trigger CoT behavior. Prior work already shows that reasoning-related activation directions can induce reasoning behavior.

Instead, we want to understand:

How much of the benefit of explicit CoT comes from entering a reusable latent reasoning state, versus the sequential computation performed through intermediate reasoning tokens?

Conceptually:

[
\Delta_{\mathrm{CoT}}

\Delta_{\mathrm{state}}
+
\Delta_{\mathrm{sequential\ compute}}
]

We want to experimentally estimate how much of (\Delta_{\mathrm{CoT}}) can be recovered through activation-space intervention alone.

⸻

2. Main Hypothesis

For the same problem (x), compare:

Direct

[
x \rightarrow answer
]

No intermediate reasoning tokens.

Explicit CoT

[
x \rightarrow r_1,r_2,\ldots,r_n \rightarrow answer
]

CoT-Vector + Direct

[
x
\xrightarrow{+v_{\mathrm{CoT}}}
answer
]

where (v_{\mathrm{CoT}}) is derived from activation differences between explicit-CoT and direct-answer executions.

The primary quantity of interest is:

[
\text{Recovery Ratio}

\frac{
Acc_{\mathrm{Vector}}-Acc_{\mathrm{Direct}}
}{
Acc_{\mathrm{CoT}}-Acc_{\mathrm{Direct}}
}
]

A positive recovery ratio would suggest that some fraction of the CoT performance gain is associated with a reusable latent-state transition rather than requiring the full explicit token-level reasoning trajectory.

A null result is also scientifically meaningful.

⸻

3. Model

Primary model:

Qwen2.5-7B-Instruct

Use the official Hugging Face checkpoint.

Do not substitute a reasoning-specialized model such as DeepSeek-R1 for the initial experiment.

We intentionally want a general instruction-tuned model so that the difference between Direct and explicit CoT can be studied cleanly.

⸻

4. Compute Environment

Server:

* 16 CPU cores
* 30 GB system RAM
* 100 GB disk
* NVIDIA L40S vGPU
* 24 GB allocated VRAM

Use:

* PyTorch
* Hugging Face Transformers
* CUDA
* BF16 if stable

Qwen2.5-7B-Instruct should initially be tested in BF16.

Avoid quantization unless VRAM constraints make it necessary, because quantization introduces an unnecessary confound into activation analysis.

Initial batch size should be 1.

Do not perform model training or backpropagation for the initial experiment.

⸻

5. First Priority: Establish the CoT Gap

Do NOT start by implementing the steering vector.

First determine whether the chosen benchmark actually provides enough headroom for the experiment.

Run the same problems under two controlled prompting conditions.

Direct condition

The model must produce only the final answer.

Example intent:

Solve the problem. Output only the final numerical answer. Do not provide intermediate reasoning.

Explicit-CoT condition

Example intent:

Solve the problem step by step. Then provide the final numerical answer.

Use identical:

* model;
* dataset;
* decoding parameters;
* answer parser;
* evaluation procedure.

Measure:

[
Acc_{\mathrm{Direct}}
]

and

[
Acc_{\mathrm{CoT}}
]

and calculate:

[
\Delta_{\mathrm{CoT}}

Acc_{\mathrm{CoT}}-Acc_{\mathrm{Direct}}
]

This must be done before proceeding.

If the gap is negligible due to benchmark saturation, move to a harder benchmark rather than forcing the steering experiment.

⸻

6. Benchmarks

Start with:

1. GSM8K
2. MATH-500 if GSM8K shows ceiling effects or insufficient Direct-vs-CoT separation.

For the initial smoke test, use a deterministic subset.

Then create separate:

* vector-construction split;
* development split;
* held-out evaluation split.

Never use the held-out evaluation set to select layer or steering strength.

Record exact example IDs and random seeds.

⸻

7. Constructing the CoT Activation Direction

Only proceed after confirming a meaningful Direct-vs-CoT performance gap.

For each vector-construction problem (x_i), obtain comparable representations under:

[
h_{i,l}^{Direct}
]

and

[
h_{i,l}^{CoT}
]

Then define:

[
v_{i,l}

h_{i,l}^{CoT}

h_{i,l}^{Direct}
]

and:

[
v_l^{CoT}

\frac{1}{N}
\sum_i v_{i,l}
]

The exact activation alignment strategy is a major methodological issue.

Do NOT blindly subtract activations at arbitrary token positions.

Direct and CoT sequences differ in:

* prompt wording;
* sequence length;
* token positions;
* generated content.

The implementation must explicitly document what representation is being compared and why it is comparable.

Do not store all hidden states for every token and every layer unless necessary.

Prefer extracting only the required positions/layers.

⸻

8. Activation Intervention

During inference on an unseen test problem, use the Direct-only prompt.

At transformer layer (l):

[
h_l’ = h_l + \alpha v_l^{CoT}
]

The model weights remain completely frozen.

No LoRA.
No fine-tuning.
No gradient update.

The first experiment should test a one-shot intervention at the final input-token position before answer generation.

This corresponds most directly to the hypothesis that CoT induces a useful latent state transition.

Later, compare against intervention at every generation step as an ablation.

⸻

9. Experimental Conditions

At minimum evaluate:

A. Direct

No CoT.
No intervention.

B. Explicit CoT

Full reasoning generation.
No intervention.

C. Direct + Random Vector

Direct answer with a norm-matched random activation perturbation.

D. Direct + CoT Vector

Direct answer with the CoT-derived activation intervention.

Also include when practical:

E. Direct - CoT Vector

[
h_l’ = h_l-\alpha v_l^{CoT}
]

This provides a directional control.

⸻

10. Layer and Alpha Search

Do not assume the optimal layer.

Perform a coarse layer sweep first.

For each candidate layer, test several values such as:

[
\alpha
\in
{-2,-1,-0.5,0,0.25,0.5,1,2}
]

Use the development split for selection.

Do not optimize on the test set.

If a clear region emerges, refine the search locally.

⸻

11. Zero-Token Condition

The most important experimental condition is:

[
\boxed{
\text{Direct prompt}
+
v_{\mathrm{CoT}}
\rightarrow
\text{final answer directly}
}
]

The model should NOT generate an explicit reasoning trace.

This distinguishes the project from work that uses activation steering merely to trigger CoT generation.

However, do not assume that zero-token steering will work.

A likely possibility is:

[
Acc_{\mathrm{Direct}}
\approx
Acc_{\mathrm{Vector}}
<
Acc_{\mathrm{CoT}}
]

because explicit CoT may provide genuine sequential computation that a static vector cannot replace.

This is a valid scientific outcome.

⸻

12. Reasoning-Budget Extension

If zero-token steering gives little or partial improvement, do not immediately discard the hypothesis.

A stronger follow-up experiment is to measure accuracy as a function of reasoning budget:

[
B\in{0,1,2,4,8,16,32,\text{full CoT}}
]

Compare:

[
Acc_{\mathrm{normal}}(B)
]

against:

[
Acc_{\mathrm{steered}}(B)
]

The broader question then becomes:

Can activation steering reduce the amount of sequential reasoning computation required to achieve a given accuracy?

This gives a compute-performance curve rather than a single binary result.

⸻

13. Metrics

Record at least:

* exact-match accuracy;
* generated tokens per example;
* intermediate reasoning tokens;
* latency per example;
* total evaluation time;
* layer;
* alpha;
* vector norm;
* number of examples used to construct the vector.

Primary quantities:

[
\Delta_{\mathrm{CoT}}

Acc_{\mathrm{CoT}}-Acc_{\mathrm{Direct}}
]

[
\Delta_{\mathrm{Vector}}

Acc_{\mathrm{Vector}}-Acc_{\mathrm{Direct}}
]

[
RecoveryRatio

\frac{\Delta_{\mathrm{Vector}}}
{\Delta_{\mathrm{CoT}}}
]

Also retain per-example predictions rather than only aggregate metrics.

⸻

14. Scientific Controls

At minimum:

Random-vector control

Use a random vector with norm matched to (v_{\mathrm{CoT}}).

Negative-direction control

[
-v_{\mathrm{CoT}}
]

Alpha = 0

Must reproduce the Direct baseline.

Shuffled-pair vector

If practical, construct:

[
h^{CoT}i-h^{Direct}{j},
\qquad i\neq j
]

to test whether paired structure matters.

⸻

15. Important Interpretation

Do not overclaim what an activation vector represents.

A mean difference:

[
E[h_{\mathrm{CoT}}-h_{\mathrm{Direct}}]
]

is not automatically a causal “reasoning vector.”

It may contain:

* reasoning-related information;
* verbosity;
* formatting;
* prompt differences;
* answer preparation;
* sequence-position effects.

Only intervention experiments can establish whether the direction causally improves reasoning performance.

⸻

16. Relevant Prior-Work Boundary

The general idea of extracting CoT-related activation directions and using activation steering is not itself novel.

Related lines include:

* latent CoT vectors;
* activation steering / representation engineering;
* latent feature interventions for triggering CoT;
* activation patching from CoT into direct-answer runs;
* implicit/continuous CoT;
* CoT compression.

Therefore, do NOT frame the project as:

“We discovered that CoT has an activation direction.”

The intended research question is narrower:

Can a reusable CoT-derived activation intervention recover part of the performance benefit of explicit CoT without performing the corresponding explicit sequential reasoning-token generation?

The distinction between triggering reasoning text and recovering reasoning performance without generating that text is essential.

⸻

17. Implementation Priorities

Order of work:

Phase 1 — Baselines

1. Load Qwen2.5-7B-Instruct in BF16.
2. Verify CUDA execution.
3. Run a few GSM8K examples.
4. Implement robust answer extraction.
5. Run Direct vs Explicit-CoT.
6. Measure the CoT accuracy gap and token counts.

Do not proceed until these results are reliable.

Phase 2 — Activation extraction

1. Identify residual-stream hook locations.
2. Extract activation from one layer.
3. Confirm tensor shape and semantics.
4. Confirm hooks do not alter baseline generation.

Phase 3 — Intervention

1. Add a synthetic vector.
2. Confirm the intervention changes the intended hidden state.
3. Confirm generation remains stable.
4. Verify alpha=0 exactly reproduces baseline behavior.

Phase 4 — Tiny CoT-vector experiment

Use approximately:

* 20–50 examples for vector construction;
* 20–50 separate examples for evaluation.

Test one or a few layers.

The goal is only to detect whether any signal exists.

Phase 5 — Proper MVP

If a signal exists:

* increase vector-construction data;
* establish train/dev/test separation;
* sweep layers;
* sweep alpha;
* add controls;
* run held-out evaluation;
* move to MATH-500 if appropriate.

⸻

18. Engineering Rules

Prioritize:

1. correctness;
2. reproducibility;
3. scientific interpretability;
4. memory efficiency;
5. simplicity.

Avoid premature abstraction.

Do not build a large framework before the basic causal intervention works.

Save all experiment configurations and results.

Prefer scripts/config files over manual notebook-only experimentation so experiments can be reproduced on another GPU server later.

⸻

19. Immediate Task

The immediate task is NOT to implement the full project.

First:

1. inspect the current repository/environment;
2. verify Qwen2.5-7B-Instruct loads correctly on the L40S 24 GB;
3. verify GPU memory usage;
4. implement a reproducible GSM8K evaluation pipeline;
5. measure Direct-only vs Explicit-CoT accuracy and generated-token counts on a small subset;
6. report the results before moving to activation-vector experiments.

The first decision criterion is whether:

[
Acc_{\mathrm{CoT}}-Acc_{\mathrm{Direct}}
]

is sufficiently large to make the activation-recovery experiment meaningful.