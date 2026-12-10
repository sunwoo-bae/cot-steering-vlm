# Analysis plan — fixed 2026-12-04 21:00 KST, before any Exp A result or any held-out result

## Fixed setting
- Steering cell: layer 18, alpha = 0.5, one-shot plain add at the last prompt token of the Direct prompt.
  Chosen on Text Only dev [0:50] only.
- Vectors: construction problems [200:250], run 1204_1010_mv_vectors_rel.
- Held-out: problems [100:200] x 4 versions, never used for vector construction or for choosing the setting.

## Primary test (held-out, run once)
For each image version m in {Text Dominant, Vision Dominant, Vision Only}:
- d_m = mean over held-out problems of [correct(own vector_m) − correct(Text Only vector)],
  paired by problem.
- 95% CI: paired bootstrap over problems, 10,000 resamples, seed 0, percentile interval.
- Claim "own vector beats Text Only vector on m" only if the CI excludes 0 and d_m > 0. Same rule for
  "Text Only vector beats own vector" (d_m < 0). Otherwise report "no detectable difference".
- No pooling across versions, no other metric, no other layer or alpha substituted after seeing results.
  Three versions are tested; report all three, whatever their outcome.

## Secondary (held-out, same paired-bootstrap CI, descriptive)
- Each steered condition vs Direct and vs norm-matched random, per version.
- Recovery Ratio per version = (Acc_vec − Acc_Direct) / (Acc_CoT − Acc_Direct). Reported only when
  Acc_CoT − Acc_Direct ≥ 0.05, because a near-zero denominator makes the ratio meaningless.
- Generated tokens: steered vs CoT (mean; paired over problems where both reasoned).

## Diagnostic (dev only, not a claim)
- alpha = 1 at L18: own vs Text Only vector on image versions. A dev gap present at alpha = 0.5 and
  gone at alpha = 1 is read as threshold crossing (trigger rate), not direction.
- Dev numbers are exploratory. Text Only dev at L18 alpha=0.5 is the selection cell itself and is
  optimistically biased.

## Script
`scripts/analyze_mv_steer.py` (written before the results; run unchanged on held-out).
