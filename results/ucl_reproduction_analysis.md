# UCL Reproduction Analysis

This document summarizes the current Stage 2 reproduction status of the UCL Machine Reading top-3 system for FNC-1.

The purpose is to make the reproduction claim auditable:

1. what was reproduced
2. what the local dev results are
3. what the official competition results are
4. how close the reproduction is to the public UCL submission
5. which implementation details mattered

---

## 1. Reproduced method

The reproduced UCL-style system uses:

1. headline TF vector
2. body TF vector
3. headline-body TF-IDF cosine similarity
4. one-hidden-layer MLP

The reproduction is implemented in modern code, but the feature structure is aligned with the published UCL repository.

The current implementation also preserves several code-level switches for alignment experiments:

- whether the TF-IDF vocabulary can see evaluation-side text
- whether to keep output-layer dropout
- whether to use standard L2 or a code-aligned broadcast-style L2 term

---

## 2. Local dev result

The formal dev result is:

- model: `UCL-style MLP reproduction`
- official score: `4153.00`
- relative score: `91.3802`
- accuracy: `0.9480`
- macro-F1: `0.8179`

This strongly outperforms the strongest Stage 1 baseline:

- Stage 1 best dev official score: `2801.25`
- Stage 1 best dev macro-F1: `0.4843`

Therefore, the reproduced UCL-style method is not only structurally different from the Stage 1 baselines, but also substantially stronger in local evaluation.

---

## 3. Probe findings

The targeted probe analysis is documented in:

- `results/ucl_feature_probe_analysis.md`

The main conclusions are:

1. cosine similarity is crucial for linear models
2. cosine still helps MLP, but much less dramatically
3. separate headline/body TF representations are already very strong when combined with an MLP
4. TF-IDF vocabulary scope materially changes cosine values

This means the strength of the UCL method does not come only from one explicit similarity feature.

Instead, it comes from the combination of:

- structure-preserving headline/body representation
- explicit relatedness signal
- nonlinear interaction learning

---

## 4. Official competition results

### 4.1 Formal setting result

This is the clean modern evaluation setting:

- `use_test_in_tfidf_vocab=False`

Result:

- official score: `8893.25`
- relative score: `76.3287`
- accuracy: `0.8461`
- macro-F1: `0.5410`

This already substantially outperforms the Stage 1 competition baselines.

### 4.2 Code-aligned result

Allowing the TF-IDF vocabulary to see competition-side text gives:

- official score: `9286.00`
- relative score: `79.6996`
- accuracy: `0.8647`
- macro-F1: `0.5704`

This verifies that TF-IDF vocabulary scope is a genuine reproduction factor.

### 4.3 Best aligned result

The strongest aligned setting currently found is:

- `use_test_in_tfidf_vocab=True`
- `output_layer_dropout=False`
- `l2_mode=ucl_broadcast`

Result:

- official score: `9487.75`
- relative score: `81.4312`
- accuracy: `0.8862`
- macro-F1: `0.5941`

This is the closest current approximation to the public UCL submission.

---

## 5. Comparison against the public UCL result

Public UCL score:

- official score: `9521.50`

Current best aligned reproduction:

- official score: `9487.75`

Gap:

- `9521.50 - 9487.75 = 33.75`

This is a very small residual gap.

Therefore, the current reproduction status is best described as:

> High-fidelity method reproduction with very near result-level alignment to the public UCL submission.

To remain precise, we still avoid claiming perfect result reproduction, because a non-zero gap remains and we did not literally re-run the original TensorFlow 0.12 checkpoint workflow.

---

## 6. Which implementation details mattered most

The evidence collected so far suggests that the following factors were important:

### 6.1 TF-IDF vocabulary scope

Moving from:

- `train-only TF-IDF vocab`

to:

- `train + competition test TF-IDF vocab`

improved the official score from:

- `8893.25`

to:

- `9286.00`

This reduced the public-score gap from:

- `628.25`

to:

- `235.50`

### 6.2 L2 broadcast-style behavior

Switching from:

- `l2_mode=standard`

to:

- `l2_mode=ucl_broadcast`

under the code-aligned setting pushed the score up to:

- `9481.75`

This indicates that the original TensorFlow loss behavior likely matters in practice.

### 6.3 Output-layer dropout interaction

Disabling output-layer dropout alone did not help, but in combination with `ucl_broadcast` it produced the best result:

- `9487.75`

This suggests that the effects are not independent and that small training-dynamics differences matter once the reproduction is already very close.

---

## 7. What should be reported

For clean reporting, keep two result layers:

### Formal setting

Use this when describing the modern clean reproduction pipeline:

- official score: `8893.25`

### Best aligned result

Use this when describing the closest approximation to the published UCL behavior:

- official score: `9487.75`

Both should be reported.

Do not collapse them into a single number without explanation.

The formal setting reflects the clean modern experimental setup.
The best aligned result reflects the closest code-level reproduction of the original released system.

---

## 8. Final judgment

The current Stage 2 status is:

1. the UCL method structure has been reproduced
2. the reproduced method strongly outperforms Stage 1 baselines on dev and competition test
3. several critical implementation details have been identified and validated
4. the best aligned official score is within `33.75` points of the public UCL score

Therefore, the most accurate current conclusion is:

> The method reproduction is complete, and the result reproduction is very close to the public UCL submission, with only a small residual gap remaining.
