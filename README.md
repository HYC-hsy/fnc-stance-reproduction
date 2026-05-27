# FNC-1 Stance Detection Reproduction

This repository contains a course project reproduction pipeline for the Fake News Challenge Stage 1 (FNC-1) stance detection task.

The task is not direct fake/real news classification. Given a news headline and an article body, the goal is to predict the body's stance toward the headline as `agree`, `disagree`, `discuss`, or `unrelated`.

The repository now contains:

- Stage 1 data preparation and traditional baselines
- Stage 2 UCL top-3 reproduction
- official FNC scoring for dev and competition evaluation

## Environment

Recommended conda environment:

```bash
conda create -n fnc python=3.10 -y
conda activate fnc
pip install -r requirements.txt
```

If you use this repository on the same server setup as the current workspace, the `fnc` environment already contains the required packages.

## Data Preparation

The raw FNC-1 data and third-party reference repositories are not committed to this repository. Place the official FNC-1 files under `refs/fnc-1/` before running the full pipeline.

The Stage 1 code uses the official FNC-1 files from:

- `refs/fnc-1/train_stances.csv`
- `refs/fnc-1/train_bodies.csv`
- `refs/fnc-1/competition_test_stances.csv`
- `refs/fnc-1/competition_test_bodies.csv`

Raw data symlinks are exposed under:

- `data/raw/fnc-1/`

Prepare merged train pairs:

```bash
python scripts/00_prepare_data.py
```

Prepare the official competition test pairs without using them for tuning:

```bash
python scripts/prepare_competition_test.py
```

## Run Stage 1

Run the full Stage 1 baseline pipeline:

```bash
bash scripts/run_all_stage1.sh
```

This executes:

```bash
python scripts/00_prepare_data.py
python scripts/01_make_split.py
python scripts/02_run_majority.py
python scripts/03_run_tfidf_logreg.py
python scripts/04_run_tfidf_svm.py
```

You can also run each stage separately:

```bash
python scripts/01_make_split.py
python scripts/02_run_majority.py
python scripts/03_run_tfidf_logreg.py
python scripts/04_run_tfidf_svm.py
```

Current Stage 1 baselines:

- Majority: all unrelated
- TF-IDF + Logistic Regression
- TF-IDF + Logistic Regression + class weight
- TF-IDF + Logistic Regression (tuned)
- TF-IDF + Linear SVM
- TF-IDF + Linear SVM + class weight

## Run Stage 2

### UCL dev reproduction

Run the UCL-style MLP on the leakage-free `train/dev` split:

```bash
python scripts/05_run_ucl_mlp.py
```

This uses:

- headline TF vector
- body TF vector
- headline-body TF-IDF cosine similarity
- one-hidden-layer MLP

The default dev setting is the formal clean setting:

- UCL custom stopwords
- normalized TF via `TfidfTransformer(use_idf=False)`
- `train-only` TF-IDF vocabulary
- one-hidden-layer MLP with modern reproducible training

### UCL feature probes

Run the targeted ablation/probe analysis:

```bash
python scripts/05b_probe_ucl_features.py
```

This produces:

- `results/logs/ucl_feature_probe.json`
- `results/ucl_feature_probe_analysis.md`

The probe compares:

- `with cosine` vs `without cosine`
- `UCL features + Linear classifier` vs `UCL features + MLP`
- `train-only TF-IDF vocab` vs `train+eval TF-IDF vocab`

### UCL official competition evaluation

Run the official competition test evaluation under the formal setting:

```bash
python scripts/05c_run_ucl_competition_eval.py
```

Run the code-aligned variant that lets the TF-IDF vocabulary see competition-side text:

```bash
python scripts/05c_run_ucl_competition_eval.py --use-test-in-tfidf-vocab
```

Additional code-aligned verification settings are also supported:

```bash
python scripts/05c_run_ucl_competition_eval.py \
  --use-test-in-tfidf-vocab \
  --l2-mode ucl_broadcast
```

```bash
python scripts/05c_run_ucl_competition_eval.py \
  --use-test-in-tfidf-vocab \
  --disable-output-layer-dropout \
  --l2-mode ucl_broadcast
```

## Outputs

Key outputs are written to:

- `data/processed/train_pairs.csv`
- `data/processed/train_split.csv`
- `data/processed/dev_split.csv`
- `results/data_summary.md`
- `results/split_summary.json`
- `results/baseline_results.csv`
- `results/predictions/`
- `results/confusion_matrices/`
- `results/logs/`

## Result Table Interpretation

The main dev result file is:

- `results/baseline_results.csv`

The main official competition result file is:

- `results/competition_test_results.csv`

Column meanings:

- `official_score`: raw FNC-1 official score on the evaluated split
- `max_score`: maximum possible score on that split
- `relative_score`: `official_score / max_score * 100`
- `accuracy`: standard classification accuracy
- `macro_f1`: class-balanced F1 average
- `weighted_f1`: support-weighted F1 average
- `agree_f1`, `disagree_f1`, `discuss_f1`, `unrelated_f1`: per-class F1

Because FNC-1 is highly imbalanced, `accuracy` alone is misleading. For model comparison, prioritize:

- `official_score`
- `relative_score`
- `macro_f1`
- per-class F1

## Current UCL Status

### Dev result

The current UCL-style MLP dev result is:

- `official_score = 4153.00`
- `relative_score = 91.3802`
- `accuracy = 0.9480`
- `macro_f1 = 0.8179`

This clearly outperforms the strongest Stage 1 baseline on the leakage-free dev split.

### Official competition results

Keep two result layers separate:

1. Formal setting result
   - `UCL-style MLP reproduction`
   - official score: `8893.25`

2. Best aligned result
   - `UCL-style MLP reproduction (code-aligned TF-IDF vocab) (no output dropout) (ucl_broadcast)`
   - official score: `9487.75`

The public UCL score is:

- `9521.50`

So the current best aligned reproduction is short by:

- `33.75`

Interpretation:

- The formal setting result reflects the clean modern experimental setup.
- The best aligned result reflects the closest approximation to the original released code behavior.
- This means the method reproduction is complete, and the result reproduction is now very close to the public UCL submission.

## Official Competition Test Interface

Do not use the official competition test set for repeated tuning.

When you want a later-stage final evaluation, use:

```bash
python scripts/evaluate_competition_predictions.py \
  --predictions path/to/predictions.csv \
  --gold refs/fnc-1/competition_test_stances.csv \
  --out results/logs/competition_eval.json
```

The prediction file must have the official format:

```text
Headline,Body ID,Stance
```

## Analysis Documents

- `results/ucl_method_notes.md`
- `results/ucl_feature_probe_analysis.md`
- `results/ucl_reproduction_analysis.md`

These files summarize:

- why UCL works
- what the probe experiments showed
- how close the official reproduction is to the public UCL score
