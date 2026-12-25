# EXP-01 / EXP-07 metrics

Run from the repository root: `uv run python -m scripts.revision.revision_metrics`.
Scores call `compute_scoreA` / `compute_scoreB` / `compute_f1` from
`scripts/official_mami_evaluation.py`, cross-checked with sklearn and
`models/vlm/metrics_multilabel.py` (tolerance 1e-6).

- `metrics.json`: every row, split, task and seed, with file lists and input sha256.
- `table_task_a.tex`, `table_task_b.tex`: LaTeX rows (mean±SD over seeds where n>1).
- `stats.json`: bootstrap CIs, paired tests, all-negative baseline, thresholds, drops.

Caveats: all ML rows (provided, PaddleOCR, combined) and all VLM/CLIP runs are scored
per sample with the official scorer (zero summary-only fallbacks).
LLaVA zero-shot validation exists only in conflated test+validation files (rejected).
All-negative Exact Match: test 50.0%, validation 52.3%. Thresholds: Calibrated taus were never
applied: 13/17 ML rows equal the tau=0.50 column of the calibration CSV, none equal only the
calibrated column; the rest (Bagging Classifier, Extra Trees, Random Forest, SVM-RBF) match neither
(SVC predict() uses the margin, not predict_proba >= 0.50; the tree ensembles differ by fit).

## Previously reported value -> corrected value

| Task | Row | Changes (old -> new) |
| --- | --- | --- |
| B | LightGBM | test_score_b 0.6945 -> 0.6944 |
| A3 | LightGBM | provided test_score_b 0.6945 -> 0.6944 |
| prose | trained models validation 84%-89% F1 | 84%-89% -> 63.9-88.8 Score A (27 trained rows) |
| prose | trained models test 68%-76% F1 | 68%-76% -> 59.2-76.9 Score A (27 trained rows) |
| prose | zero-shot models (Gemini, zero-shot Qwen) suffer no drop | no drop -> small: Gemini 3.1 Flash Lite +0.6, Qwen2-VL-7B (Zero-Shot) +0.1, Qwen2-VL-2B (Zero-Shot) +1.4; but LLaVA-1.5-7B (Zero-Shot) +10.9, CLIP ViT-L-14 (Zero-Shot) +13.5, CLIP ViT-B-32 (Zero-Shot) +14.9, VisualBERT (Zero-Shot) +10.7 |
| prose | Qwen2-VL-7B QLoRA and SVM-RBF beat SRCB (0.7310) on Task B | 0.7428 and 0.7321 vs. 0.7310 -> Qwen2-VL-7B QLoRA 0.7380±0.0124 (n=5, 4/5 seeds above 0.7310); SVM-RBF 0.7321 unchanged |
