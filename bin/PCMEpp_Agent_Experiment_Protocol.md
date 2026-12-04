# PCME++ Simplified Experimentation Protocol (Agent Implementation Spec)

## Objective
Implement a **simplified, clearly labeled PCME++-inspired** image–text retrieval system and produce two seminar-ready experiments: (E1) retrieval robustness under caption shortening, and (E2) predicted uncertainty versus caption specificity. **Do not claim full PCME++ reproduction.** Prioritize reproducibility and meaningful comparisons over benchmark-scale training.

## Dataset and split
- Use Flickr30k with image IDs and five captions per image, subject to dataset access/license. Prefer an established disjoint train/validation/test split; sample **5,000 train / 500 validation / 1,000 test images** within those partitions, using seed 42. If inaccessible, document a publicly accessible substitute with multiple captions per image.
- Never split captions from the same image across partitions. Cache dataset manifest with IDs, captions, split and seed.
- For E1, create shortened captions **only for the test set**, using a reproducible rule or a fixed, manually verified annotation file; retain original caption–image IDs. Aim for at least 500 shortened captions; record editing rules and examples. Note that shorter captions may match multiple images not labeled relevant.

## Architecture and controlled baselines
- Backbone: frozen `openai/clip-vit-base-patch32` (or explicitly recorded equivalent), preprocess with its matching processor, cache normalized image/text feature vectors. Do not train backbone.
- **A — deterministic control:** same frozen features and trainable lightweight image/text projection heads producing vectors `mu_i`, `mu_t`; pairwise binary cross-entropy (BCE) with learned score `s = b - a * ||mu_i - mu_t||²`, with `a = softplus(raw_a)`.
- **B — probabilistic:** identical mean heads plus separate trainable diagonal variance heads (`var = softplus(raw_var) + 1e-6`). Use closed-form sampled squared distance (CSD): `d = ||mu_i - mu_t||² + sum(var_i + var_t)` and score `s = b - a*d`. Train with the same pairwise BCE, plus a **documented variance regularizer inspired by the paper**. Confirm the precise paper objective from the official source before implementing any claimed PCME++ loss; if deviating, explicitly name the modification. Avoid describing generic variance penalties as the original VIB without verifying its exact formulation.
- Train on positive image–caption pairs and sampled nonmatching pairs (e.g., in-batch negatives); account for multiple captions per image: **all captions of the same image are positive**, never negatives. Use identical negative sampling and optimizer settings for A/B. Initialize heads consistently; use three seeds (42, 43, 44) if budget allows.
- Critical caveat: with pairwise score `b-a*d`, the additive variance term can be absorbed into score bias if variances are constant; the model may learn variance collapse or noninformative uncertainty. Monitor variance distribution, gradient norms, and calibration; do **not** assume Gaussian heads guarantee useful uncertainty.

## Implementation phases
1. **Setup:** record Python/PyTorch/Transformers versions, GPU model, seeds, and data provenance. Create a Kaggle-compatible `requirements.txt`, configuration, and one-command runner.
2. **Features:** extract/cache CLIP embeddings once; verify image-caption alignment and shape, no NaNs, and split isolation.
3. **Numerical test:** verify CSD against Monte Carlo mean of squared Euclidean distances for randomly sampled diagonal Gaussians (tolerance stated; e.g., relative error <2% with sufficiently many samples). Unit-test score matrix shape and positive/negative labels.
4. **Train:** A and B with matched budget; tune learning rate/regularizer only on validation, not test. Save checkpoints, configs, and per-epoch loss/Recall@1. Early stop by validation text-to-image Recall@1. If B collapses, report failure; do not silently alter its objective.
5. **Evaluate:** run E1 and E2 using held-out test images, freeze model selection, export figures and tables.

## E1 — Retrieval and robustness to incomplete captions (primary)
- Evaluate **text-to-image** Recall@1, @5, @10 on original and shortened test captions using the same fixed 1,000-image gallery. Also report **image-to-text** Recall@1, @5, @10 on original captions (with all five captions per image as positives) as a secondary sanity check.
- Compare A vs B using absolute scores and **drop in Recall@K** from original to shortened captions. Include raw frozen CLIP cosine retrieval as an informative external reference, but distinguish it from the capacity-matched A/B comparison.
- Save per-query ranks and top-5 image IDs. Prepare 3–5 **real** side-by-side qualitative cases with query, correct image, top retrievals from both models, and explicit correctness labels. Do not cherry-pick without disclosing selection criteria; include at least one failure case.
- Caveat: original Flickr30k relevance labels may undercount valid matches after shortening. Manually inspect a small random sample (e.g., 50 queries) for alternative valid matches and report this limitation.

## E2 — Does uncertainty track caption specificity? (exploratory)
- For 100–200 held-out image-caption examples, prepare **three faithful descriptions** (high / medium / low specificity), preferably by controlled removal of attributes; manually verify a subset. Keep triplets and image IDs in a versioned CSV.
- Extract B's text variances and compute `U(text) = mean_j var_text,j` for each description. Report per-level mean/median, paired differences, and fraction of triplets satisfying `U_high < U_medium < U_low`. Plot paired trajectories or boxplots; include representative examples and counterexamples.
- Treat this as a **diagnostic hypothesis**, not a property guaranteed by PCME++. Predicted variance is not a calibrated probability of error. If all variances are nearly constant, explicitly report the result.

## Metrics, reproducibility and acceptance
- Primary: text-to-image Recall@1 and change under shortening. Secondary: Recall@5/10, image-to-text recall, variance statistics, and runtime.
- Repeat across 3 seeds if feasible; show mean ± standard deviation. If one seed only, label findings preliminary. Record hardware, training duration, peak memory, dataset sizes, hyperparameters, and random seeds.
- Required deliverables: `README.md` (run instructions + limitations), `requirements.txt`, `configs/`, `src/` or notebook, `tests/test_csd.py`, cached feature manifest, metrics CSV/JSON, saved checkpoints, `figures/e1_recall.png`, `figures/e1_examples.png`, `figures/e2_uncertainty.png`, and a short findings report with observed outcomes (never invented numbers).
- **Minimum successful run:** reproducible data loading; CSD numerical test passes; both A/B train and evaluate without NaNs; E1 original vs shortened comparison and E2 specificity plot generated from actual test outputs. Better performance or monotonic uncertainty is **not** required for success.

## Suggested project CLI
```bash
python -m src.prepare_data --config configs/experiment.yaml
python -m src.extract_features --config configs/experiment.yaml
pytest -q tests/test_csd.py
python -m src.train --model deterministic --config configs/experiment.yaml
python -m src.train --model probabilistic --config configs/experiment.yaml
python -m src.evaluate --config configs/experiment.yaml
python -m src.make_figures --config configs/experiment.yaml
```
Commands are a **target interface to implement**, not pre-existing scripts.

## Resource strategy
Start with 1,000 train / 200 validation / 200 test images for pipeline debugging; scale to target only after tests pass. Cached frozen CLIP features make head training inexpensive. Kaggle T4/P100 is helpful for feature extraction; verify available quota and GPU memory at runtime. Avoid costly end-to-end CLIP fine-tuning.

## Agent instructions
Implement the above with explicit assumptions, deterministic configs, clear errors, and no hidden downloads requiring credentials. Inspect the original paper and official code before labeling any loss term as an exact PCME++ reproduction. Preserve test-set isolation. Never fabricate results or presentation figures. Report deviations and unresolved methodological questions in the README.
