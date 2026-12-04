# PCME++: Simplified Reimplementation and Experimentation Protocol

**Project type:** Information Retrieval seminar, small-scale controlled experimental study  
**Reference:** Sanghyuk Chun, *Improved Probabilistic Image-Text Representations*, ICLR 2024.  
**Scope:** Reimplement the core idea; **do not claim to reproduce the published benchmark**.  
**Primary compute:** Kaggle GPU if available; CPU is sufficient for analysis of cached embeddings and small tests.

## 1. Research objective

Investigate whether a **Gaussian image–text representation**, trained with PCME++'s **closed-form sampled distance (CSD)** and **pairwise BCE objective**, improves small-scale image–text retrieval and produces meaningful uncertainty estimates relative to a deterministic counterpart. Separately measure the computational benefit of analytic matching over Monte Carlo approximation.

The main experimental unit is a **frozen pretrained CLIP encoder plus trainable lightweight heads**, not the full PCME++ architecture. This keeps compute low while retaining the paper's key mathematical mechanism.

## 2. Research questions and hypotheses

| ID | Research question | Hypothesis / measurable outcome |
|---|---|---|
| RQ1 | Does CSD-based probabilistic matching improve retrieval? | Probabilistic model improves Recall@K over an equally trained deterministic head; improvement is **not assumed**. |
| RQ2 | Does learned variance reflect ambiguous matching? | Higher uncertainty associates with lower retrieval success or higher ambiguity, measured on a labeled/controlled subset. |
| RQ3 | Is closed-form CSD computationally more efficient than Monte Carlo expected squared distance? | Analytic distance achieves near-zero estimation error relative to the expectation and lower runtime, especially as samples increase. |
| RQ4 (optional) | Does pseudo-positive supervision help with missing annotations? | Pseudo-positives may improve performance on held-out valid relationships but could introduce incorrect matches. |
| RQ5 (optional) | How robust are models to corrupted image–caption supervision? | Compare degradation at fixed corruption levels, without assuming the probabilistic model will win. |

## 3. Data and split design

**Preferred dataset:** a reproducible subset of MS-COCO 2014 captions with original image IDs and all five captions per selected image. Suggested starting size: **5,000 distinct training images**, **1,000 validation images**, **1,000 test images**, with up to five captions per image. If download/storage is limiting, start with 2,000 / 500 / 500 images. These are *proposed project subsets*, not the paper's official benchmark protocol.

- Partition **by image ID before extracting features**; never place different captions of the same image in separate splits.
- Use all available captions per image, so multiple positives are known during training and evaluation.
- Use a fixed random seed and record image IDs for reproducibility.
- Prefer a Kaggle-hosted or pre-staged dataset snapshot; do not depend on notebook internet access.
- If evaluating semantic ambiguity beyond original COCO annotations, manually annotate a small set of extra plausible image–caption matches (e.g., 100 queries × 10 pooled candidates) using a documented rubric. Otherwise label the result *annotation-based retrieval*, not semantic recall.

**Leakage precaution:** do not select the test set or manually relabel test candidates based on model predictions without a predefined pooling/annotation protocol.

## 4. Architecture and implementation

### 4.1 Frozen feature extraction

Use `open_clip_torch` or an equivalent CLIP ViT-B/32 implementation. Extract and cache image and text embeddings once in batches under `torch.no_grad()`. Record model identifier, preprocessing, tokenizer, feature dimensionality, and whether features are L2-normalized. Keep the exact same cached features for every baseline.

### 4.2 Lightweight trainable heads

Given frozen CLIP feature $h_v,h_t\in\mathbb R^{D_0}$, train modality-specific projection heads:

$$\mu_v=f_{\mu,v}(h_v),\quad \mu_t=f_{\mu,t}(h_t),$$
$$\log\sigma_v^2=f_{\sigma,v}(h_v),\quad \log\sigma_t^2=f_{\sigma,t}(h_t).$$

Start with a linear layer per head, embedding dimension **128 or 256**, and stable variance parameterization (`softplus` plus epsilon, or clamped log-variance followed by `exp`). Initialize mean heads sensibly and variance heads to moderate, nonzero variance. Use the same mean-head architecture for deterministic and probabilistic models.

### 4.3 Matching scores

For each image $i$ and caption $j$:

$$D_{ij}=\|\mu_{v,i}-\mu_{t,j}\|_2^2+\sum_d(\sigma_{v,i,d}^2+\sigma_{t,j,d}^2).$$

Compute the $B_v\times B_t$ matrix with vectorized operations. Define logits $L_{ij}=-aD_{ij}+b$, constraining $a>0$ (e.g., via softplus) for a monotonic distance-to-match mapping. Optimize BCE with the binary relevance matrix; include **all known positive captions for each image**, not just diagonal pairs. Use balanced pair weights or controlled negative subsampling if the much larger number of negatives overwhelms the positives; apply the **same treatment to all comparable models**.

### 4.4 Regularization

Implement the diagonal Gaussian KL-to-standard-normal VIB term. Tune its coefficient on validation data (e.g., $0$, $10^{-5}$, $10^{-4}$, $10^{-3}$), and inspect whether variance collapses or grows without bound. The original paper uses $10^{-4}$ in its own setting; it is a starting point, not a guaranteed optimum here.

### 4.5 Pseudo-positives (optional)

For each known positive pair, mark candidate captions whose predicted CSD is no larger than that positive's distance. Add a weighted pseudo-positive BCE term (starting weight 0.1). **Detach** pseudo-label decisions from gradient flow. Track pseudo-positive counts and, where possible, estimate their precision against known or manually verified positives. Consider enabling this only after a short warm-up if early predictions are unstable; this is an explicit project adaptation, not a claim about the original training schedule.

## 5. Baselines and ablations

| Code | System | Purpose |
|---|---|---|
| B0 | Frozen CLIP cosine similarity, no training | Strong off-the-shelf reference |
| B1 | Frozen CLIP + trained deterministic mean heads, contrastive InfoNCE | Conventional learned retrieval baseline |
| B2 | Same trained deterministic heads + pairwise BCE on squared mean distance | **Primary matched-loss control** |
| P1 | Gaussian mean/variance heads + CSD + pairwise BCE + VIB | **Core simplified PCME++** |
| P2 (optional) | P1 + pseudo-positive supervision | Isolate false-negative mitigation |
| P3 (optional) | P2 + image Mixup/CutMix and soft labels | More complete but higher-effort extension |

**Critical control:** B2 versus P1 isolates the addition of probabilistic variance more fairly than B0 versus P1. B1 tests whether changing the loss function alone explains an improvement. If P1 does not outperform B2, report that outcome rather than changing the claim.

**Important caveat:** With a fixed query, its variance contribution is constant over candidates in CSD, so rankings can be driven by the candidate variances and means. Do not claim that query variance necessarily changes the candidate ordering; investigate its effect on calibrated matching logits and training separately.

## 6. Experimental stages

### Stage A — Correctness and numerical tests (mandatory)

1. Unit-test CSD on random diagonal Gaussians against the Monte Carlo average of squared distances.
2. Check gradients are finite, variance strictly positive, and the loss decreases on a tiny overfitting batch.
3. Check that a matching caption is scored closer than a deliberately unrelated caption after a short training run.
4. Verify that the retrieval evaluator correctly treats all captions of the same image as positives.

**Acceptance:** numerical discrepancy between analytic CSD and high-sample Monte Carlo should be consistent with sampling error; no NaNs; toy training converges.

### Stage B — Main retrieval experiment (mandatory)

Train B0/B1/B2/P1 on the same training split and evaluate I2T and T2I on the held-out test split. Use **three random seeds** for trained models if feasible. Select hyperparameters using validation performance only.

**Primary metrics:** Recall@1, Recall@5, Recall@10, reported separately for both directions.  
**Secondary:** mean reciprocal rank (MRR), median rank, and inference time.  
**Report:** mean ± standard deviation across seeds, dataset sizes, and number of gallery items. Do not compare your small-subset Recall@K numerically against the paper's full COCO benchmark.

### Stage C — Uncertainty analysis (mandatory)

Compute $u(x)=\sum_d\sigma_d^2$ for each image and caption. Analyze:

- Uncertainty quantiles versus per-query Recall@1 or rank of the first relevant result.
- Spearman correlation between uncertainty and retrieval success/error.
- Qualitative examples of low- and high-uncertainty inputs with top-5 retrievals.
- If independently annotated: uncertainty versus the number or disagreement of valid candidate matches.

**Interpretation rule:** correlation does not prove calibration or causality. Some uncertain samples may reflect poor feature quality rather than semantic ambiguity.

### Stage D — Runtime comparison (mandatory)

Compare analytic CSD against a Monte Carlo estimator of the **same expected squared distance** with $S\in\{2,4,8,16,32\}$ samples per Gaussian. Measure wall-clock latency after warm-up, peak GPU memory if possible, and approximation error versus analytic CSD. Synchronize CUDA around timed regions. Repeat measurements and report medians. Explicitly label this as a **controlled numerical benchmark**, not an exact runtime reproduction of original PCME's different matching-probability computation.

### Stage E — Noisy supervision (optional)

At corruption rates **0%, 10%, 20%, 30%**, replace the caption associated with a selected training pair by a caption from another image, while retaining its positive label. Corrupt **training only**; validate and test on clean data. Document whether original multi-caption positives remain available, and avoid accidentally introducing a known positive as a “corrupted” pair. Compare B2/P1/P2 with identical corruption draws and seeds.

A separate *missing-positive* experiment may be more directly aligned with the paper's false-negative motivation: hide some known image–caption positive relationships **from training labels** while preserving their relevance for evaluation. Keep these two noise mechanisms distinct; they test different problems.

## 7. Training configuration (starting points, not paper settings)

| Parameter | Suggested initial value |
|---|---|
| CLIP backbone | ViT-B/32, frozen |
| Head dimension | 128 (try 256) |
| Batch construction | 32–64 images with one or more associated captions; maintain a correct many-to-many label matrix |
| Optimizer | AdamW |
| Head learning rate | $10^{-3}$; tune $10^{-4}$–$10^{-3}$ |
| Epochs | 10–20, with early stopping |
| VIB coefficient | $10^{-4}$ initial; validation ablation |
| PP weight | 0.1 if PP is enabled |
| Seeds | 3 for final comparisons |
| Precision | FP32 heads initially; mixed precision optional for feature extraction |

A practical first run should use **2,000 training images and 3 epochs** simply to validate the pipeline. Scale only after correctness checks pass. These settings are exploratory and may require adjustments for convergence.

## 8. Compute and time budget

**Kaggle feasibility:** pretrained feature extraction benefits from a GPU and should be performed once. Training linear heads on cached embeddings is light and may run on CPU or GPU. Full CLIP fine-tuning is intentionally excluded. Actual elapsed time depends on Kaggle GPU type, dataset access, disk throughput, and batch size; no fixed GPU-hour guarantee is assumed.

**Suggested work plan:**

| Phase | Deliverable | Estimated active work |
|---|---|---|
| 1 | Data splits, feature cache, retrieval evaluator | 0.5–1 day |
| 2 | B0/B1/B2 baselines | 0.5–1 day |
| 3 | P1, CSD unit tests, VIB | 1–2 days |
| 4 | Main runs and uncertainty plots | 1–2 days |
| 5 | Runtime benchmark and optional P2 | 0.5–1.5 days |
| 6 | Interpretation, figures, seminar slides | 1 day |

Total: roughly **4–8 working days** for a student already comfortable with PyTorch; not a guaranteed schedule.

## 9. Reporting template

### Table 1: Main retrieval comparison

| Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 |
|---|---:|---:|---:|---:|---:|---:|
| B0 Frozen CLIP | TBD | TBD | TBD | TBD | TBD | TBD |
| B1 InfoNCE head | TBD | TBD | TBD | TBD | TBD | TBD |
| B2 Deterministic BCE | TBD | TBD | TBD | TBD | TBD | TBD |
| P1 Probabilistic CSD | TBD | TBD | TBD | TBD | TBD | TBD |
| P2 + pseudo-positives (optional) | TBD | TBD | TBD | TBD | TBD | TBD |

### Table 2: CSD runtime

| Samples per distribution | Monte Carlo latency | Analytic CSD latency | Absolute estimation error |
|---:|---:|---:|---:|
| 2 | TBD | TBD | TBD |
| 4 | TBD | TBD | TBD |
| 8 | TBD | TBD | TBD |
| 16 | TBD | TBD | TBD |
| 32 | TBD | TBD | TBD |

### Figures

1. Model pipeline: frozen CLIP → Gaussian heads → CSD → pairwise BCE.
2. Retrieval Recall@K by method and direction, with seed variability.
3. Uncertainty quantile versus retrieval success; include qualitative examples.
4. Runtime versus Monte Carlo sample count, with approximation error.
5. Optional: retrieval degradation versus training corruption rate.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Gaussian variance collapses | Verify VIB, monitor variance histograms, clamp log-variance, tune regularization. |
| Too many negative pairs dominate BCE | Use controlled weighting/subsampling identically across comparable models. |
| Probabilistic model shows no gains | Treat as a valid result; inspect matched-loss baseline and uncertainty quality. |
| Apparent uncertainty reflects image difficulty, not ambiguity | Separate uncertainty/error correlation from independently annotated ambiguity. |
| Evaluation undercounts valid matches | Use all known captions and, if possible, a small manually verified relevance pool. |
| Kaggle storage/runtime constraints | Cache features, use smaller image-disjoint subsets, keep training heads lightweight. |
| PP amplifies false matches | Monitor pseudo-positive precision and include a PP-off ablation. |
| Unfair model comparison | Match mean-head capacity, splits, seeds, optimizer, training budget, and validation selection. |

## 11. Minimum viable experiment versus stretch goals

**Minimum viable (recommended):** frozen CLIP feature cache; B0/B2/P1; correct multi-positive retrieval evaluation; CSD Monte Carlo validation; uncertainty-versus-error analysis; at least one clean held-out test set. This is enough for a substantive seminar.

**Stretch:** B1 InfoNCE, pseudo-positives, missing-positive/noise robustness, manually verified semantic relevance, Mixup/CutMix. Do not make these prerequisites for completion.

## 12. Expected scientific contribution of the course project

The project is a **controlled educational reimplementation** and an analysis of which PCME++ ideas survive under a low-resource frozen-feature setting. It does not assert novel state-of-the-art performance. The final report should distinguish (i) mechanisms faithfully borrowed from PCME++, (ii) deliberate engineering simplifications, and (iii) empirical conclusions supported by your own measurements.

## 13. References

- Original paper: https://proceedings.iclr.cc/paper_files/paper/2024/file/ad9d6ab10446114cf5482d5e1f971a84-Paper-Conference.pdf
- Official implementation: https://github.com/naver-ai/pcmepp
- Project page: https://naver-ai.github.io/pcmepp/
- Prior PCME implementation: https://github.com/naver-ai/pcme
