# PCME++ Seminar Experiment Report

Concise summary of experimental findings for **PCME++: Improved Probabilistic Image-Text Representations** (ICLR 2024), covering both **validated strengths** (Experiments 1, 2A2, 3) and **empirical limitations** (Experiments 2A1, 2B, 2C).

---

## Executive Summary

| Experiment | Main Question | Key Result | Seminar Role |
| :--- | :--- | :--- | :--- |
| **Exp 1: 2D Toy Demo** | Does CSD separate certain vs. ambiguous points better than W2 and HNM? | CSD achieves **2.97×** uncertainty ratio (`100%` 1-NN) vs. W2 **1.28×** and HNM collapse (`85.5%`). | **Core Theory Proof** |
| **Exp 2A2: Prompt Ranking** | Does pretrained $\sigma_t^2$ identify noisy/stylistic CLIP prompts (§3.5)? | Cleanly ranks standard photo prompts lowest (`0.0668`) and noisy web styles (`embroidered`, `plushie`, `itap`) highest (`0.0746`). | **Strength (Interpretability)** |
| **Exp 2A1 & 2B: Stress Tests** | Does $\sigma^2$ reflect semantic broadness or visual corruption? | **No.** Specific captions scored higher than generic (`7/8` pairs); Blur, Occlusion, and Mixup *decreased* $\sigma_v^2$. | **Limitation 1 (OOD & Semantics)** |
| **Exp 2C: Selective Retrieval** | Does $\sigma^2$ improve retrieval ranking & enable query rejection? | Rejecting top 20% uncertain queries boosts R@1 (`72.5% → 81.25%`), **but CSD vs. Mean-only Top-1 differs `0.0%`**. | **Limitation 2 (Gap 1 Evidence)** |
| **Exp 3: IR Scalability** | Does closed-form CSD + FAISS solve PCME's $O(J^2)$ bottleneck? | At $N=25\text{K}$ ($J=8$): Exact CSD is **26× faster** (`8×` less RAM); FAISS+$\sigma^2$ is **160× faster** than PCME. | **IR Deployment Win** |

---

## Experiment 1: 2D Toy Embedding Space (Appendix A.2 Replication)

**Setup:** 1,500 2D points across 3 classes with 30% ambiguous boundary samples whose labels flip between two classes each epoch (`epochs=300`, `lr=0.02`, `batch_size=128`).

| Method | Certain $\bar{\sigma}^2$ | Ambiguous $\bar{\sigma}^2$ | Ratio (Unc / Cert) | Certain 1-NN Acc |
| :--- | :---: | :---: | :---: | :---: |
| VSE++ (HNM Triplet) | — | — | — | 85.5% |
| VSE (SUM Triplet) | — | — | — | 100.0% |
| Wasserstein-2 (W2) | 2.78 | 3.55 | 1.28× | 100.0% |
| **PCME++ (CSD)** | **1.15** | **3.42** | **2.97×** | **100.0%** |

![Exp 1: 2D Toy Comparison](outputs/exp1/toy_2d_comparison.png)

**Takeaway:** Under 30% ambiguity, Hardest Negative Mining (HNM) twists the embedding space (`85.5%` 1-NN). Wasserstein-2 preserves clusters but fails to shrink $\sigma^2$ for certain points (`1.28×`). PCME++'s CSD achieves both clean separation (`100%`) and strong uncertainty calibration (`2.97×`).

---

## Experiment 2: Pretrained Uncertainty Inspection (`ViT-B/16`)

**Model:** Official HuggingFace checkpoint `SanghyukChun/PCMEPP-ViT-B-16-CC3M-12M-RedCaps-256M` (pretrained with CLIP InfoNCE + PCME++, without MSDA/PP).

### 2.1 What Works: CLIP Prompt-Filtering Signal (Part A2 — Paper §3.5)
Ranking all 80 CLIP ImageNet prompt templates for `"cat"` by $\|\sigma_t^2\|_1$:
- **Most Certain (`0.0668–0.0678`):** `"a photo of the large cat."`, `"a black and white photo of a cat."`
- **Most Uncertain (`0.0721–0.0746`):** `"a embroidered cat."`, `"a plushie cat."`, `"art of the cat."`, `"itap of my cat."`

![Exp 2A2: CLIP Prompt Uncertainty](outputs/exp2/prompt_uncertainty.png)

**Takeaway:** The pretrained text uncertainty head effectively flags noisy/stylistic web terms (e.g., Reddit's `"itap"`, `"plushie"`, `"embroidered"`), validating the prompt-filtering use case in §3.5.

---

### 2.2 Empirical Limitations Discovered (Parts A1, B, C)

#### Limitation A: $\sigma_t^2$ Reflects Web Correspondence Complexity, Not Semantic Broadness (Part A1)
- Across 8 curated `(specific, generic)` caption pairs, generic captions had higher $\|\sigma_t^2\|_1$ in only **1 / 8 pairs** (mean specific `0.0725` vs. generic `0.0703`, compressed within `[0.0678, 0.0766]`).
- **Interpretation:** PCME++ uncertainty captures *training-data correspondence ambiguity* rather than linguistic generality—longer multi-attribute captions combine rarer/overlapping web concepts, yielding slightly higher variance than short generic phrases.

![Exp 2A1: Text Specificity](outputs/exp2/text_specificity.png)

#### Limitation B: Systematic Out-of-Distribution (OOD) Overconfidence Under Visual Corruption (Part B)
Averaged across **8 COCO images (mean $\pm$ std)**:
- **Gaussian Blur (`0 → 12px`):** $\|\sigma_v^2\|_1$ *drops* monotonically (`0.0996 → 0.0678`).
- **Center Occlusion (`0% → 75%`):** $\|\sigma_v^2\|_1$ *drops* almost linearly (`0.0996 → 0.0765`).
- **Image Mixup ($\lambda = 1.0 \to 0.5 \to 0.0$):** Forms a **U-shape dipping to its minimum at $\lambda = 0.5$** (`0.0996 → 0.0932 → 0.0952`), opposite to expected ambiguity.

![Exp 2B: Visual Degradation](outputs/exp2/visual_degradation.png)

**Interpretation:** Because the pretrained model was trained on clean web images (and MSDA was disabled during pretraining), $\sigma_v^2$ models *in-distribution correspondence ambiguity* only—pushing images off the natural manifold causes **OOD overconfidence** (lower variance).

#### Limitation C: Negligible Inference-Time Ranking Impact of $\sigma^2$ (Part C — Supports Gap 1)
Evaluated on **40 COCO val2017 pairs**:
- **Selective Retrieval:** Rejecting the top 20% most uncertain queries improves both I2T (`75.0% → 81.25%`) and T2I (`72.5% → 81.25%`) Recall@1, though aggressive rejection (>30%) degrades accuracy ($\rho_{\text{I2T}} = 0.01$, $\rho_{\text{T2I}} = -0.19$).
- **Scale Mismatch:** `std(μ-dist) = 0.2562` vs. `std(σ_v²) = 0.0083` (**31× smaller**) and `std(σ_t²) = 0.0013` (**193× smaller**).
- **Direct Result:** **`Top-1 differs (CSD vs. Mean-only) = 0.0%`** for both I2T and T2I. At retrieval time on this checkpoint, $\sigma^2$ acts solely as an auxiliary filtering signal rather than an active ranking term.

![Exp 2C: Selective Retrieval](outputs/exp2/selective_retrieval.png)

---

## Experiment 3: IR Scalability Benchmark (Appendix C.5)

**Setup:** $D=512$, $Q=50$ queries, $J=8$ MC samples for PCME, $K_{\text{cand}}=200$ for FAISS `IndexIVFFlat` + scalar $\|\sigma_g^2\|_1$ re-ranking.

### 3.1 Gallery Size Scaling
| Gallery Size $N$ | PCME ($J=8$) Latency / RAM | PCME++ Exact CSD Latency / RAM | FAISS + $\sigma^2$ Latency / RAM | Speedup (CSD / FAISS vs. PCME) |
| :---: | :---: | :---: | :---: | :---: |
| 1,000 | 147.1 ms / 15.6 MB | 2.00 ms / 1.96 MB | 31.72 ms / 1.96 MB | 73.6× / 4.6× |
| 5,000 | 119.5 ms / 78.1 MB | 4.30 ms / 9.78 MB | 4.07 ms / 9.78 MB | 27.8× / 29.4× |
| 10,000 | 220.6 ms / 156.3 MB | 7.30 ms / 19.57 MB | **1.36 ms** / 19.57 MB | 30.2× / **162.2×** |
| 25,000 | 517.4 ms / 390.6 MB | 19.90 ms / 48.92 MB | **3.24 ms** / 48.92 MB | 26.0× / **159.7×** |
| 50,000 | *(skipped)* / 781.3 MB | 34.66 ms / 97.85 MB | **5.50 ms** / 97.85 MB | — *(6.3× vs. CSD)* |

### 3.2 Monte Carlo Sample Scaling ($N = 5\text{K}$)
- PCME latency grows quadratically $O(J^2)$: `9.97 ms` ($J=2$) $\to$ `28.4 ms` ($J=4$) $\to$ `115.3 ms` ($J=8$) $\to$ `241.1 ms` ($J=12$) $\to$ `415.4 ms` ($J=16$).
- PCME++ Exact CSD remains constant at **`3.83 ms`** (**108.3× faster** at $J=16$) with **8× lower storage** at $J=8$ (`9.78 MB` vs. `78.12 MB`).

![Exp 3A: Gallery Size Scaling](outputs/exp3/scalability_gallery_size.png)
![Exp 3B: MC Sample Scaling](outputs/exp3/scalability_mc_samples.png)

**Takeaway:** Closed-form CSD eliminates PCME's $O(J^2)$ compute and $O(J)$ storage bottlenecks and enables sub-10ms probabilistic retrieval at 50K+ scale via standard FAISS ANN + scalar $\sigma^2$ re-ranking.
