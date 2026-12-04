# PCME++ Seminar Presentation & Experiments

Presentation notes and reproducible experiments for **PCME++: Improved Probabilistic Image-Text Representations** (Sanghyuk Chun, ICLR 2024 — [arXiv:2305.18171](https://arxiv.org/abs/2305.18171)).

## Repository Structure

```text
.
├── 2305.18171v5.pdf                     # Paper PDF (ICLR 2024)
├── PCMEpp-note.md                       # Concise presentation study notes
├── pcmepp/                              # Official PCME++ codebase (NAVER AI Lab)
├── experiments/
│   ├── requirements.txt                 # Dependencies for the 3 seminar experiments
│   ├── exp1_toy_2d.py                   # Exp 1: 2D Toy Demo (CSD vs. W2 vs. HNM/SUM)
│   ├── exp2_uncertainty_demo.py         # Exp 2: Pretrained PCME++ Uncertainty & Selective Retrieval
│   └── exp3_scalability_benchmark.py    # Exp 3: IR Scalability (PCME MC vs. CSD vs. FAISS+sigma^2)
├── outputs/                             # Generated figures & JSON metrics (created on run)
└── README.md                            # This file
```

---

## Setup & Installation

Create a Python virtual environment (Python 3.10+ recommended) and install the experiment dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r experiments/requirements.txt
```

> **Note:** All scripts automatically add `pcmepp/` to `sys.path` and reuse the official `ClosedFormSampledDistanceLoss` (`pcmepp/pcmepp/criterions/pcmepp.py`) and `HfPCMEPPModel` (`pcmepp/hf_models/`). A GPU speeds up Experiment 2, but all three experiments run comfortably on CPU as well.

---

## Experimentation Protocol & How to Run

### Experiment 1: 2D Toy Embedding Space (Appendix A.2 Replication)

**Goal / Seminar Takeaway:** Visually prove *why* Closed-Form Sampled Distance (CSD) captures data ambiguity while deterministic Hardest Negative Mining (HNM) distorts the embedding space and Wasserstein-2 (W2) fails to separate certain vs. uncertain samples.

**Protocol:**
- **Dataset:** Synthetic 2D dataset with 3 classes ($500$ points/class, $N=1{,}500$ total). $30\%$ ($450$ points) are **ambiguous boundary samples** whose label is randomly flipped between two adjacent classes every epoch to simulate many-to-many ambiguity / false negatives.
- **Initialization:** $\mu \sim \text{centroid} + 0.1\,\mathcal{N}(0, I)$, $\log \sigma^2 \sim \mathcal{U}(-1.5, 1.5)$.
- **Compared Methods:**
  1. `hnm` — Deterministic Triplet Loss with Hardest Negative Mining (VSE++)
  2. `sum` — Deterministic Triplet Loss with Sum of Triplets (VSE)
  3. `wdist` — Probabilistic Matching Loss with Wasserstein-2 Distance
  4. `csd` — **PCME++** Probabilistic Matching Loss with Closed-Form Sampled Distance (official `ClosedFormSampledDistanceLoss`)
- **Optimization:** Adam (`lr=0.02`, `batch_size=128`, `epochs=300` default / `500` paper setting, `vib_beta=1e-4`).
- **Metrics:**
  - Uncertainty separation ratio: $\bar{\sigma}^2_{\text{uncertain}} / \bar{\sigma}^2_{\text{certain}}$ (higher is better; paper reports `~1.82x` for CSD vs `~1.04x` for W2).
  - Cluster quality: 1-NN accuracy on certain samples.

**How to Run:**
```bash
# Fast run (~10–20s on CPU)
python experiments/exp1_toy_2d.py --epochs 300

# Full paper setting + animated convergence GIF for slides
python experiments/exp1_toy_2d.py --epochs 500 --save-gif
```

**Outputs (`outputs/exp1/`):**
- `toy_2d_comparison.png` — 4-panel 2D scatter plot (circle area $\propto \|\sigma^2\|_1$)
- `toy_2d_uncertainty.png` — Certain vs. Ambiguous $\sigma^2$ bar chart & histogram
- `toy_2d_animation.gif` — Training progression animation (when `--save-gif` is passed)
- `metrics.json` — Quantitative summary table

---

### Experiment 2: Interactive Uncertainty Inspection & Selective Retrieval

**Goal / Seminar Takeaway:** Show that the pretrained ViT-B/16 PCME++ model (`SanghyukChun/PCMEPP-ViT-B-16-CC3M-12M-RedCaps-256M`) assigns meaningful, interpretable uncertainty $\|\sigma^2\|_1$ to both **text** and **images**, and enables **uncertainty-based query rejection** in cross-modal retrieval.

**Protocol:**
- **Model:** Pretrained `HfPCMEPPModel` (`ViT-B/16`, $D=512$) loaded via `pcmepp/hf_models`.
- **Part A1 — Text Specificity Test (Limitation Check):**
  - Compares $\|\sigma_t^2\|_1 = \sum_d \exp(\log \sigma_{t,d}^2)$ across 8 paired **specific** vs. **generic** captions (e.g., *"A red double-decker bus parked next to Big Ben in London"* vs. *"A vehicle on a street"*).
  - *Observed behavior (great seminar discussion point):* Specific (longer, multi-attribute) captions often get slightly *higher* $\sigma^2$ than short generic captions, showing that PCME++ uncertainty captures **training-data correspondence complexity** rather than pure semantic broadness.
- **Part A2 — CLIP 80-Prompt Uncertainty Ranking (Paper §3.5 / Fig. C.4 Replication):**
  - Ranks the 80 official CLIP ImageNet prompt templates (e.g., for `"cat"`) by $\|\sigma_t^2\|_1$ and plots the 8 most certain vs. 8 most uncertain prompts to demonstrate the paper's automatic prompt-filtering signal.
- **Part B — Visual Degradation / Ambiguity Stress Test (Averaged over 8 Images):**
  - Evaluates $\|\sigma_v^2\|_1$ (mean $\pm$ std across 8 images) under three controlled progressions:
    1. **Gaussian Blur:** radius $\in \{0, 2, 4, 8, 12, 16\}$ px
    2. **Center Occlusion:** occluded area $\in \{0\text{%}, 15\text{%}, 30\text{%}, 45\text{%}, 60\text{%}, 75\text{%}\}$
    3. **Image Mixup:** $\lambda \cdot I_1 + (1-\lambda) \cdot I_2$ for $\lambda \in \{1.0, 0.85, 0.7, 0.5, 0.3, 0.15, 0.0\}$
  - *Observed behavior (OOD limitation):* Mild blur / Mixup raises $\sigma_v^2$, while heavy synthetic blur or black-box occlusion causes $\sigma_v^2$ to **drop**—demonstrating **OOD overconfidence** because the pretrained model was never trained on heavy synthetic corruptions (and MSDA was disabled during pretraining).
- **Part C — Selective Retrieval (Risk-Coverage Curve):**
  - Runs Image-to-Text (I2T) and Text-to-Image (T2I) retrieval on 40 COCO val2017 pairs (or up to `--max-samples` on local COCO) using both **PCME++ CSD** and **Mean-only ($\mu$)** similarity.
  - Progressively rejects the top $p\% \in \{0\%, 10\%, \dots, 50\%\}$ most uncertain queries, plots Recall@1 vs. Rejection %, computes Spearman $\rho(\|\sigma^2\|_1, \text{R@1})$, and reports how often $\sigma^2$ actually changes Top-1 ranking vs. Mean-only (directly connecting to Gap 1).

**How to Run:**
```bash
# Out-of-the-box demo (uses built-in 40-pair COCO val2017 benchmark, caches images locally)
python experiments/exp2_uncertainty_demo.py

# Try a different class for Part A2 prompt ranking (e.g., "bus", "pencil case", "airplane")
python experiments/exp2_uncertainty_demo.py --prompt-class "pencil case"

# Scale Part C up to 500–1000 pairs using local MS-COCO val2017
python experiments/exp2_uncertainty_demo.py \
    --coco-dir /path/to/coco/val2017 \
    --coco-ann /path/to/coco/annotations/captions_val2017.json \
    --max-samples 500
```

**Outputs (`outputs/exp2/`):**
- `text_specificity.png` — Specific vs. Generic caption uncertainty bar chart (Part A1)
- `prompt_uncertainty.png` — 8 most certain vs. 8 most uncertain CLIP prompts (Part A2)
- `visual_degradation.png` — 3-panel mean $\pm$ std curve for Blur, Occlusion, and Mixup (Part B)
- `selective_retrieval.png` — I2T & T2I Risk-Coverage curves + CSD vs. Mean-only rank diff (Part C)
- `metrics.json` — Raw uncertainty values, R@1 curves, scale comparisons, and Spearman $\rho$

---

### Experiment 3: IR Scalability Benchmark (PCME vs. PCME++ vs. FAISS + $\sigma^2$ Re-ranking)

**Goal / Seminar Takeaway:** Quantify the core Information Retrieval advantage of PCME++: eliminating Monte Carlo's $O(J^2)$ computational and $O(J)$ storage bottleneck, and enabling billion-scale deployment via two-stage **FAISS ANN on $\mu$ + $\sigma^2$ re-ranking** (Appendix C.5).

**Protocol:**
- **Embeddings:** Unit-normalized $\mu \in \mathbb{R}^D$ ($D=512$) and diagonal variances $\sigma^2 \in \mathbb{R}_+^D$ matching PCME++ statistics; $Q=50$ queries.
- **Compared Retrieval Strategies:**
  1. **PCME (Monte Carlo, $J=8$):** Computes $p(m|q,g) = \frac{1}{J^2}\sum_{i,j}\text{sigmoid}(-a\|z_q^i - z_g^j\|_2 + b)$, requiring $O(J^2 Q N D)$ compute and $O(J N D)$ gallery storage.
  2. **PCME++ (Exact CSD):** Vectorized $2 - 2\mu_q\mu_g^\top + \|\sigma_q^2\|_1 + \|\sigma_g^2\|_1$, requiring $O(Q N D)$ compute and $O(N(D+1))$ storage.
  3. **PCME++ (FAISS ANN + $\sigma^2$ Re-ranking):** Stage 1 retrieves top-$K_{\text{cand}}$ candidates via FAISS `IndexIVFFlat` (L2 on $\mu$); Stage 2 adds precomputed scalar $\|\sigma_g^2\|_1$ from key-value storage and re-ranks to top-10.
- **Part A — Gallery Size Scaling:** $N \in \{1\text{K}, 5\text{K}, 10\text{K}, 25\text{K}, 50\text{K}\}$ measuring query latency (ms), storage (MB), and FAISS Top-10 overlap with Exact CSD.
- **Part B — Monte Carlo Sample Scaling & Re-ranking Trade-off ($N=5\text{K}$):** Sweeps $J \in \{2, 4, 8, 12, 16\}$ (illustrating $O(J^2)$ blowup vs. $O(1)$ CSD) and $K_{\text{cand}} \in \{10, 25, 50, 100, 200, 500\}$ (latency vs. exact-CSD Top-10 overlap).

**How to Run:**
```bash
# Default benchmark (up to 50K gallery, D=512)
python experiments/exp3_scalability_benchmark.py

# Larger gallery / COCO-dimension benchmark (D=1024, up to 100K gallery)
python experiments/exp3_scalability_benchmark.py \
    --dim 1024 \
    --gallery-sizes 1000 5000 10000 50000 100000 \
    --k-cand 200
```

**Outputs (`outputs/exp3/`):**
- `scalability_gallery_size.png` — Query latency (log-scale) & storage memory vs. gallery size $N$
- `scalability_mc_samples.png` — $O(J^2)$ blowup vs. $O(1)$ CSD, plus FAISS+$\sigma^2$ fidelity vs. $K_{\text{cand}}$
- `benchmark_results.json` — Full timing, memory, speedup, and Top-10 overlap tables
