PCME++ Note (Improved Probabilistic Image-Text Representations, ICLR 2024)

# Motivation
- Image-Text Matching (ITM) suffers from inherent **ambiguity** due to:
  - **Multiplicity (many-to-many)**: an image can have many valid captions, and a caption can match many images.
  - **Sparse annotations (abundant False Negatives)**: datasets only mark collected $(x_v, x_t)$ pairs as positive; other plausible matches are treated as negatives (e.g., in MS-COCO, 88.2% of true caption-to-image positives and 72.1% of image-to-caption positives are labeled negative).
- Deterministic embeddings map each input to a single point -> cannot capture this ambiguity.
- **Probabilistic embeddings** encode each input as a random variable (distribution) instead.
- However, prior probabilistic ITM (PCME) has 2 main issues:
  1. **Heavy computation**: needs Monte Carlo (MC) sampling ($O(J^2)$ pairwise distances per pair) -> slow & incompatible with large-scale ANN (e.g., FAISS).
  2. **Loss saturation under abundant False Negatives (FNs)**: gradients saturate because of overwhelming FNs.

# More on Ambiguity
- Deterministic methods rely on **Hardest Negative Mining (HNM)** (triplet loss): forces sparse positives to be closer than false negatives -> twists the embedding space and degrades badly when ambiguity/noise is high or backbone scales up.
- Probabilistic methods model embeddings as distributions $Z_v, Z_t$ so the matching uncertainty of $m_{vt} \in \{0, 1\}$ is absorbed into the variance $\sigma^2$ instead of distorting $\mu$.

# Methodology

## 1. Closed-Form Sampled Distance (CSD) & Matching Loss
- Encode image $x_v$ and text $x_t$ as diagonal Gaussians: $Z_v \sim \mathcal{N}(\mu_v, \sigma_v^2)$ and $Z_t \sim \mathcal{N}(\mu_t, \sigma_t^2)$.
- Desired properties of probabilistic distance $d(Z_v, Z_t)$:
  1. Proper probabilistic distance (positivity, symmetry, triangle inequality).
  2. Certain match $m_{vt}$ -> small variances $\sigma_v^2, \sigma_t^2$.
  3. Ambiguous match $m_{vt}$ -> large variances $\sigma_v^2, \sigma_t^2$.
- **CSD formula** (closed-form, no MC sampling needed):
  $$d(Z_v, Z_t) = \mathbb{E}\|Z_v - Z_t\|_2^2 = \|\mu_v - \mu_t\|_2^2 + \|\sigma_v^2 + \sigma_t^2\|_1$$
  - Satisfies all 3 properties (to shrink $d$, model must shrink $\sigma_v, \sigma_t$ for certain positives; for ambiguous pairs, keeping $\sigma$ large balances positive/negative penalties).
  - **Why not Wasserstein-2 distance?** $W_2^2 = \|\mu_v - \mu_t\|_2^2 + \|\sigma_v - \sigma_t\|_2^2$ only pushes $\sigma_v \approx \sigma_t$, with no incentive to make $\sigma$ small for certain matches -> fails property (2).
- **Matching objective** (pair-wise BCE loss over all pairs in mini-batch):
  $$\mathcal{L}_{\text{match}} = -m_{vt}\log\text{sigmoid}(-a \cdot d(Z_v, Z_t) + b) - (1 - m_{vt})\log\text{sigmoid}(a \cdot d(Z_v, Z_t) - b)$$
  where $a, b$ are learnable scalars.
- **vs. PCME**: ~33% faster training, ~18% less memory, exact distance (no MC approximation gap), and supports FAISS ANN retrieval (index $\mu$, re-rank top-$K$ with $\sigma^2$).

## 2. Variance Collapse -> VIB Loss
- To prevent $\sigma \to 0$ collapse, add **Variational Information Bottleneck (VIB)** loss:
  - $\mathcal{L}_{\text{VIB}} = D_{\text{KL}}(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0, I))$, weighted by $\beta = 0.0001$.

## 3. Abundant False Negatives -> Pseudo-Positives (PP)
- COCO captions have ~8.47x more true positive images than labeled ground truth; small mini-batches (128) miss many confusing samples.
- **PP strategy**: for a ground-truth positive pair $(v, t)$, any $t'$ in the batch closer than $t$ (i.e., $d(Z_v, Z_{t'}) \le d(Z_v, Z_t)$) is treated as a pseudo-positive -> compute $\mathcal{L}_{\text{pseudo-match}}$ with BCE.
- **Total loss**: $\mathcal{L} = \mathcal{L}_{\text{match}} + \alpha \mathcal{L}_{\text{pseudo-match}} + \beta \mathcal{L}_{\text{VIB}}$ ($\alpha = 0.1, \beta = 0.0001$).
- Note: Under heavy noisy correspondence (wrong GT pairs), PP can backfire, so $\alpha$ is reduced/set to 0.

## 4. Mixed Sample Data Augmentation (MSDA)
- Hard to apply to triplet loss or batch-wise InfoNCE because samples interact across the batch/softmax.
- Easy for PCME++ because $\mathcal{L}_{\text{match}}$ is **pair-wise** (each pair's loss is independent).
- **How it works**:
  - Only mix **images** (text mixing is non-trivial): randomly apply Mixup or CutMix to 25% of mini-batch images with $\lambda \sim \text{Beta}(2, 2)$.
  - Replace binary label $m_{vt} \in \{0, 1\}$ with **soft label** $m_{vt} = \lambda \in [0, 1]$ directly in BCE loss.

# Architecture
- **Dual-encoder** (like CLIP): Visual encoder (ViT) and Text encoder (12-layer Transformer) trained separately -> fast $O(N + M)$ retrieval (vs. $O(NM)$ for cross-attention models like BLIP/ViLT).
- Initialized from pre-trained CLIP.
- Each encoder splits at the last Transformer block into **2 heads**:
  - $\mu$ head (L2-normalized, initialized from backbone)
  - $\log \sigma^2$ head (1 duplicated Transformer layer, randomly initialized)
- Uses **Generalized Pooling Operator (GPO)** to aggregate patch/token features (improves stability and accuracy).

# Key Results & Applications
- **Benchmarks**: MS-COCO, CxC, and ECCV Caption (human-verified to fix FNs; evaluated with mAP@R & R-Precision).
- **Scaling**: PCME++ keeps improving from ViT-B/32 -> B/16 -> L/14, while deterministic methods (VSE$\infty$, InfoNCE) drop on ViT-L/14 (overfitting FNs).
- **Noisy Correspondence (20%, 50% shuffled pairs)**: Strong robustness without being specifically designed for noise (unlike HNM/VSE$\infty$ which collapses at 50%).
- **Uncertainty Analysis**: Higher $\|\sigma^2\|_1$ correlates strongly ($\rho \approx -0.94$) with lower COCO R@1 -> captures real dataset ambiguity.
- **Applications**: Large-scale ANN retrieval (FAISS on $\mu$ + $\sigma^2$ re-ranking) & uncertainty-based prompt filtering for ImageNet zero-shot classification.
