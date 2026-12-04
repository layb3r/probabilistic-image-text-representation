# Improved Probabilistic Image-Text Representations (PCME++): Detailed Paper Summary

**Citation:** Sanghyuk Chun. *Improved Probabilistic Image-Text Representations*. International Conference on Learning Representations (ICLR), 2024.  
**Paper:** https://proceedings.iclr.cc/paper_files/paper/2024/file/ad9d6ab10446114cf5482d5e1f971a84-Paper-Conference.pdf  
**Official implementation:** https://github.com/naver-ai/pcmepp  
**Project page:** https://naver-ai.github.io/pcmepp/

## 1. Executive summary

PCME++ addresses **image–text matching (ITM)**, the task of ranking captions for an image or images for a caption. Conventional systems map each input to a deterministic vector, although one image may have many valid captions and one caption may describe many images. Standard training datasets record only a small subset of these valid relationships, creating *false negatives*: semantically compatible image–caption pairs treated as mismatches.

The earlier Probabilistic Cross-Modal Embeddings (PCME) model represents inputs as probability distributions but relies on computationally expensive Monte Carlo matching and can suffer from saturated learning signals in the presence of false negatives. PCME++ replaces sampled matching with a **closed-form sampled distance (CSD)**, optimizes a **pairwise matching loss**, and adds **pseudo-positive supervision** and **mixed-sample data augmentation (MSDA)**. A variational information bottleneck (VIB) regularizer helps prevent variance collapse.

The main claim is not merely that Gaussian embeddings improve rankings. It is that uncertainty-aware representations can accommodate ambiguous supervision while making matching efficient enough for practical retrieval.

## 2. Research problem and motivation

### 2.1 Image–text retrieval

Given an image $x_v$ and caption $x_t$, the task is to estimate whether they match. Retrieval has two directions:

- **Image-to-text (I2T):** given an image, rank candidate captions.
- **Text-to-image (T2I):** given a caption, rank candidate images.

Deterministic dual encoders map inputs to $f_v(x_v), f_t(x_t) \in \mathbb R^D$, then rank candidates using cosine similarity or another distance.

### 2.2 Annotation ambiguity and false negatives

An image of a person snowboarding could correctly match both “a snowboarder jumping” and “a person airborne on a snowy slope.” If only one caption is annotated for that image, training may label the other as a negative. This creates conflicting supervision for semantically similar samples. Hard-negative mining can intensify the problem by focusing training on precisely these difficult, potentially mislabeled pairs.

The paper distinguishes **ambiguity in the underlying semantic relationship** from simply having noisy inputs. Predicted variance is intended to reflect uncertainty associated with the learned representation and training matches; it is not automatically a calibrated probability of correctness.

## 3. Relation to prior work

**PCME (CVPR 2021)** introduced Gaussian cross-modal embeddings. It estimates matching probability by drawing multiple samples from each distribution and evaluating sample-pair relationships. This requires computation that grows with the product of sample counts and complicates efficient nearest-neighbor search.

**PCME++** changes the matching formulation so the expectation of squared Euclidean distance has an exact expression. It also addresses false-negative supervision through pairwise soft-label mechanisms.

## 4. Probabilistic representation

Each encoder produces a diagonal Gaussian:

$$
Z_v\sim\mathcal N(\mu_v,\operatorname{diag}(\sigma_v^2)),\qquad
Z_t\sim\mathcal N(\mu_t,\operatorname{diag}(\sigma_t^2)).
$$

Here $\mu\in\mathbb R^D$ encodes location in the shared embedding space and $\sigma^2\in\mathbb R_{>0}^D$ encodes feature-wise variance. In the full paper, pretrained CLIP-style visual and textual transformers are adapted with separate mean and log-variance heads; the architecture also uses generalized pooling. The variance head is newly initialized, whereas the mean branch benefits from pretrained initialization.

### 4.1 Closed-form sampled distance (CSD)

For independent Gaussian embeddings, the proposed distance is

$$
\begin{aligned}
d_{\mathrm{CSD}}(Z_v,Z_t)
&=\mathbb E_{z_v\sim Z_v,z_t\sim Z_t}\|z_v-z_t\|_2^2\\
&=\|\mu_v-\mu_t\|_2^2+\sum_{j=1}^D(\sigma_{v,j}^2+\sigma_{t,j}^2).
\end{aligned}
$$

The identity follows from the mean and trace of the covariance of $z_v-z_t$. There is no need to sample vectors to estimate the expectation. **Smaller CSD means a better match.** The variance term penalizes uncertain embeddings for positive matches, while ambiguous positive/negative supervision can exert opposing pressure on the variance.

CSD is symmetric and nonnegative, but **not a metric in the strict sense**: for a nonzero-variance distribution, $d_{\mathrm{CSD}}(Z,Z)=2\sum_j\sigma_j^2>0$.

### 4.2 Why not Wasserstein distance?

For diagonal Gaussians, squared 2-Wasserstein distance has the form

$$
W_2^2(Z_v,Z_t)=\|\mu_v-\mu_t\|_2^2+\|\sigma_v-\sigma_t\|_2^2.
$$

Matching variances can make the second term zero even when both distributions remain very broad. CSD instead includes the *sum* of variances, so positive matches encourage low uncertainty. The paper's toy experiments demonstrate different learned uncertainty behavior for these objectives.

## 5. Training objective

### 5.1 Pairwise matching

For a labeled image–caption pair $(v,t)$, define $m_{vt}\in\{0,1\}$. The matching logit is

$$
\ell_{vt}=-a\,d_{\mathrm{CSD}}(Z_v,Z_t)+b,
$$

where $a$ and $b$ are learned scalar parameters. The match probability is $\operatorname{sigmoid}(\ell_{vt})$, and the loss is binary cross-entropy:

$$
\mathcal L_{\mathrm{match}}=-m_{vt}\log\sigma(\ell_{vt})-(1-m_{vt})\log(1-\sigma(\ell_{vt})).
$$

The model computes losses for **all image–caption combinations in a mini-batch**, not just one positive and a mined negative. This pairwise structure makes soft match labels practical. For numerical stability, implement with `binary_cross_entropy_with_logits`.

### 5.2 Variational information bottleneck (VIB)

Without regularization, variances can collapse toward zero. The paper regularizes the learned Gaussian against a standard normal prior:

$$
\mathcal L_{\mathrm{VIB}}=\mathrm{KL}(Z_v\|\mathcal N(0,I))+\mathrm{KL}(Z_t\|\mathcal N(0,I)),
$$

with the diagonal Gaussian KL calculated from $\mu$ and $\sigma^2$ (using the paper's averaging conventions). This regularizer discourages pathological variance solutions, but its weight must be tuned because excessive regularization can harm discrimination.

### 5.3 Pseudo-positive (PP) learning

For an annotated positive $(v,t)$, another caption $t'$ can be treated as a pseudo-positive when

$$d_{\mathrm{CSD}}(Z_v,Z_{t'})\le d_{\mathrm{CSD}}(Z_v,Z_t).$$

The additional pairwise pseudo-match loss reduces the pressure to push apart candidates that the model considers at least as compatible as the annotated caption. The paper combines terms as

$$\mathcal L=\mathcal L_{\mathrm{match}}+\alpha\mathcal L_{\mathrm{pseudo-match}}+\beta\mathcal L_{\mathrm{VIB}}.$$

The reported experimental choices include $\alpha=0.1$ and $\beta=10^{-4}$; these are not guaranteed to transfer to a simplified frozen-backbone implementation. Pseudo-positive predictions can themselves be wrong, so this component deserves ablation.

### 5.4 Mixed-sample data augmentation (MSDA)

The paper mixes **images**, using Mixup or CutMix, and assigns **soft pairwise match labels** according to mixing strength. It does not simply mix text strings. Because BCE accepts targets in $[0,1]$, a mixed image can have fractional compatibility with the captions associated with its source images. In the reported setup, a portion of mini-batch images is mixed, with mixing weights sampled from a beta distribution. MSDA is a further improvement, not necessary to demonstrate the core CSD idea.

## 6. Architecture and retrieval procedure

**Training:** encode image and text; predict $\mu$ and $\log\sigma^2$ for each; form the batchwise CSD matrix; convert distances to matching logits; apply BCE, optional pseudo-positive supervision, VIB, and optional MSDA; update model parameters.

**Inference:** encode gallery items once; compute CSD between query and candidates; rank in ascending distance. The closed form avoids Monte Carlo sampling. The paper also discusses adapting approximate nearest-neighbor search, although a simple exhaustive matrix comparison is sufficient for a course project.

A key subtlety: when ranking a fixed query, its variance sum is constant across candidates, so it does not change their order. Candidate variance can still affect rankings; query variance matters for pairwise matching probabilities, training, and other analyses. This is useful to acknowledge when interpreting retrieval improvements.

## 7. Experimental evaluation in the paper

The authors evaluate **MS-COCO Caption**, **CxC**, and **ECCV Caption**. These datasets overlap in image/caption content but differ in which pairs count as relevant. This matters because ordinary COCO recall can count semantically valid, unannotated matches as failures.

Reported metrics include Recall@K for image-to-text and text-to-image retrieval, as well as mAP@R and R-Precision on ECCV Caption. The paper compares CLIP zero-shot, VSE-style retrieval, InfoNCE, original PCME, and deterministic/probabilistic PCME++ variants. Ablations isolate the distance, pseudo-positives, MSDA, and VIB. Additional analyses consider noisy correspondences, uncertainty behavior, and uncertainty-based prompt filtering for zero-shot classification.

For illustration, the paper's ViT-B/32 table reports ECCV Caption mAP@R of **39.5** for its mean-only PCME++ ablation and **40.1** for PCME++; the corresponding COCO 1K RSUM values are **536.2** and **537.0**. These are paper-reported benchmark figures, **not** expected outcomes for a simplified implementation. The differences also show why an ablation against the deterministic counterpart is essential.

The appendix reports that 25-epoch PCME++ training on a V100 took **106,311 seconds**, versus **141,694 seconds** for PCME in the reported comparison. The authors describe the latter as approximately 33% more time than PCME++. The relative speedup is specific to that experimental configuration.

## 8. Main contributions

1. **Exact, efficient Gaussian matching:** CSD replaces sampling-based matching with an analytic expected squared distance.
2. **A pairwise probabilistic matching objective:** BCE over image–caption pairs supports soft targets and flexible supervision.
3. **False-negative mitigation:** pseudo-positive matches reduce penalties for plausible but unannotated pairs.
4. **Mixed-image supervision:** MSDA introduces fractional compatibility labels for probabilistic matching.
5. **Empirical investigation of uncertainty:** experiments examine whether learned variances reflect ambiguity and help downstream tasks.

## 9. Limitations and critical interpretation

- The exact closed form relies on the assumed distributional structure (the Gaussian formulation); alternative distribution families may need different calculations.
- Predicted variance is **not automatically calibrated** or guaranteed to represent semantic ambiguity; it must be validated empirically.
- False-negative mining may introduce false pseudo-positives.
- Dataset annotations can underestimate retrieval quality when multiple unannotated matches are valid.
- The complete model requires substantial training resources; frozen-feature experiments do not reproduce full end-to-end results.
- Improvements should be interpreted against **matched-capacity deterministic baselines**, not only zero-shot CLIP.
- CSD is an expected squared distance, not the same object as a probability of matching or a Wasserstein metric.

## 10. Seminar takeaway

PCME++ is a strong seminar choice because its central mathematical result is simple enough to derive on a slide, its motivation is directly relevant to information retrieval, and its contributions can be separated into testable modules. The most faithful low-resource demonstration is to retain CSD, pairwise BCE, and VIB, then add pseudo-positive learning as a targeted ablation. MSDA and full backbone fine-tuning can be presented as extensions rather than mandatory implementation requirements.

## References

- Chun, S. (2024). *Improved Probabilistic Image-Text Representations*. ICLR. https://proceedings.iclr.cc/paper_files/paper/2024/file/ad9d6ab10446114cf5482d5e1f971a84-Paper-Conference.pdf
- Official project: https://naver-ai.github.io/pcmepp/
- Official implementation: https://github.com/naver-ai/pcmepp
- Chun et al. (2021). *Probabilistic Embeddings for Cross-Modal Retrieval*. CVPR. https://github.com/naver-ai/pcme
