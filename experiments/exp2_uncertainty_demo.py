#!/usr/bin/env python3
"""
Experiment 2: Interactive Uncertainty Inspection & Selective Retrieval
======================================================================
Uses the official pretrained HuggingFace PCME++ model (ViT-B/16) from ../pcmepp
to inspect both strengths and limitations of learned uncertainty ||sigma^2||_1:

  Part A1: Text Specificity Test (specific vs. generic captions -> reveals
           that sigma^2 reflects training-data correspondence complexity rather
           than pure semantic broadness)
  Part A2: CLIP Prompt Uncertainty Ranking (Section 3.5 / Fig. C.4 replication:
           ranks the 80 CLIP ImageNet prompt templates by predicted uncertainty)
  Part B:  Visual Ambiguity / Degradation Stress Test (blur, occlusion, Mixup
           averaged across multiple images -> reveals OOD overconfidence under
           heavy synthetic corruption)
  Part C:  Selective Retrieval / Risk-Coverage Curve (Recall@1 vs. Rejection %
           for PCME++ CSD vs. Mean-only mu)

Produces:
  - outputs/exp2/text_specificity.png
  - outputs/exp2/prompt_uncertainty.png
  - outputs/exp2/visual_degradation.png
  - outputs/exp2/selective_retrieval.png
  - outputs/exp2/metrics.json
"""

import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from PIL import Image, ImageDraw, ImageFilter
from scipy.stats import spearmanr
from tqdm import tqdm
from transformers import CLIPProcessor

# Import official HfPCMEPPModel and tokenize from ../pcmepp
REPO_ROOT = Path(__file__).resolve().parent.parent
PCMEPP_DIR = REPO_ROOT / "pcmepp"
if str(PCMEPP_DIR) not in sys.path:
    sys.path.insert(0, str(PCMEPP_DIR))

from hf_models import HfPCMEPPModel, tokenize


# Curated pairs of (specific caption, generic caption) for Part A1
TEXT_SPECIFICITY_PAIRS = [
    (
        "A red double-decker bus parked next to Big Ben in London",
        "A vehicle on a street",
    ),
    (
        "Two tabby cats sleeping side by side on a pink sofa with TV remotes",
        "Animals resting indoors",
    ),
    (
        "A snowboarder in a blue jacket doing a mid-air grab above a snowy mountain",
        "A person doing a sport outside",
    ),
    (
        "A pepperoni pizza with melted mozzarella and fresh basil on a wooden table",
        "Food on a surface",
    ),
    (
        "A golden retriever catching a yellow frisbee on a sunny green lawn",
        "A pet playing in a park",
    ),
    (
        "A commercial Boeing airliner flying across a clear blue sky",
        "Something flying in the sky",
    ),
    (
        "A wooden sailboat anchored in a calm turquoise harbor at sunset",
        "A boat on the water",
    ),
    (
        "A chef slicing fresh carrots on a wooden cutting board in a restaurant kitchen",
        "Someone preparing a meal",
    ),
]

# Official 80 CLIP ImageNet prompt templates (Appendix C.6 of the PCME++ paper)
CLIP_80_PROMPTS = [
    "a photo of a {}.", "a bad photo of a {}.", "a photo of many {}.",
    "a sculpture of a {}.", "a photo of the hard to see {}.",
    "a low resolution photo of the {}.", "a rendering of a {}.",
    "graffiti of a {}.", "a bad photo of the {}.", "a cropped photo of the {}.",
    "a tattoo of a {}.", "the embroidered {}.", "a photo of a hard to see {}.",
    "a bright photo of a {}.", "a photo of a clean {}.", "a photo of a dirty {}.",
    "a dark photo of the {}.", "a drawing of a {}.", "a photo of my {}.",
    "the plastic {}.", "a photo of the cool {}.", "a close-up photo of a {}.",
    "a black and white photo of the {}.", "a painting of the {}.",
    "a painting of a {}.", "a pixelated photo of the {}.",
    "a sculpture of the {}.", "a bright photo of the {}.",
    "a cropped photo of a {}.", "a plastic {}.", "a photo of the dirty {}.",
    "a jpeg corrupted photo of a {}.", "a blurry photo of the {}.",
    "a photo of the {}.", "a good photo of the {}.", "a rendering of the {}.",
    "a {} in a video game.", "a photo of one {}.", "a doodle of a {}.",
    "a close-up photo of the {}.", "the origami {}.", "the {} in a video game.",
    "a sketch of a {}.", "a doodle of the {}.", "a origami {}.",
    "a low resolution photo of a {}.", "the toy {}.", "a rendition of the {}.",
    "a photo of the clean {}.", "a photo of a large {}.", "a rendition of a {}.",
    "a photo of a nice {}.", "a photo of a weird {}.", "a blurry photo of a {}.",
    "a cartoon {}.", "art of a {}.", "a sketch of the {}.", "a embroidered {}.",
    "a pixelated photo of a {}.", "itap of the {}.",
    "a jpeg corrupted photo of the {}.", "a good photo of a {}.",
    "a plushie {}.", "a photo of the nice {}.", "a photo of the small {}.",
    "a photo of the weird {}.", "the cartoon {}.", "art of the {}.",
    "a drawing of the {}.", "a photo of the large {}.",
    "a black and white photo of a {}.", "the plushie {}.",
    "a dark photo of a {}.", "itap of a {}.", "graffiti of the {}.",
    "a toy {}.", "itap of my {}.", "a photo of a cool {}.",
    "a photo of a small {}.", "a tattoo of the {}.",
]

# Built-in 40-pair COCO val2017 benchmark for Part C (smoother Risk-Coverage curve)
MINI_COCO_BENCHMARK = [
    ("http://images.cocodataset.org/val2017/000000039769.jpg", "Two cats sleeping on a pink couch next to remote controls"),
    ("http://images.cocodataset.org/val2017/000000397133.jpg", "A man cooking in a restaurant kitchen near a sink"),
    ("http://images.cocodataset.org/val2017/000000037777.jpg", "A clean modern kitchen with wooden cabinets and bowls of fruit"),
    ("http://images.cocodataset.org/val2017/000000252219.jpg", "A person walking on a city sidewalk carrying a shopping bag"),
    ("http://images.cocodataset.org/val2017/000000087038.jpg", "A young man riding a skateboard at a skatepark"),
    ("http://images.cocodataset.org/val2017/000000174482.jpg", "A bicycle parked on a city street next to cars"),
    ("http://images.cocodataset.org/val2017/000000403385.jpg", "A small bathroom with a white toilet and sink"),
    ("http://images.cocodataset.org/val2017/000000006818.jpg", "A bathroom with a toilet and tiled floor"),
    ("http://images.cocodataset.org/val2017/000000480985.jpg", "A sleek black motorcycle parked on display"),
    ("http://images.cocodataset.org/val2017/000000458054.jpg", "A row of white toilets lined up outdoors on the grass"),
    ("http://images.cocodataset.org/val2017/000000331352.jpg", "A toilet in a small tiled bathroom"),
    ("http://images.cocodataset.org/val2017/000000296649.jpg", "A traffic light hanging over a busy intersection"),
    ("http://images.cocodataset.org/val2017/000000386912.jpg", "A black and white dog sitting on a grassy field"),
    ("http://images.cocodataset.org/val2017/000000502136.jpg", "A green double-decker bus driving on a city street"),
    ("http://images.cocodataset.org/val2017/000000491497.jpg", "A cozy living room with a fireplace and wooden furniture"),
    ("http://images.cocodataset.org/val2017/000000184791.jpg", "A bowl of fresh broccoli and vegetables on a table"),
    ("http://images.cocodataset.org/val2017/000000348881.jpg", "A large passenger airplane parked on an airport tarmac"),
    ("http://images.cocodataset.org/val2017/000000289393.jpg", "A giraffe standing in an enclosure near trees"),
    ("http://images.cocodataset.org/val2017/000000522713.jpg", "A surfer riding a wave in the ocean"),
    ("http://images.cocodataset.org/val2017/000000181666.jpg", "A train traveling along tracks in the countryside"),
    ("http://images.cocodataset.org/val2017/000000000139.jpg", "A living room with a television, dining table, and potted plants"),
    ("http://images.cocodataset.org/val2017/000000000285.jpg", "A large brown bear looking toward the camera in a grassy area"),
    ("http://images.cocodataset.org/val2017/000000000632.jpg", "A bedroom with a neatly made bed, bookshelf, and large window"),
    ("http://images.cocodataset.org/val2017/000000000724.jpg", "A red stop sign on a street corner"),
    ("http://images.cocodataset.org/val2017/000000000776.jpg", "Three teddy bears sitting together on a bed"),
    ("http://images.cocodataset.org/val2017/000000000785.jpg", "A person skiing down a snowy mountain slope"),
    ("http://images.cocodataset.org/val2017/000000000802.jpg", "A stainless steel refrigerator in a home kitchen"),
    ("http://images.cocodataset.org/val2017/000000000872.jpg", "Two baseball players running on a baseball field during a game"),
    ("http://images.cocodataset.org/val2017/000000000885.jpg", "A tennis player swinging a racket on a court"),
    ("http://images.cocodataset.org/val2017/000000001000.jpg", "A group of people standing together on a tennis court"),
    ("http://images.cocodataset.org/val2017/000000001268.jpg", "People sitting near boats along a riverfront promenade"),
    ("http://images.cocodataset.org/val2017/000000001296.jpg", "A woman holding a cell phone while looking down"),
    ("http://images.cocodataset.org/val2017/000000001353.jpg", "A group of people seated around a table having a meal"),
    ("http://images.cocodataset.org/val2017/000000001425.jpg", "A plate with a sandwich and french fries on a restaurant table"),
    ("http://images.cocodataset.org/val2017/000000001490.jpg", "A person windsurfing on the ocean waves"),
    ("http://images.cocodataset.org/val2017/000000001503.jpg", "A desk with a laptop computer and monitor"),
    ("http://images.cocodataset.org/val2017/000000001532.jpg", "Traffic moving along a multi-lane highway under an overpass"),
    ("http://images.cocodataset.org/val2017/000000001584.jpg", "A red double-decker bus driving down a street"),
    ("http://images.cocodataset.org/val2017/000000001675.jpg", "A close-up of a cat sitting next to a laptop keyboard"),
    ("http://images.cocodataset.org/val2017/000000001761.jpg", "Two passenger airplanes flying through a cloudy sky"),
]


def load_image(source: str, cache_dir: Path) -> Image.Image:
    """Load an image from a local path or URL (with local disk caching)."""
    if source.startswith("http://") or source.startswith("https://"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        fname = cache_dir / Path(source).name
        if fname.exists():
            return Image.open(fname).convert("RGB")
        resp = requests.get(source, timeout=15)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img.save(fname)
        return img
    return Image.open(source).convert("RGB")


@torch.no_grad()
def encode_texts(model, texts: list[str], device: str, batch_size: int = 64):
    all_mu, all_logvar = [], []
    for i in range(0, len(texts), batch_size):
        tokens = tokenize(texts[i : i + batch_size]).to(device)
        out = model(texts=tokens)
        all_mu.append(out["text_features"].cpu())
        all_logvar.append(out["text_stds"].cpu())
    mu = torch.cat(all_mu, dim=0)
    logvar = torch.cat(all_logvar, dim=0)
    sigma2_l1 = torch.exp(logvar).sum(dim=-1)
    return mu, logvar, sigma2_l1


@torch.no_grad()
def encode_images(model, processor, images: list[Image.Image], device: str, batch_size: int = 32):
    all_mu, all_logvar = [], []
    for i in range(0, len(images), batch_size):
        inputs = processor(images=images[i : i + batch_size], return_tensors="pt")
        px = inputs["pixel_values"].to(device)
        out = model(images=px)
        all_mu.append(out["image_features"].cpu())
        all_logvar.append(out["image_stds"].cpu())
    mu = torch.cat(all_mu, dim=0)
    logvar = torch.cat(all_logvar, dim=0)
    sigma2_l1 = torch.exp(logvar).sum(dim=-1)
    return mu, logvar, sigma2_l1


def run_part_a1_text_specificity(model, device: str, out_dir: Path):
    print("\n[Part A1] Text Specificity Test (Specific vs. Generic Captions)...")
    specific_texts = [p[0] for p in TEXT_SPECIFICITY_PAIRS]
    generic_texts = [p[1] for p in TEXT_SPECIFICITY_PAIRS]

    _, _, spec_unc = encode_texts(model, specific_texts, device)
    _, _, gen_unc = encode_texts(model, generic_texts, device)

    spec_np = spec_unc.numpy()
    gen_np = gen_unc.numpy()

    wins = int((gen_np > spec_np).sum())
    print(f"  Generic > Specific uncertainty in {wins}/{len(spec_np)} pairs")
    records = []
    for i, (s_txt, g_txt) in enumerate(TEXT_SPECIFICITY_PAIRS):
        print(f"   [{i+1}] Specific ({spec_np[i]:.4f}): {s_txt[:52]}...")
        print(f"       Generic  ({gen_np[i]:.4f}): {g_txt}")
        records.append({
            "specific": s_txt,
            "generic": g_txt,
            "specific_sigma2_l1": float(spec_np[i]),
            "generic_sigma2_l1": float(gen_np[i]),
        })

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    y = np.arange(len(TEXT_SPECIFICITY_PAIRS))
    h = 0.36
    short_labels = [f"Pair {i+1}: {g}" for i, g in enumerate(generic_texts)]

    ax.barh(y - h / 2, spec_np, h, label="Specific (Longer) Caption", color="#2a9d8f")
    ax.barh(y + h / 2, gen_np, h, label="Generic (Shorter) Caption", color="#e76f51")
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Predicted Text Uncertainty $\\|\\sigma_t^2\\|_1$", fontsize=11)
    ax.set_title(
        f"Part A1 (Limitation Check): Specific vs. Generic Captions ({wins}/{len(spec_np)} Generic > Specific)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "text_specificity.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "generic_higher_count": wins,
        "total_pairs": len(spec_np),
        "mean_specific_sigma2_l1": float(spec_np.mean()),
        "mean_generic_sigma2_l1": float(gen_np.mean()),
        "pairs": records,
    }


def run_part_a2_prompt_uncertainty(model, device: str, out_dir: Path, class_name: str = "cat"):
    """Replicates Section 3.5 / Fig. C.4: rank the 80 CLIP prompts by predicted uncertainty."""
    print(f"\n[Part A2] CLIP 80-Prompt Uncertainty Ranking (class='{class_name}')...")
    prompts = [tpl.format(class_name) for tpl in CLIP_80_PROMPTS]
    _, _, unc = encode_texts(model, prompts, device)
    unc_np = unc.numpy()

    order = np.argsort(unc_np)
    most_certain = [(prompts[i], float(unc_np[i])) for i in order[:8]]
    most_uncertain = [(prompts[i], float(unc_np[i])) for i in order[-8:][::-1]]

    print("  Top-5 Most CERTAIN prompts:")
    for p, v in most_certain[:5]:
        print(f"    {v:.5f} | {p}")
    print("  Top-5 Most UNCERTAIN prompts:")
    for p, v in most_uncertain[:5]:
        print(f"    {v:.5f} | {p}")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160)

    # Left: 8 most certain vs 8 most uncertain
    c_labels = [p for p, _ in most_certain]
    c_vals = [v for _, v in most_certain]
    u_labels = [p for p, _ in most_uncertain]
    u_vals = [v for _, v in most_uncertain]

    axes[0].barh(range(len(c_labels)), c_vals, color="#2a9d8f")
    axes[0].set_yticks(range(len(c_labels)))
    axes[0].set_yticklabels(c_labels, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(min(c_vals) * 0.96, max(u_vals) * 1.02)
    axes[0].set_xlabel("$\\|\\sigma_t^2\\|_1$")
    axes[0].set_title(f"8 Most CERTAIN Prompts ('{class_name}')", fontsize=11, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.3)

    axes[1].barh(range(len(u_labels)), u_vals, color="#e76f51")
    axes[1].set_yticks(range(len(u_labels)))
    axes[1].set_yticklabels(u_labels, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(min(c_vals) * 0.96, max(u_vals) * 1.02)
    axes[1].set_xlabel("$\\|\\sigma_t^2\\|_1$")
    axes[1].set_title(f"8 Most UNCERTAIN Prompts ('{class_name}')", fontsize=11, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Part A2: Automatic Prompt-Filtering Signal (80 CLIP Prompts Ranked by $\\|\\sigma_t^2\\|_1$, Paper §3.5)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "prompt_uncertainty.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "class_name": class_name,
        "min_sigma2_l1": float(unc_np.min()),
        "max_sigma2_l1": float(unc_np.max()),
        "most_certain_top8": [{"prompt": p, "sigma2_l1": v} for p, v in most_certain],
        "most_uncertain_top8": [{"prompt": p, "sigma2_l1": v} for p, v in most_uncertain],
    }


def apply_center_occlusion(img: Image.Image, ratio: float) -> Image.Image:
    if ratio <= 0:
        return img.copy()
    out = img.copy()
    w, h = out.size
    side_w, side_h = int(w * np.sqrt(ratio)), int(h * np.sqrt(ratio))
    x0, y0 = (w - side_w) // 2, (h - side_h) // 2
    draw = ImageDraw.Draw(out)
    draw.rectangle([x0, y0, x0 + side_w, y0 + side_h], fill=(0, 0, 0))
    return out


def apply_mixup(img1: Image.Image, img2: Image.Image, lam: float) -> Image.Image:
    img2_resized = img2.resize(img1.size)
    return Image.blend(img2_resized, img1, alpha=float(lam))


def run_part_b_visual_degradation(model, processor, device: str, out_dir: Path, n_eval_imgs: int = 8):
    """
    Runs Blur, Occlusion, and Mixup across multiple images (mean +/- std) to verify
    whether OOD visual corruption systematically drops ||sigma_v^2||_1 (OOD overconfidence).
    """
    print(f"\n[Part B] Visual Degradation Stress Test (averaged over {n_eval_imgs} images)...")
    cache_dir = out_dir / "cache_images"
    imgs = []
    for src, _ in MINI_COCO_BENCHMARK[: max(n_eval_imgs + 2, 10)]:
        try:
            imgs.append(load_image(src, cache_dir))
        except Exception:
            continue
        if len(imgs) >= n_eval_imgs + 1:
            break

    base_imgs = imgs[:n_eval_imgs]
    partner_imgs = imgs[1 : n_eval_imgs + 1]

    blur_radii = [0, 2, 4, 8, 12, 16]
    occ_ratios = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75]
    mix_lambdas = [1.0, 0.85, 0.70, 0.50, 0.30, 0.15, 0.0]

    blur_curves, occ_curves, mix_curves = [], [], []
    for img1, img2 in zip(base_imgs, partner_imgs):
        b_imgs = [img1.filter(ImageFilter.GaussianBlur(radius=r)) if r > 0 else img1 for r in blur_radii]
        o_imgs = [apply_center_occlusion(img1, r) for r in occ_ratios]
        m_imgs = [apply_mixup(img1, img2, lam) for lam in mix_lambdas]

        _, _, b_u = encode_images(model, processor, b_imgs, device)
        _, _, o_u = encode_images(model, processor, o_imgs, device)
        _, _, m_u = encode_images(model, processor, m_imgs, device)

        blur_curves.append(b_u.numpy())
        occ_curves.append(o_u.numpy())
        mix_curves.append(m_u.numpy())

    blur_arr = np.stack(blur_curves, axis=0)
    occ_arr = np.stack(occ_curves, axis=0)
    mix_arr = np.stack(mix_curves, axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=160)

    def _plot_band(ax, x, arr, color, marker, title, xlabel):
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        ax.plot(x, mean, marker=marker, linewidth=2.2, color=color, label="Mean")
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, label="$\\pm 1$ std")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(True, linestyle="--", alpha=0.3)

    _plot_band(axes[0], blur_radii, blur_arr, "#264653", "o", "Gaussian Blur (OOD Drop)", "Blur Radius (px)")
    axes[0].set_ylabel("Visual Uncertainty $\\|\\sigma_v^2\\|_1$")
    axes[0].legend(fontsize=8.5)

    _plot_band(
        axes[1],
        [r * 100 for r in occ_ratios],
        occ_arr,
        "#e76f51",
        "s",
        "Center Occlusion (OOD Drop)",
        "Occluded Area (%)",
    )

    _plot_band(
        axes[2],
        mix_lambdas,
        mix_arr,
        "#2a9d8f",
        "^",
        "Image Mixup ($\\lambda I_1 + (1-\\lambda) I_2$)",
        "Mixing Ratio $\\lambda$",
    )
    axes[2].axvline(0.5, linestyle=":", color="gray", label="Max Mix ($\\lambda=0.5$)")
    axes[2].legend(fontsize=8.5)

    fig.suptitle(
        f"Part B (Limitation Check): Visual Degradation vs. $\\|\\sigma_v^2\\|_1$ (Mean $\\pm$ Std, N={len(base_imgs)} Images)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "visual_degradation.png", bbox_inches="tight")
    plt.close(fig)

    print(f"  Blur (0 -> 16px) mean:     {blur_arr.mean(0)[0]:.4f} -> {blur_arr.mean(0)[-1]:.4f}")
    print(f"  Occlusion (0 -> 75%) mean: {occ_arr.mean(0)[0]:.4f} -> {occ_arr.mean(0)[-1]:.4f}")
    print(f"  Mixup (1.0 -> 0.5) mean:   {mix_arr.mean(0)[0]:.4f} -> {mix_arr.mean(0)[3]:.4f}")

    return {
        "num_images": len(base_imgs),
        "blur_radii": blur_radii,
        "blur_mean": blur_arr.mean(0).tolist(),
        "blur_std": blur_arr.std(0).tolist(),
        "occlusion_ratios": occ_ratios,
        "occlusion_mean": occ_arr.mean(0).tolist(),
        "occlusion_std": occ_arr.std(0).tolist(),
        "mixup_lambdas": mix_lambdas,
        "mixup_mean": mix_arr.mean(0).tolist(),
        "mixup_std": mix_arr.std(0).tolist(),
    }


def load_retrieval_pairs(args, cache_dir: Path):
    """Loads (image, caption) pairs from COCO val, a custom JSON, or the built-in 40-pair benchmark."""
    if args.coco_dir and args.coco_ann:
        with open(args.coco_ann, "r") as f:
            coco = json.load(f)
        id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}
        seen = set()
        pairs = []
        for ann in coco["annotations"]:
            iid = ann["image_id"]
            if iid in seen or iid not in id_to_file:
                continue
            seen.add(iid)
            img_path = Path(args.coco_dir) / id_to_file[iid]
            if img_path.exists():
                pairs.append((str(img_path), ann["caption"]))
            if len(pairs) >= args.max_samples:
                break
        print(f"  Loaded {len(pairs)} COCO image-caption pairs from {args.coco_dir}")
        return pairs

    if args.pairs_json:
        with open(args.pairs_json, "r") as f:
            raw = json.load(f)
        pairs = [(item["image"], item["caption"]) for item in raw[: args.max_samples]]
        print(f"  Loaded {len(pairs)} custom image-caption pairs from {args.pairs_json}")
        return pairs

    print(f"  Using built-in COCO val2017 benchmark ({len(MINI_COCO_BENCHMARK)} pairs).")
    return MINI_COCO_BENCHMARK


def compute_csd_similarity(v_mu, v_logvar, t_mu, t_logvar):
    """Exact PCME++ negative CSD similarity: -(||mu_v - mu_t||^2 + ||sigma_v^2||_1 + ||sigma_t^2||_1)."""
    mu_dist = 2.0 - 2.0 * (v_mu @ t_mu.T)
    v_sig = torch.exp(v_logvar).sum(dim=-1, keepdim=True)
    t_sig = torch.exp(t_logvar).sum(dim=-1).unsqueeze(0)
    return -(mu_dist + v_sig + t_sig)


def selective_r1_curve(sim_matrix: np.ndarray, query_unc: np.ndarray, reject_fracs: list[float]):
    N = sim_matrix.shape[0]
    top1_pred = np.argmax(sim_matrix, axis=1)
    correct = (top1_pred == np.arange(N)).astype(np.float32)

    order = np.argsort(query_unc)
    recalls = []
    for p in reject_fracs:
        keep = max(1, int(round(N * (1.0 - p))))
        recalls.append(float(correct[order[:keep]].mean() * 100.0))

    rho, pval = spearmanr(query_unc, correct)
    return recalls, float(rho) if not np.isnan(rho) else 0.0, float(pval) if not np.isnan(pval) else 1.0


def run_part_c_selective_retrieval(model, processor, device: str, out_dir: Path, args):
    print("\n[Part C] Selective Retrieval / Risk-Coverage Curve...")
    cache_dir = out_dir / "cache_images"
    pairs = load_retrieval_pairs(args, cache_dir)

    images, captions = [], []
    for src, cap in tqdm(pairs, desc="Loading images"):
        try:
            images.append(load_image(src, cache_dir))
            captions.append(cap)
        except Exception as e:
            print(f"  [Warn] Skipped {src}: {e}")

    v_mu, v_logvar, v_unc = encode_images(model, processor, images, device)
    t_mu, t_logvar, t_unc = encode_texts(model, captions, device)

    csd_sim = compute_csd_similarity(v_mu, v_logvar, t_mu, t_logvar).numpy()
    mean_sim = (v_mu @ t_mu.T).numpy()

    # Quantify how often CSD actually changes top-1 vs Mean-only (connects directly to Gap 1!)
    i2t_rank_diff = float((np.argmax(csd_sim, axis=1) != np.argmax(mean_sim, axis=1)).mean() * 100.0)
    t2i_rank_diff = float((np.argmax(csd_sim.T, axis=1) != np.argmax(mean_sim.T, axis=1)).mean() * 100.0)
    mu_dist_std = float((2.0 - 2.0 * mean_sim).std())
    v_sig_std = float(v_unc.numpy().std())
    t_sig_std = float(t_unc.numpy().std())

    reject_fracs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    i2t_csd, i2t_rho, _ = selective_r1_curve(csd_sim, v_unc.numpy(), reject_fracs)
    i2t_mean, _, _ = selective_r1_curve(mean_sim, v_unc.numpy(), reject_fracs)
    t2i_csd, t2i_rho, _ = selective_r1_curve(csd_sim.T, t_unc.numpy(), reject_fracs)
    t2i_mean, _, _ = selective_r1_curve(mean_sim.T, t_unc.numpy(), reject_fracs)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=160)
    x_pct = [f * 100 for f in reject_fracs]

    axes[0].plot(x_pct, i2t_csd, marker="o", linewidth=2.4, label="PCME++ (CSD)", color="#2a9d8f")
    axes[0].plot(x_pct, i2t_mean, marker="s", linestyle="--", linewidth=1.8, label="Mean-only ($\\mu$)", color="#264653")
    axes[0].set_title(
        f"Image-to-Text Selective Retrieval ($\\rho$={i2t_rho:.2f})\nTop-1 differs CSD vs $\\mu$: {i2t_rank_diff:.1f}%",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Rejected Most-Uncertain Queries (%)")
    axes[0].set_ylabel("Recall@1 (%)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(x_pct, t2i_csd, marker="o", linewidth=2.4, label="PCME++ (CSD)", color="#e76f51")
    axes[1].plot(x_pct, t2i_mean, marker="s", linestyle="--", linewidth=1.8, label="Mean-only ($\\mu$)", color="#264653")
    axes[1].set_title(
        f"Text-to-Image Selective Retrieval ($\\rho$={t2i_rho:.2f})\nTop-1 differs CSD vs $\\mu$: {t2i_rank_diff:.1f}%",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("Rejected Most-Uncertain Queries (%)")
    axes[1].set_ylabel("Recall@1 (%)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Part C: Uncertainty-Based Query Rejection (N={len(images)} pairs | std($\\mu$-dist)={mu_dist_std:.3f} vs std($\\sigma^2$)={t_sig_std:.4f})",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "selective_retrieval.png", bbox_inches="tight")
    plt.close(fig)

    print(f"  I2T R@1 (0% -> 50% rejected): {i2t_csd[0]:.1f}% -> {i2t_csd[-1]:.1f}% (Spearman rho={i2t_rho:.3f})")
    print(f"  T2I R@1 (0% -> 50% rejected): {t2i_csd[0]:.1f}% -> {t2i_csd[-1]:.1f}% (Spearman rho={t2i_rho:.3f})")
    print(f"  Scale check: std(mu_dist)={mu_dist_std:.4f}, std(v_sig2)={v_sig_std:.4f}, std(t_sig2)={t_sig_std:.4f}")
    print(f"  Top-1 changed by sigma^2: I2T={i2t_rank_diff:.1f}%, T2I={t2i_rank_diff:.1f}%")

    return {
        "num_pairs": len(images),
        "reject_fracs": reject_fracs,
        "i2t_csd_r1": i2t_csd,
        "i2t_mean_r1": i2t_mean,
        "i2t_spearman_rho": i2t_rho,
        "i2t_top1_changed_by_sigma_pct": i2t_rank_diff,
        "t2i_csd_r1": t2i_csd,
        "t2i_mean_r1": t2i_mean,
        "t2i_spearman_rho": t2i_rho,
        "t2i_top1_changed_by_sigma_pct": t2i_rank_diff,
        "scale_comparison": {
            "mu_dist_std": mu_dist_std,
            "v_sigma2_l1_std": v_sig_std,
            "t_sigma2_l1_std": t_sig_std,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Experiment 2: Pretrained PCME++ Uncertainty Demo")
    parser.add_argument(
        "--model-id",
        type=str,
        default="SanghyukChun/PCMEPP-ViT-B-16-CC3M-12M-RedCaps-256M",
        help="HuggingFace model ID for HfPCMEPPModel",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompt-class", type=str, default="cat", help="Class name for Part A2 CLIP 80-prompt test")
    parser.add_argument("--n-degrade-imgs", type=int, default=8, help="Number of images to average in Part B")
    parser.add_argument("--coco-dir", type=str, default=None, help="Optional path to COCO val2017 images folder")
    parser.add_argument("--coco-ann", type=str, default=None, help="Optional path to captions_val2017.json")
    parser.add_argument("--pairs-json", type=str, default=None, help="Optional JSON list of {image, caption}")
    parser.add_argument("--max-samples", type=int, default=500, help="Max pairs for Part C when using COCO/custom")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "outputs" / "exp2"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Exp 2] Loading CLIPProcessor and HfPCMEPPModel ({args.model_id}) on {args.device}...")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    model = HfPCMEPPModel.from_pretrained(args.model_id).to(args.device)
    model.eval()

    results = {
        "model_id": args.model_id,
        "part_a1_text_specificity": run_part_a1_text_specificity(model, args.device, out_dir),
        "part_a2_prompt_uncertainty": run_part_a2_prompt_uncertainty(
            model, args.device, out_dir, class_name=args.prompt_class
        ),
        "part_b_visual_degradation": run_part_b_visual_degradation(
            model, processor, args.device, out_dir, n_eval_imgs=args.n_degrade_imgs
        ),
        "part_c_selective_retrieval": run_part_c_selective_retrieval(model, processor, args.device, out_dir, args),
    }

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Exp 2] Done! Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
