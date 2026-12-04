#!/usr/bin/env python3
"""
Experiment 1: 2D Toy Experiment (Appendix A.2 Replication)
==========================================================
Compares four cross-modal / metric-learning objectives on a synthetic 2D dataset
with 3 classes and 30% ambiguous ("confusing") boundary samples:
  1. PCME++ (Closed-Form Sampled Distance, CSD)
  2. Wasserstein-2 Distance (W2)
  3. VSE++ with Hardest Negative Mining (HNM Triplet Loss)
  4. VSE with Sum of Triplets (SUM Triplet Loss)

Produces:
  - outputs/exp1/toy_2d_comparison.png  (4-panel scatter plot; circle area ~ sigma^2)
  - outputs/exp1/toy_2d_uncertainty.png (Certain vs. Uncertain sigma^2 distribution)
  - outputs/exp1/toy_2d_animation.gif   (Optional: training convergence animation)
  - outputs/exp1/metrics.json           (Quantitative summary for slides)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow importing official PCME++ loss from ../pcmepp
REPO_ROOT = Path(__file__).resolve().parent.parent
PCMEPP_DIR = REPO_ROOT / "pcmepp"
if str(PCMEPP_DIR) not in sys.path:
    sys.path.insert(0, str(PCMEPP_DIR))

try:
    from pcmepp.criterions.pcmepp import ClosedFormSampledDistanceLoss
    HAS_OFFICIAL_CRITERION = True
except Exception:
    HAS_OFFICIAL_CRITERION = False


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_toy_dataset(
    n_per_class: int = 500,
    ambiguous_ratio: float = 0.30,
    seed: int = 42,
):
    """
    Replicates Appendix A.2 of PCME++:
      - 3 classes with fixed well-separated 2D centroids
      - 500 samples per class (1,500 total)
      - 30% (150 per class, 450 total) are "confusing" samples that belong to
        two classes simultaneously: (0, 1), (1, 2), or (2, 0).
      - Initial mu ~ centroid + 0.1 * N(0, I)
      - Initial log_sigma^2 ~ U(-1.5, 1.5)
    """
    set_seed(seed)
    # Place 3 class centroids on an equilateral triangle for clean visualization
    angles = np.array([np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3])
    centroids = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 1.2

    n_amb = int(n_per_class * ambiguous_ratio)
    n_cert = n_per_class - n_amb

    mu_list = []
    primary_labels = []
    secondary_labels = []
    is_ambiguous = []

    for c in range(3):
        # Certain samples
        mu_c = centroids[c] + 0.1 * np.random.randn(n_cert, 2)
        mu_list.append(mu_c)
        primary_labels.append(np.full(n_cert, c, dtype=np.int64))
        secondary_labels.append(np.full(n_cert, c, dtype=np.int64))
        is_ambiguous.append(np.zeros(n_cert, dtype=bool))

        # Ambiguous samples between class c and (c + 1) % 3
        c_next = (c + 1) % 3
        mid = 0.5 * (centroids[c] + centroids[c_next])
        mu_a = mid + 0.15 * np.random.randn(n_amb, 2)
        mu_list.append(mu_a)
        primary_labels.append(np.full(n_amb, c, dtype=np.int64))
        secondary_labels.append(np.full(n_amb, c_next, dtype=np.int64))
        is_ambiguous.append(np.ones(n_amb, dtype=bool))

    mu_init = np.concatenate(mu_list, axis=0).astype(np.float32)
    primary_labels = np.concatenate(primary_labels, axis=0)
    secondary_labels = np.concatenate(secondary_labels, axis=0)
    is_ambiguous = np.concatenate(is_ambiguous, axis=0)
    logvar_init = np.random.uniform(-1.5, 1.5, size=mu_init.shape).astype(np.float32)

    return {
        "mu_init": mu_init,
        "logvar_init": logvar_init,
        "primary_labels": primary_labels,
        "secondary_labels": secondary_labels,
        "is_ambiguous": is_ambiguous,
    }


def sample_dynamic_labels(primary_labels, secondary_labels, is_ambiguous, rng):
    """For ambiguous samples, randomly assign either primary or secondary class."""
    labels = primary_labels.copy()
    flip = (rng.rand(len(labels)) < 0.5) & is_ambiguous
    labels[flip] = secondary_labels[flip]
    return labels


def triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.2, hard_negative: bool = True):
    """Pairwise triplet loss with either Hardest Negative Mining (HNM) or SUM."""
    # Euclidean distance matrix
    dist = torch.cdist(emb, emb, p=2)
    same = labels.unsqueeze(1) == labels.unsqueeze(0)
    diff = ~same
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos_mask = same & ~eye

    losses = []
    for i in range(len(labels)):
        pos_dists = dist[i][pos_mask[i]]
        neg_dists = dist[i][diff[i]]
        if len(pos_dists) == 0 or len(neg_dists) == 0:
            continue
        if hard_negative:
            hardest_pos = pos_dists.max()
            hardest_neg = neg_dists.min()
            losses.append(F.relu(hardest_pos - hardest_neg + margin))
        else:
            # All-pairs triplet sum (averaged for stability)
            tri = F.relu(pos_dists.unsqueeze(1) - neg_dists.unsqueeze(0) + margin)
            losses.append(tri.mean())

    if not losses:
        return torch.tensor(0.0, device=emb.device, requires_grad=True)
    return torch.stack(losses).mean()


def train_method(
    method: str,
    data: dict,
    epochs: int = 500,
    batch_size: int = 128,
    lr: float = 0.02,
    vib_beta: float = 1e-4,
    snapshot_epochs=None,
    device: str = "cpu",
    seed: int = 42,
):
    """
    Directly optimizes 2D embeddings (mu, logvar) under the chosen objective:
      - 'csd'   : PCME++ Closed-Form Sampled Distance
      - 'wdist' : Wasserstein-2 Distance
      - 'hnm'   : Deterministic Triplet Loss with Hardest Negative Mining
      - 'sum'   : Deterministic Triplet Loss (SUM)
    """
    set_seed(seed)
    rng = np.random.RandomState(seed)

    N = len(data["mu_init"])
    mu = nn.Parameter(torch.tensor(data["mu_init"], device=device))
    logvar = nn.Parameter(torch.tensor(data["logvar_init"], device=device))

    is_prob = method in ("csd", "wdist")
    if is_prob:
        if HAS_OFFICIAL_CRITERION:
            criterion = ClosedFormSampledDistanceLoss(
                init_shift=5.0,
                init_negative_scale=5.0,
                vib_beta=vib_beta,
                smoothness_alpha=0.0,
                prob_distance=method,
            ).to(device)
        else:
            criterion = _FallbackProbLoss(prob_distance=method, vib_beta=vib_beta).to(device)
        params = [mu, logvar] + list(criterion.parameters())
    else:
        criterion = None
        params = [mu]

    optimizer = torch.optim.Adam(params, lr=lr)
    snapshots = {}
    snapshot_epochs = set(snapshot_epochs or [])

    for epoch in range(1, epochs + 1):
        # Re-sample noisy/ambiguous labels each epoch to simulate inherent ambiguity
        epoch_labels = sample_dynamic_labels(
            data["primary_labels"], data["secondary_labels"], data["is_ambiguous"], rng
        )
        perm = rng.permutation(N)

        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) < 4:
                continue
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            y = torch.tensor(epoch_labels[idx], dtype=torch.long, device=device)

            optimizer.zero_grad()
            if is_prob:
                emb = {"mean": mu[idx_t], "std": logvar[idx_t]}
                matched = (y.unsqueeze(1) == y.unsqueeze(0)).float()
                loss, _ = criterion(emb, emb, matched=matched)
            else:
                loss = triplet_loss(mu[idx_t], y, margin=0.3, hard_negative=(method == "hnm"))
            loss.backward()
            optimizer.step()

            # Clamp logvar slightly for numerical cleanliness in 2D toy space
            if is_prob:
                with torch.no_grad():
                    logvar.clamp_(-6.0, 4.0)

        if epoch in snapshot_epochs:
            snapshots[epoch] = {
                "mu": mu.detach().cpu().numpy().copy(),
                "sigma2": torch.exp(logvar).detach().cpu().numpy().sum(axis=-1).copy()
                if is_prob
                else np.ones(N, dtype=np.float32),
            }

    final_mu = mu.detach().cpu().numpy().copy()
    final_sigma2 = (
        torch.exp(logvar).detach().cpu().numpy().sum(axis=-1).copy()
        if is_prob
        else np.ones(N, dtype=np.float32)
    )

    is_amb = data["is_ambiguous"]
    cert_mean = float(final_sigma2[~is_amb].mean())
    amb_mean = float(final_sigma2[is_amb].mean())
    ratio = amb_mean / max(cert_mean, 1e-8)

    # Measure cluster separation (kNN accuracy on certain points)
    cert_mu = final_mu[~is_amb]
    cert_y = data["primary_labels"][~is_amb]
    dists = np.linalg.norm(cert_mu[:, None, :] - cert_mu[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    nn_idx = np.argmin(dists, axis=1)
    cert_nn_acc = float((cert_y[nn_idx] == cert_y).mean())

    return {
        "method": method,
        "mu": final_mu,
        "sigma2": final_sigma2,
        "certain_sigma2_mean": cert_mean,
        "uncertain_sigma2_mean": amb_mean,
        "uncertainty_ratio": ratio,
        "certain_1nn_acc": cert_nn_acc,
        "snapshots": snapshots,
    }


class _FallbackProbLoss(nn.Module):
    """Exact fallback matching pcmepp/criterions/pcmepp.py if official module isn't importable."""

    def __init__(self, prob_distance="csd", vib_beta=1e-4):
        super().__init__()
        self.prob_distance = prob_distance
        self.vib_beta = vib_beta
        self.shift = nn.Parameter(torch.tensor([5.0]))
        self.negative_scale = nn.Parameter(torch.tensor([5.0]))
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, emb1, emb2, matched):
        mu1, lv1 = emb1["mean"], emb1["std"]
        mu2, lv2 = emb2["mean"], emb2["std"]
        mu_pdist = ((mu1.unsqueeze(1) - mu2.unsqueeze(0)) ** 2).sum(-1)
        if self.prob_distance == "csd":
            sig_pdist = (torch.exp(lv1).unsqueeze(1) + torch.exp(lv2).unsqueeze(0)).sum(-1)
        else:
            sig_pdist = ((torch.exp(lv1 / 2).unsqueeze(1) - torch.exp(lv2 / 2).unsqueeze(0)) ** 2).sum(-1)
        logits = -self.negative_scale * (mu_pdist + sig_pdist) + self.shift
        loss = 2.0 * self.bce(logits, matched)
        if self.vib_beta > 0:
            kl1 = -0.5 * (1 + lv1 - mu1.pow(2) - lv1.exp()).mean()
            kl2 = -0.5 * (1 + lv2 - mu2.pow(2) - lv2.exp()).mean()
            loss = loss + self.vib_beta * (kl1 + kl2)
        return loss, {}


def _point_colors(data):
    """Colors: Red/Green/Blue for certain classes; Orange/Purple/Cyan for ambiguous pairs."""
    colors = np.empty(len(data["primary_labels"]), dtype=object)
    cert_palette = {0: "#e63946", 1: "#2a9d8f", 2: "#457b9d"}
    amb_palette = {(0, 1): "#f4a261", (1, 2): "#9b5de5", (2, 0): "#00bbf9"}
    for i in range(len(colors)):
        if not data["is_ambiguous"][i]:
            colors[i] = cert_palette[int(data["primary_labels"][i])]
        else:
            pair = (int(data["primary_labels"][i]), int(data["secondary_labels"][i]))
            colors[i] = amb_palette[pair]
    return colors


def plot_comparison(results: dict, data: dict, out_path: Path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), dpi=160)
    titles = {
        "hnm": "VSE++ (HNM Triplet)",
        "sum": "VSE (SUM Triplet)",
        "wdist": "Wasserstein-2 (W2)",
        "csd": "PCME++ (CSD, Ours)",
    }
    colors = _point_colors(data)

    for ax, key in zip(axes, ["hnm", "sum", "wdist", "csd"]):
        res = results[key]
        mu = res["mu"]
        sig2 = res["sigma2"]
        if key in ("csd", "wdist"):
            # Normalize marker area visually so relative variance is clearly visible
            s = 12 + 120 * (sig2 / (np.percentile(sig2, 95) + 1e-8))
        else:
            s = np.full(len(mu), 18.0)

        ax.scatter(mu[:, 0], mu[:, 1], c=colors, s=s, alpha=0.55, edgecolors="none")
        subtitle = (
            f"ratio(unc/cert) = {res['uncertainty_ratio']:.2f}x\n"
            f"1-NN acc = {res['certain_1nn_acc']*100:.1f}%"
            if key in ("csd", "wdist")
            else f"deterministic (no $\\sigma^2$)\n1-NN acc = {res['certain_1nn_acc']*100:.1f}%"
        )
        ax.set_title(f"{titles[key]}\n{subtitle}", fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(True, linestyle="--", alpha=0.2)

    fig.suptitle(
        "Experiment 1: 2D Toy Embedding Space Under 30% Ambiguous Samples (Circle Area $\\propto \\|\\sigma^2\\|_1$)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_bars(results: dict, data: dict, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    is_amb = data["is_ambiguous"]

    # Panel A: Mean sigma^2 for Certain vs Uncertain
    methods = ["wdist", "csd"]
    labels = ["Wasserstein-2 (W2)", "PCME++ (CSD)"]
    cert_vals = [results[m]["certain_sigma2_mean"] for m in methods]
    amb_vals = [results[m]["uncertain_sigma2_mean"] for m in methods]

    x = np.arange(len(methods))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, cert_vals, w, label="Certain Samples", color="#2a9d8f")
    b2 = axes[0].bar(x + w / 2, amb_vals, w, label="Ambiguous Samples", color="#e76f51")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].set_ylabel("Mean $\\|\\sigma^2\\|_1$", fontsize=11)
    axes[0].set_title("Learned Variance: Certain vs. Ambiguous", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=9)

    # Panel B: Histogram of CSD sigma^2
    csd_sig = results["csd"]["sigma2"]
    axes[1].hist(csd_sig[~is_amb], bins=30, alpha=0.65, label="Certain (CSD)", color="#2a9d8f", density=True)
    axes[1].hist(csd_sig[is_amb], bins=30, alpha=0.65, label="Ambiguous (CSD)", color="#e76f51", density=True)
    axes[1].set_xlabel("$\\|\\sigma^2\\|_1$", fontsize=11)
    axes[1].set_ylabel("Density", fontsize=11)
    axes[1].set_title(
        f"CSD Variance Separation (Ratio = {results['csd']['uncertainty_ratio']:.2f}x)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_animation(results: dict, data: dict, snapshot_epochs: list, out_path: Path):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("[Info] imageio not installed; skipping GIF animation export.")
        return

    colors = _point_colors(data)
    frames = []
    titles = {"hnm": "HNM Triplet", "wdist": "Wasserstein-2", "csd": "PCME++ (CSD)"}

    for ep in sorted(snapshot_epochs):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=110)
        for ax, key in zip(axes, ["hnm", "wdist", "csd"]):
            snap = results[key]["snapshots"][ep]
            mu, sig2 = snap["mu"], snap["sigma2"]
            s = (
                10 + 110 * (sig2 / (np.percentile(sig2, 95) + 1e-8))
                if key in ("csd", "wdist")
                else np.full(len(mu), 16.0)
            )
            ax.scatter(mu[:, 0], mu[:, 1], c=colors, s=s, alpha=0.55, edgecolors="none")
            ax.set_title(f"{titles[key]} (Epoch {ep})", fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(buf.copy())
        plt.close(fig)

    imageio.mimsave(out_path, frames, duration=0.35, loop=0)
    print(f"[Saved] Animation GIF -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Experiment 1: 2D Toy Demo for PCME++")
    parser.add_argument("--epochs", type=int, default=300, help="Training epochs (paper uses 500)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--n-per-class", type=int, default=500)
    parser.add_argument("--ambiguous-ratio", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-gif", action="store_true", help="Export convergence animation GIF")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "outputs" / "exp1"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Exp 1] Official pcmepp criterion loaded: {HAS_OFFICIAL_CRITERION}")
    print(f"[Exp 1] Generating 2D toy dataset (n={args.n_per_class*3}, ambiguous={args.ambiguous_ratio:.0%})...")
    data = generate_toy_dataset(args.n_per_class, args.ambiguous_ratio, args.seed)

    snapshot_epochs = (
        sorted(set(np.linspace(1, args.epochs, 20, dtype=int).tolist())) if args.save_gif else []
    )

    results = {}
    for method in ["hnm", "sum", "wdist", "csd"]:
        print(f"[Exp 1] Training method='{method}' for {args.epochs} epochs on {args.device}...")
        res = train_method(
            method=method,
            data=data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            snapshot_epochs=snapshot_epochs,
            device=args.device,
            seed=args.seed,
        )
        results[method] = res
        print(
            f"   -> {method:5s} | cert_sig2={res['certain_sigma2_mean']:.3f}, "
            f"unc_sig2={res['uncertain_sigma2_mean']:.3f}, "
            f"ratio={res['uncertainty_ratio']:.2f}x, "
            f"1-NN acc={res['certain_1nn_acc']*100:.1f}%"
        )

    plot_comparison(results, data, out_dir / "toy_2d_comparison.png")
    plot_uncertainty_bars(results, data, out_dir / "toy_2d_uncertainty.png")
    if args.save_gif:
        save_animation(results, data, snapshot_epochs, out_dir / "toy_2d_animation.gif")

    summary = {
        m: {
            "certain_sigma2_mean": round(results[m]["certain_sigma2_mean"], 4),
            "uncertain_sigma2_mean": round(results[m]["uncertain_sigma2_mean"], 4),
            "uncertainty_ratio": round(results[m]["uncertainty_ratio"], 4),
            "certain_1nn_acc": round(results[m]["certain_1nn_acc"], 4),
        }
        for m in results
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[Exp 1] Done! Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
