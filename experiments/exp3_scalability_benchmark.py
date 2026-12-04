#!/usr/bin/env python3
"""
Experiment 3: IR Scalability Benchmark
======================================
Benchmarks retrieval latency, throughput (QPS), embedding storage memory, and
ranking fidelity across three probabilistic retrieval strategies:
  1. PCME (Monte Carlo matching probability, J samples per item -> O(J^2))
  2. PCME++ (Exact Closed-Form Sampled Distance, CSD -> O(1) w.r.t. J)
  3. PCME++ + FAISS ANN (2-stage: FAISS L2 search on mu + sigma^2 re-ranking,
     replicating Appendix C.5 of the paper)

Produces:
  - outputs/exp3/scalability_gallery_size.png (Latency & Memory vs. Gallery Size N)
  - outputs/exp3/scalability_mc_samples.png   (O(J^2) blowup & Re-ranking Fidelity)
  - outputs/exp3/benchmark_results.json
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


REPO_ROOT = Path(__file__).resolve().parent.parent


def generate_synthetic_embeddings(n_queries: int, n_gallery: int, dim: int, seed: int = 42):
    """
    Generates realistic unit-normalized Gaussian embeddings matching PCME++ statistics:
      - mu: L2-normalized vectors on the unit hypersphere S^{D-1}
      - sigma2: diagonal variance vectors whose L1 norm ||sigma^2||_1 lies in ~[0.01, 0.30]
    """
    rng = np.random.RandomState(seed)
    q_mu = rng.randn(n_queries, dim).astype(np.float32)
    q_mu /= np.linalg.norm(q_mu, axis=1, keepdims=True) + 1e-8

    g_mu = rng.randn(n_gallery, dim).astype(np.float32)
    g_mu /= np.linalg.norm(g_mu, axis=1, keepdims=True) + 1e-8

    # Log-normal variance per dimension so ||sigma^2||_1 has realistic spread
    q_sig2 = np.exp(rng.normal(-8.0, 0.7, size=(n_queries, dim))).astype(np.float32)
    g_sig2 = np.exp(rng.normal(-8.0, 0.7, size=(n_gallery, dim))).astype(np.float32)

    return q_mu, q_sig2, g_mu, g_sig2


def retrieve_exact_csd(q_mu, q_sig2, g_mu, g_sig2, top_k: int = 10):
    """Exact PCME++ CSD retrieval: argmin_g (||mu_q - mu_g||^2 + ||sig_q^2||_1 + ||sig_g^2||_1)."""
    g_sig_sum = g_sig2.sum(axis=-1)  # (N,) - precomputed in gallery key-value store
    q_sig_sum = q_sig2.sum(axis=-1, keepdims=True)  # (Q, 1)

    t0 = time.perf_counter()
    # ||mu_q - mu_g||^2 = 2 - 2 * (q_mu @ g_mu.T) for unit-norm mu
    csd = 2.0 - 2.0 * (q_mu @ g_mu.T) + q_sig_sum + g_sig_sum[None, :]
    # Partial sort for top-K smallest CSD
    part = np.argpartition(csd, kth=top_k, axis=1)[:, :top_k]
    row_idx = np.arange(len(q_mu))[:, None]
    order = np.argsort(csd[row_idx, part], axis=1)
    top_indices = part[row_idx, order]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Storage: gallery mu (N x D float32) + scalar ||sigma_g^2||_1 (N float32)
    storage_mb = (g_mu.nbytes + g_sig_sum.nbytes) / (1024 ** 2)
    return top_indices, elapsed_ms, storage_mb


def retrieve_pcme_mc(q_mu, q_sig2, g_mu, g_sig2, num_samples: int = 8, top_k: int = 10, seed: int = 42):
    """
    Replicates PCME Monte Carlo matching probability (pcmepp/evaluation.py):
      p(m|q, g) = (1 / J^2) * sum_{i=1}^J sum_{j=1}^J sigmoid(-a * ||z_q^i - z_g^j||_2 + b)
    """
    rng = np.random.RandomState(seed)
    Q, D = q_mu.shape
    N = g_mu.shape[0]
    a, b = 5.0, 5.0

    # Pre-sampled gallery representations stored for retrieval: (N, J, D)
    g_std = np.sqrt(g_sig2)
    g_samples = g_mu[:, None, :] + rng.randn(N, num_samples, D).astype(np.float32) * g_std[:, None, :]
    g_sq_norms = (g_samples ** 2).sum(axis=-1)  # (N, J)

    q_std = np.sqrt(q_sig2)
    t0 = time.perf_counter()
    q_samples = q_mu[:, None, :] + rng.randn(Q, num_samples, D).astype(np.float32) * q_std[:, None, :]
    q_sq_norms = (q_samples ** 2).sum(axis=-1)  # (Q, J)

    sims = np.zeros((Q, N), dtype=np.float32)
    for i in range(num_samples):
        qi = q_samples[:, i, :]  # (Q, D)
        qi_sq = q_sq_norms[:, i : i + 1]  # (Q, 1)
        for j in range(num_samples):
            gj = g_samples[:, j, :]  # (N, D)
            gj_sq = g_sq_norms[:, j][None, :]  # (1, N)
            dist_sq = np.maximum(qi_sq + gj_sq - 2.0 * (qi @ gj.T), 1e-12)
            logits = -a * np.sqrt(dist_sq) + b
            # Numerically stable sigmoid
            sims += 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    sims /= float(num_samples * num_samples)

    part = np.argpartition(-sims, kth=top_k, axis=1)[:, :top_k]
    row_idx = np.arange(Q)[:, None]
    order = np.argsort(-sims[row_idx, part], axis=1)
    top_indices = part[row_idx, order]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Storage: J gallery samples per item (N x J x D float32)
    storage_mb = g_samples.nbytes / (1024 ** 2)
    return top_indices, elapsed_ms, storage_mb


def build_faiss_index(g_mu: np.ndarray, use_ivf: bool = True, nprobe: int = 16):
    """Builds a FAISS L2 index (IVFFlat for ANN when N >= 4096, else FlatL2)."""
    N, D = g_mu.shape
    if not HAS_FAISS:
        return None
    if use_ivf and N >= 4096:
        nlist = min(256, max(16, int(np.sqrt(N))))
        quantizer = faiss.IndexFlatL2(D)
        index = faiss.IndexIVFFlat(quantizer, D, nlist, faiss.METRIC_L2)
        index.train(g_mu)
        index.add(g_mu)
        index.nprobe = min(nprobe, nlist)
    else:
        index = faiss.IndexFlatL2(D)
        index.add(g_mu)
    return index


def retrieve_faiss_rerank(index, q_mu, g_mu, g_sig2, k_cand: int = 200, top_k: int = 10):
    """
    Two-stage PCME++ ANN retrieval (Appendix C.5):
      Stage 1: FAISS L2 search on mean embeddings mu -> top k_cand candidates
      Stage 2: Re-rank top k_cand by exact CSD = L2_dist(mu_q, mu_g) + ||sigma_g^2||_1
               (using scalar ||sigma_g^2||_1 stored in key-value storage)
    """
    g_sig_sum = g_sig2.sum(axis=-1)  # Key-value lookup table (N,)
    k_cand = min(k_cand, len(g_mu))

    t0 = time.perf_counter()
    if HAS_FAISS and index is not None:
        l2_dists, cand_idx = index.search(q_mu, k_cand)
    else:
        # Fallback if faiss-cpu is not installed
        all_dists = 2.0 - 2.0 * (q_mu @ g_mu.T)
        cand_idx = np.argpartition(all_dists, kth=k_cand - 1, axis=1)[:, :k_cand]
        row_idx = np.arange(len(q_mu))[:, None]
        l2_dists = all_dists[row_idx, cand_idx]

    # Stage 2: add gallery sigma^2 from key-value table and re-rank
    csd_cand = l2_dists + g_sig_sum[cand_idx]
    order = np.argsort(csd_cand, axis=1)[:, :top_k]
    row_idx = np.arange(len(q_mu))[:, None]
    top_indices = cand_idx[row_idx, order]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    storage_mb = (g_mu.nbytes + g_sig_sum.nbytes) / (1024 ** 2)
    return top_indices, elapsed_ms, storage_mb


def topk_overlap(pred: np.ndarray, target: np.ndarray) -> float:
    """Fraction of exact-CSD top-K items recovered by ANN + sigma^2 re-ranking."""
    overlaps = [len(set(p.tolist()) & set(t.tolist())) / len(t) for p, t in zip(pred, target)]
    return float(np.mean(overlaps) * 100.0)


def main():
    parser = argparse.ArgumentParser(description="Experiment 3: IR Scalability Benchmark")
    parser.add_argument("--dim", type=int, default=512, help="Embedding dimension (512 for ViT-B/16, 1024 for COCO)")
    parser.add_argument("--n-queries", type=int, default=50, help="Number of query embeddings per timing run")
    parser.add_argument(
        "--gallery-sizes",
        type=int,
        nargs="+",
        default=[1000, 5000, 10000, 25000, 50000],
        help="Gallery sizes N to benchmark",
    )
    parser.add_argument("--mc-samples", type=int, default=8, help="Default MC sample count J for PCME (paper uses 8)")
    parser.add_argument("--k-cand", type=int, default=200, help="Candidate pool size for FAISS + sigma^2 re-ranking")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "outputs" / "exp3"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Exp 3] FAISS available: {HAS_FAISS} | dim={args.dim}, queries={args.n_queries}, J={args.mc_samples}")

    # -------------------------------------------------------------------------
    # Part A: Scaling with Gallery Size N
    # -------------------------------------------------------------------------
    gallery_results = []
    for N in args.gallery_sizes:
        print(f"\n[Part A] Benchmarking Gallery Size N = {N:,}...")
        q_mu, q_sig2, g_mu, g_sig2 = generate_synthetic_embeddings(args.n_queries, N, args.dim, args.seed)

        # 1. Exact CSD
        exact_idx, csd_ms, csd_mb = retrieve_exact_csd(q_mu, q_sig2, g_mu, g_sig2, top_k=args.top_k)

        # 2. FAISS ANN + sigma^2 re-ranking
        index = build_faiss_index(g_mu, use_ivf=True, nprobe=16)
        faiss_idx, faiss_ms, faiss_mb = retrieve_faiss_rerank(
            index, q_mu, g_mu, g_sig2, k_cand=args.k_cand, top_k=args.top_k
        )
        recall_vs_exact = topk_overlap(faiss_idx, exact_idx)

        # 3. PCME Monte Carlo (skip if N > 25000 to avoid excessive runtime/RAM on laptops)
        if N <= 25000:
            _, pcme_ms, pcme_mb = retrieve_pcme_mc(
                q_mu, q_sig2, g_mu, g_sig2, num_samples=args.mc_samples, top_k=args.top_k, seed=args.seed
            )
            speedup = pcme_ms / max(csd_ms, 1e-6)
        else:
            # Extrapolate analytical memory for plotting if skipped
            pcme_ms = None
            pcme_mb = (N * args.mc_samples * args.dim * 4) / (1024 ** 2)
            speedup = None

        row = {
            "N": N,
            "pcme_mc_ms": round(pcme_ms, 2) if pcme_ms is not None else None,
            "pcme_mc_mb": round(pcme_mb, 2),
            "csd_exact_ms": round(csd_ms, 2),
            "csd_exact_mb": round(csd_mb, 2),
            "faiss_rerank_ms": round(faiss_ms, 2),
            "faiss_rerank_mb": round(faiss_mb, 2),
            "faiss_top10_overlap_pct": round(recall_vs_exact, 2),
            "csd_vs_pcme_speedup": round(speedup, 1) if speedup is not None else None,
        }
        gallery_results.append(row)
        print(
            f"   PCME(J={args.mc_samples}): {str(row['pcme_mc_ms']):>8s} ms ({row['pcme_mc_mb']:>6.1f} MB) | "
            f"CSD Exact: {row['csd_exact_ms']:>6.2f} ms ({row['csd_exact_mb']:>5.1f} MB) | "
            f"FAISS+sig2: {row['faiss_rerank_ms']:>5.2f} ms (Top-{args.top_k} overlap: {recall_vs_exact:.1f}%)"
        )

    # -------------------------------------------------------------------------
    # Part B: Scaling with Monte Carlo Sample Count J (at N = 5,000, COCO 5K size)
    # -------------------------------------------------------------------------
    print("\n[Part B] Benchmarking Monte Carlo Sample Count J at N = 5,000...")
    q_mu5, q_sig5, g_mu5, g_sig5 = generate_synthetic_embeddings(args.n_queries, 5000, args.dim, args.seed)
    exact_idx5, csd_ms5, _ = retrieve_exact_csd(q_mu5, q_sig5, g_mu5, g_sig5, top_k=args.top_k)

    mc_results = []
    for J in [2, 4, 8, 12, 16]:
        _, mc_ms, mc_mb = retrieve_pcme_mc(q_mu5, q_sig5, g_mu5, g_sig5, num_samples=J, top_k=args.top_k)
        mc_results.append({
            "J": J,
            "pcme_mc_ms": round(mc_ms, 2),
            "pcme_mc_mb": round(mc_mb, 2),
            "csd_exact_ms": round(csd_ms5, 2),
            "speedup": round(mc_ms / max(csd_ms5, 1e-6), 1),
        })
        print(f"   J={J:2d} -> PCME: {mc_ms:7.2f} ms ({mc_mb:6.1f} MB) vs CSD: {csd_ms5:.2f} ms ({mc_ms/csd_ms5:.1f}x faster)")

    # Candidate pool size k_cand trade-off for FAISS + sigma^2 re-ranking at N = 5,000
    index5 = build_faiss_index(g_mu5, use_ivf=True, nprobe=16)
    kcand_results = []
    for kc in [10, 25, 50, 100, 200, 500]:
        f_idx, f_ms, _ = retrieve_faiss_rerank(index5, q_mu5, g_mu5, g_sig5, k_cand=kc, top_k=args.top_k)
        ov = topk_overlap(f_idx, exact_idx5)
        kcand_results.append({"k_cand": kc, "latency_ms": round(f_ms, 2), "top10_overlap_pct": round(ov, 2)})

    # -------------------------------------------------------------------------
    # Plot 1: Gallery Size Scaling (Latency & Storage Memory)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=160)
    Ns = [r["N"] for r in gallery_results]

    pcme_Ns = [r["N"] for r in gallery_results if r["pcme_mc_ms"] is not None]
    pcme_lat = [r["pcme_mc_ms"] for r in gallery_results if r["pcme_mc_ms"] is not None]
    csd_lat = [r["csd_exact_ms"] for r in gallery_results]
    faiss_lat = [r["faiss_rerank_ms"] for r in gallery_results]

    axes[0].plot(pcme_Ns, pcme_lat, marker="o", linewidth=2.2, label=f"PCME (MC, J={args.mc_samples})", color="#e63946")
    axes[0].plot(Ns, csd_lat, marker="s", linewidth=2.2, label="PCME++ (Exact CSD)", color="#2a9d8f")
    axes[0].plot(
        Ns,
        faiss_lat,
        marker="^",
        linewidth=2.2,
        label="PCME++ (FAISS + $\\sigma^2$ Re-rank)" if HAS_FAISS else "PCME++ (2-Stage Re-rank)",
        color="#264653",
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Gallery Size $N$")
    axes[0].set_ylabel(f"Query Latency for {args.n_queries} Queries (ms, log)")
    axes[0].set_title("Retrieval Latency vs. Gallery Size", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(Ns, [r["pcme_mc_mb"] for r in gallery_results], marker="o", linewidth=2.2, label=f"PCME (J={args.mc_samples} samples)", color="#e63946")
    axes[1].plot(Ns, [r["csd_exact_mb"] for r in gallery_results], marker="s", linewidth=2.2, label="PCME++ ($\\mu$ + scalar $\\|\\sigma^2\\|_1$)", color="#2a9d8f")
    axes[1].set_xlabel("Gallery Size $N$")
    axes[1].set_ylabel("Gallery Index Storage (MB)")
    axes[1].set_title("Gallery Storage Memory vs. Gallery Size", fontsize=11, fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Experiment 3A: IR Scalability (D={args.dim}, Q={args.n_queries})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "scalability_gallery_size.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Plot 2: MC Sample Count O(J^2) Blowup & FAISS Re-ranking Fidelity
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=160)
    Js = [r["J"] for r in mc_results]
    axes[0].plot(Js, [r["pcme_mc_ms"] for r in mc_results], marker="o", linewidth=2.2, label="PCME (MC $O(J^2)$)", color="#e63946")
    axes[0].axhline(csd_ms5, linestyle="--", linewidth=2.2, label="PCME++ Exact CSD ($O(1)$)", color="#2a9d8f")
    axes[0].set_xlabel("Monte Carlo Samples per Item ($J$)")
    axes[0].set_ylabel(f"Latency for {args.n_queries} Queries (ms)")
    axes[0].set_title("PCME $O(J^2)$ Blowup vs. PCME++ Closed-Form (N=5K)", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(
        [r["k_cand"] for r in kcand_results],
        [r["top10_overlap_pct"] for r in kcand_results],
        marker="^",
        linewidth=2.2,
        color="#264653",
    )
    axes[1].set_xlabel("Stage-1 Candidate Pool Size ($K_{\\mathrm{cand}}$)")
    axes[1].set_ylabel(f"Top-{args.top_k} Overlap with Exact CSD (%)")
    axes[1].set_title("FAISS + $\\sigma^2$ Re-ranking Fidelity vs. $K_{\\mathrm{cand}}$", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        "Experiment 3B: Monte Carlo Cost & Two-Stage ANN Fidelity (N=5,000)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "scalability_mc_samples.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "config": {
            "dim": args.dim,
            "n_queries": args.n_queries,
            "mc_samples": args.mc_samples,
            "k_cand": args.k_cand,
            "top_k": args.top_k,
            "faiss_available": HAS_FAISS,
        },
        "gallery_scaling": gallery_results,
        "mc_sample_scaling_5k": mc_results,
        "faiss_kcand_tradeoff_5k": kcand_results,
    }
    with open(out_dir / "benchmark_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Exp 3] Done! Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
