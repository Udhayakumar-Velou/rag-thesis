#!/usr/bin/env python3
"""
Generate all 8 publication-grade 300-DPI IEEE figures from the Colab L4
large-scale benchmark (45 configs, 25,183 docs, 4,500 queries) and
B1/B2 ablation datasets (Weighted RRF, Top-k, bm25s latency, Cross-Judge).

Outputs PNG (300 DPI) + vector PDF copies into `results/graphs_colab/`
and optionally mirrors PNGs to a target Overleaf folder (`--copy-to`).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "results" / "logs"
DEFAULT_STATS_CSV = LOGS_DIR / "experiment_stats_colab.csv"
DEFAULT_PQ_GZ = LOGS_DIR / "per_query_colab.jsonl.gz"
DEFAULT_RRF_CSV = LOGS_DIR / "ablation_weighted_rrf.csv"
DEFAULT_TOPK_CSV = LOGS_DIR / "ablation_topk.csv"
DEFAULT_BM25S_CSV = LOGS_DIR / "ablation_bm25s_latency.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "graphs_colab"

RET_ORDER = ["bm25", "dense", "hybrid"]
RET_LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid (RRF)"}
RET_COLORS = {"bm25": "#3B6998", "dense": "#E68A2E", "hybrid": "#3D9162"}

CHUNK_ORDER = [
    "FixedChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "HierarchicalChunker",
    "AdaptiveChunker",
]
CHUNK_LABELS = {
    "FixedChunker": "Fixed-Size",
    "RecursiveChunker": "Recursive",
    "SemanticChunker": "Semantic",
    "HierarchicalChunker": "Hierarchical",
    "AdaptiveChunker": "Adaptive",
}
CHUNK_MARKERS = {
    "FixedChunker": "o",
    "RecursiveChunker": "s",
    "SemanticChunker": "^",
    "HierarchicalChunker": "D",
    "AdaptiveChunker": "P",
}

DS_ORDER = ["nq", "hotpotqa", "scifact"]
DS_LABELS = {
    "nq": "Natural\nQuestions",
    "hotpotqa": "HotpotQA",
    "scifact": "SciFact",
}
DS_FLAT_LABELS = {
    "nq": "Natural Questions",
    "hotpotqa": "HotpotQA",
    "scifact": "SciFact (Full)",
}
DS_COLORS = {
    "nq": "#1F618D",
    "hotpotqa": "#D35400",
    "scifact": "#2E7D47",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
    })


def style_ax(ax, grid_axis: str = "y") -> None:
    if grid_axis == "both":
        ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.35)
    else:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.55, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)


def save_fig(fig, out_dir: Path, stem: str) -> Path:
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {png_path}")
    return png_path


# =====================================================================
# FIGURE 1: FULL-WIDTH IEEE ARCHITECTURE DIAGRAM (rag_framework.png)
# =====================================================================
def generate_fig1_architecture(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(14.0, 5.45))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle="", fc="#FFFFFF", ec="#2C3E50", lw=1.2,
                 title_fs=9.0, sub_fs=7.5, bold=True, pad=0.07):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad={pad},rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(
                x + w / 2, y + h * 0.67, title,
                ha="center", va="center", fontsize=title_fs,
                fontweight="bold" if bold else "normal", color="#1A252F", zorder=4
            )
            ax.text(
                x + w / 2, y + h * 0.27, subtitle,
                ha="center", va="center", fontsize=sub_fs,
                color="#34495E", zorder=4
            )
        else:
            ax.text(
                x + w / 2, y + h / 2, title,
                ha="center", va="center", fontsize=title_fs,
                fontweight="bold" if bold else "normal", color="#1A252F", zorder=4
            )

    def arrow(x1, y1, x2, y2, color="#2C3E50", style="-|>", lw=1.25, ls="-", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=11.5,
            linewidth=lw, linestyle=ls, color=color,
            connectionstyle=f"arc3,rad={rad}", zorder=5
        )
        ax.add_patch(arr)

    def poly_arrow(pts, color="#2C3E50", lw=1.2, ls="-"):
        for k in range(len(pts) - 2):
            ax.plot([pts[k][0], pts[k + 1][0]], [pts[k][1], pts[k + 1][1]],
                    color=color, linewidth=lw, linestyle=ls, zorder=5)
        arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls)

    offline_bg = FancyBboxPatch(
        (0.15, 0.18), 5.80, 5.05,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#F7F9FC", edgecolor="#5D768E", linewidth=1.3, linestyle="--", zorder=1
    )
    online_bg = FancyBboxPatch(
        (6.30, 0.18), 7.55, 5.05,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#F8FBF8", edgecolor="#5B8C6E", linewidth=1.3, linestyle="--", zorder=1
    )
    ax.add_patch(offline_bg)
    ax.add_patch(online_bg)

    ax.text(3.05, 5.05, "PHASE I: OFFLINE CORPUS INGESTION & DUAL INDEXING", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#1F3A52")
    ax.text(10.07, 5.05, "PHASE II: ONLINE RETRIEVAL, RRF FUSION & GROUNDED GENERATION", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#1E4D32")

    draw_box(0.35, 4.02, 2.38, 0.68, "BEIR Corpora (25,183 Docs)", "10k NQ · 10k HotpotQA · 5.2k SciFact",
             fc="#EAF2F8", ec="#2E6B9E", title_fs=8.4, sub_fs=6.9)
    draw_box(3.15, 4.02, 2.55, 0.68, "Document Preprocessing", "Title + Passage Normalization",
             fc="#FFFFFF", ec="#2E6B9E", title_fs=8.6, sub_fs=7.2)
    arrow(2.80, 4.36, 3.07, 4.36, color="#2E6B9E")

    chunk_bg = FancyBboxPatch(
        (0.35, 2.38), 5.35, 1.25,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#FFF6E8", edgecolor="#D37815", linewidth=1.5, zorder=2
    )
    ax.add_patch(chunk_bg)
    ax.text(3.02, 3.43, "Experimental Variable 1: Document Chunking Strategy (5 Configurations)",
            ha="center", va="center", fontsize=8.7, fontweight="bold", color="#9C5100", zorder=4)

    c_specs = [
        ("Fixed-Size", "500c / 100c"),
        ("Recursive", "500c / 100c"),
        ("Semantic", "E5 τ=0.75"),
        ("Hierarchical", "Header+Text"),
        ("Adaptive", "Para. ≤500c"),
    ]
    cw, gap, start_x = 0.95, 0.10, 0.44
    for idx, (ct, cs) in enumerate(c_specs):
        bx = start_x + idx * (cw + gap)
        draw_box(bx, 2.49, cw, 0.65, ct, cs, fc="#FFFFFF", ec="#D37815", lw=1.0,
                 title_fs=7.7, sub_fs=6.6, pad=0.04)

    arrow(4.42, 3.95, 4.42, 3.69, color="#2E6B9E")

    draw_box(0.38, 0.78, 2.40, 1.08, "Lexical Inverted Index\n(BM25Okapi / bm25s)",
             "Lowercased Term Tokenization\nTF-IDF Probabilistic Weights",
             fc="#EBF5FB", ec="#3B6998", title_fs=8.2, sub_fs=7.0)
    draw_box(3.08, 0.78, 2.62, 1.08, "Dense Vector Index\n(E5-base-v2 CUDA + FAISS)",
             '"passage:" Prefix · 768-d L2-Norm\nExact Cosine (IndexFlatIP)',
             fc="#FEF5E7", ec="#C87014", title_fs=8.2, sub_fs=7.0)

    arrow(1.58, 2.32, 1.58, 1.93, color="#3B6998")
    arrow(4.39, 2.32, 4.39, 1.93, color="#C87014")

    draw_box(6.50, 4.02, 1.42, 0.68, "User Query", "100 / Dataset", fc="#E8F8F5", ec="#1E6B52", title_fs=8.6, sub_fs=7.1)
    draw_box(8.22, 4.02, 1.38, 0.68, "Term Tokens", "BM25 Query", fc="#EBF5FB", ec="#3B6998", title_fs=8.4, sub_fs=7.1)
    draw_box(9.82, 4.02, 1.50, 0.68, "Query Vector", 'E5 CUDA ("query:")', fc="#FEF5E7", ec="#C87014", title_fs=8.3, sub_fs=6.9)

    arrow(7.99, 4.44, 8.15, 4.44, color="#3B6998")
    poly_arrow([(7.21, 3.95), (7.21, 3.76), (10.57, 3.76), (10.57, 3.95)], color="#C87014", lw=1.15)

    ret_bg = FancyBboxPatch(
        (6.50, 1.92), 4.82, 1.38,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="#EBF7EE", edgecolor="#2E7D47", linewidth=1.5, zorder=2
    )
    ax.add_patch(ret_bg)
    ax.text(8.91, 3.12, "Experimental Variable 2: Retrieval Strategy (3 Methods)",
            ha="center", va="center", fontsize=8.7, fontweight="bold", color="#1B5E32", zorder=4)

    draw_box(6.62, 2.05, 1.32, 0.76, "BM25", "Sparse Lexical", fc="#FFFFFF", ec="#3B6998", lw=1.05, title_fs=8.3, sub_fs=7.0, pad=0.04)
    draw_box(8.14, 2.05, 1.38, 0.76, "Dense", "FAISS Cosine", fc="#FFFFFF", ec="#C87014", lw=1.05, title_fs=8.3, sub_fs=7.0, pad=0.04)
    draw_box(9.72, 2.05, 1.48, 0.76, "Hybrid (RRF)", "Weighted α (0–1)\n(k_RRF = 60)", fc="#FFFFFF", ec="#2E7D47", lw=1.15, title_fs=8.2, sub_fs=6.6, pad=0.04)

    poly_arrow([(8.91, 3.95), (8.91, 3.54), (7.28, 3.54), (7.28, 3.36)], color="#3B6998", lw=1.15)
    poly_arrow([(10.57, 3.95), (10.57, 3.54), (8.83, 3.54), (8.83, 3.36)], color="#C87014", lw=1.15)
    poly_arrow([(7.28, 2.00), (7.28, 1.95), (10.25, 1.95), (10.25, 2.01)], color="#2E7D47", lw=1.0, ls="--")
    poly_arrow([(8.83, 2.00), (8.83, 1.95), (10.65, 1.95), (10.65, 2.01)], color="#2E7D47", lw=1.0, ls="--")

    poly_arrow([(1.58, 0.71), (1.58, 0.40), (6.12, 0.40), (6.12, 2.43), (6.55, 2.43)], color="#3B6998", lw=1.15, ls="--")
    poly_arrow([(4.39, 0.71), (4.39, 0.54), (6.22, 0.54), (6.22, 1.72), (8.83, 1.72), (8.83, 1.99)], color="#C87014", lw=1.15, ls="--")
    ax.text(3.60, 0.40, "Index Lookup", ha="center", va="center", fontsize=7.4, fontweight="bold",
            color="#2C3E50", bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#95A5A6", lw=0.7), zorder=6)

    draw_box(11.65, 4.02, 2.00, 0.68, "Top-k Context (k = 5)", "Ranked Document Chunks", fc="#FFFFFF", ec="#2C3E50", title_fs=8.4, sub_fs=7.0)
    draw_box(11.65, 2.98, 2.00, 0.68, "Prompt Construction", "Strict Grounding + Abstention", fc="#FFFFFF", ec="#2C3E50", title_fs=8.3, sub_fs=6.8)
    draw_box(11.65, 1.92, 2.00, 0.70, "Qwen2.5-7B (vLLM BF16)", "NVIDIA L4 GPU (T=0, max=512)", fc="#F4ECF7", ec="#6C3483", title_fs=8.1, sub_fs=6.7)

    poly_arrow([(11.37, 2.60), (11.49, 2.60), (11.49, 4.36), (11.59, 4.36)], color="#2E7D47", lw=1.2)
    arrow(12.65, 3.95, 12.65, 3.73, color="#2C3E50")
    arrow(12.65, 2.91, 12.65, 2.69, color="#6C3483")

    draw_box(
        6.50, 0.42, 7.15, 1.05,
        "Unified Evaluation & Cross-Judge Suite (45 Runs · 4,500 Queries · Llama-3.1-8B Audit)",
        "Retrieval: Recall@k · Precision@k · Hit Rate@k · MRR · Latency (ms)\nGeneration (RAGAS v0.2): Faithfulness · Answer Relevancy · Abstention Rate",
        fc="#EBF5FB", ec="#1F4E78", lw=1.2, title_fs=8.1, sub_fs=7.1
    )
    arrow(9.75, 1.86, 9.75, 1.54, color="#1F4E78")
    arrow(12.65, 1.85, 12.65, 1.54, color="#6C3483")

    return save_fig(fig, out_dir, "rag_framework")


# =====================================================================
# FIGURE 2: RETRIEVAL METRICS BY RETRIEVER WITH 95% CI (n=1,500 EACH)
# =====================================================================
def generate_fig2_retrieval(pq: list[dict], out_dir: Path) -> Path:
    metrics = ["recall", "hit_rate", "mrr", "precision"]
    m_labels = ["Recall@5", "Hit Rate@5", "MRR", "Precision@5"]

    fig, ax = plt.subplots(figsize=(6.4, 3.65))
    x = np.arange(len(metrics))
    width = 0.25

    for i, ret in enumerate(RET_ORDER):
        sub = [p for p in pq if p["retriever"] == ret]
        vals = [float(np.mean([p[m] for p in sub])) for m in metrics]
        cis = [1.96 * float(np.std([p[m] for p in sub], ddof=1)) / np.sqrt(len(sub)) for m in metrics]
        bars = ax.bar(
            x + (i - 1) * width, vals, width,
            yerr=cis, capsize=2.8, error_kw={"elinewidth": 0.9, "ecolor": "#1C2833"},
            label=RET_LABELS[ret], color=RET_COLORS[ret],
            edgecolor="#1C2833", linewidth=0.65
        )
        for b, ci in zip(bars, cis):
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2, h + ci + 0.018,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold"
            )

    ax.set_ylabel("Average Score (95% CI, n = 1,500)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontweight="bold")
    ax.set_ylim(0, 1.05)
    style_ax(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)
    return save_fig(fig, out_dir, "figure2_retrieval_performance")


# =====================================================================
# FIGURE 3: GENERATION QUALITY (OVERALL + CONDITIONAL BY DATASET)
# =====================================================================
def generate_fig3_generation(pq: list[dict], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.55), gridspec_kw={"width_ratios": [1.05, 1.15]})

    metrics = ["faithfulness", "answer_relevancy"]
    m_labels = ["Faithfulness", "Answer Relevancy"]
    x1 = np.arange(len(metrics))
    w1 = 0.25

    for i, ret in enumerate(RET_ORDER):
        sub = [p for p in pq if p["retriever"] == ret]
        vals, cis = [], []
        for m in metrics:
            arr = np.array([p[m] for p in sub if p[m] is not None], dtype=float)
            vals.append(float(arr.mean()))
            cis.append(1.96 * float(arr.std(ddof=1)) / np.sqrt(len(arr)))
        bars = ax1.bar(
            x1 + (i - 1) * w1, vals, w1,
            yerr=cis, capsize=2.5, error_kw={"elinewidth": 0.85, "ecolor": "#1C2833"},
            label=RET_LABELS[ret], color=RET_COLORS[ret],
            edgecolor="#1C2833", linewidth=0.65
        )
        for b, ci in zip(bars, cis):
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2, h + ci + 0.015,
                f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold"
            )

    ax1.set_ylabel("Average RAGAS Score", fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(m_labels, fontweight="bold")
    ax1.set_ylim(0, 0.68)
    ax1.set_title("(a) Overall Quality by Retriever", fontsize=9.3, fontweight="bold", pad=22)
    style_ax(ax1, "y")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=7.8, columnspacing=0.9)

    x2 = np.arange(len(DS_ORDER))
    w2 = 0.34
    overall_f, cond_f, abst_pcts = [], [], []
    for ds in DS_ORDER:
        sub = [p for p in pq if p["dataset"] == ds]
        f_all = [p["faithfulness"] for p in sub if p["faithfulness"] is not None]
        f_ans = [p["faithfulness"] for p in sub if (not p["abstained"]) and p["faithfulness"] is not None]
        overall_f.append(float(np.mean(f_all)))
        cond_f.append(float(np.mean(f_ans)))
        abst_pcts.append(100.0 * float(np.mean([p["abstained"] for p in sub])))

    b_all = ax2.bar(x2 - w2 / 2, overall_f, w2, label="All Queries", color="#7FB3D5", edgecolor="#1C2833", linewidth=0.65)
    b_ans = ax2.bar(x2 + w2 / 2, cond_f, w2, label="Answered Only", color="#1F618D", edgecolor="#1C2833", linewidth=0.65)

    for b in b_all:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#2C3E50")
    for b in b_ans:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0E3B5C")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{DS_LABELS[ds]}\n({a:.0f}% abst.)" for ds, a in zip(DS_ORDER, abst_pcts)], fontweight="bold", fontsize=8.0)
    ax2.set_ylim(0, 1.07)
    ax2.set_title("(b) Faithfulness: All vs. Non-Abstained", fontsize=9.3, fontweight="bold", pad=22)
    style_ax(ax2, "y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=7.8)

    fig.tight_layout(pad=1.0)
    return save_fig(fig, out_dir, "figure3_generation_quality")


# =====================================================================
# FIGURE 4: 2x2 PANEL CHUNKING COMPARISON
# =====================================================================
def generate_fig4_chunking(rows: list[dict], out_dir: Path) -> Path:
    panels = [
        ("Recall", "(a) Recall@5", (0.74, 0.795)),
        ("MRR", "(b) Mean Reciprocal Rank (MRR)", (0.73, 0.785)),
        ("Faithfulness", "(c) Faithfulness (RAGAS)", (0.44, 0.535)),
        ("AnswerRelevancy", "(d) Answer Relevancy (RAGAS)", (0.35, 0.445)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.85))
    axes = axes.flatten()
    y_pos = np.arange(len(CHUNK_ORDER))
    short_names = [CHUNK_LABELS[c] for c in CHUNK_ORDER]

    for ax, (col, subtitle, xlim) in zip(axes, panels):
        vals = [mean(r[col] for r in rows if r["Chunker"] == ch) for ch in CHUNK_ORDER]
        best_val = max(vals)
        colors = ["#1F618D" if abs(v - best_val) < 1e-6 else "#7FB3D5" for v in vals]

        bars = ax.barh(y_pos, vals, height=0.58, color=colors, edgecolor="#1C2833", linewidth=0.65)
        ax.invert_yaxis()
        ax.set_yticks(y_pos)
        ax.set_yticklabels(short_names, fontweight="bold", fontsize=8.5)
        ax.set_xlim(xlim[0], xlim[1])
        ax.set_title(subtitle, fontsize=9.5, fontweight="bold", pad=6)
        style_ax(ax, "x")

        span = xlim[1] - xlim[0]
        for b, v in zip(bars, vals):
            is_best = abs(v - best_val) < 1e-6
            ax.text(
                v + span * 0.025,
                b.get_y() + b.get_height() / 2,
                f"{v:.3f}",
                va="center", ha="left",
                fontsize=8.2,
                fontweight="bold" if is_best else "normal",
                color="#0E3B5C" if is_best else "#1A252F"
            )

    fig.tight_layout(pad=1.1)
    return save_fig(fig, out_dir, "figure4_chunking_comparison")


# =====================================================================
# FIGURE 5: TWO-PANEL HEATMAP (5x3 FAITHFULNESS + 3x3 DATASET RECALL)
# =====================================================================
def generate_fig5_heatmaps(rows: list[dict], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.45), gridspec_kw={"width_ratios": [1.15, 1.0]})

    mat1 = np.zeros((len(CHUNK_ORDER), len(RET_ORDER)))
    for i, ch in enumerate(CHUNK_ORDER):
        for j, rt in enumerate(RET_ORDER):
            sub = [r for r in rows if r["Chunker"] == ch and r["Retriever"] == rt]
            mat1[i, j] = mean(r["Faithfulness"] for r in sub)

    im1 = ax1.imshow(mat1, cmap="YlGnBu", aspect="auto", vmin=0.38, vmax=0.58)
    ax1.set_xticks(range(len(RET_ORDER)))
    ax1.set_xticklabels([RET_LABELS[r] for r in RET_ORDER], fontweight="bold", fontsize=8.3)
    ax1.set_yticks(range(len(CHUNK_ORDER)))
    ax1.set_yticklabels([CHUNK_LABELS[c] for c in CHUNK_ORDER], fontweight="bold", fontsize=8.5)
    ax1.set_title("(a) Chunker × Retriever Faithfulness", fontsize=9.3, fontweight="bold", pad=7)

    for i in range(mat1.shape[0]):
        for j in range(mat1.shape[1]):
            v = mat1[i, j]
            ax1.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.3, fontweight="bold",
                     color="white" if v >= 0.49 else "#1A252F")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.ax.tick_params(labelsize=7.8)

    mat2 = np.zeros((len(DS_ORDER), len(RET_ORDER)))
    for i, ds in enumerate(DS_ORDER):
        for j, rt in enumerate(RET_ORDER):
            sub = [r for r in rows if r["Dataset"] == ds and r["Retriever"] == rt]
            mat2[i, j] = mean(r["Recall"] for r in sub)

    im2 = ax2.imshow(mat2, cmap="YlGnBu", aspect="auto", vmin=0.50, vmax=1.00)
    ax2.set_xticks(range(len(RET_ORDER)))
    ax2.set_xticklabels([RET_LABELS[r] for r in RET_ORDER], fontweight="bold", fontsize=8.3)
    ax2.set_yticks(range(len(DS_ORDER)))
    ax2.set_yticklabels([DS_LABELS[d] for d in DS_ORDER], fontweight="bold", fontsize=8.5)
    ax2.set_title("(b) Dataset × Retriever Recall@5", fontsize=9.3, fontweight="bold", pad=7)

    for i in range(mat2.shape[0]):
        for j in range(mat2.shape[1]):
            v = mat2[i, j]
            ax2.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.3, fontweight="bold",
                     color="white" if v >= 0.78 else "#1A252F")
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.tick_params(labelsize=7.8)

    fig.tight_layout(pad=1.0)
    return save_fig(fig, out_dir, "figure5_heatmap")


# =====================================================================
# FIGURE 6 (UPGRADED): SINGLE-GPU RETRIEVAL LATENCY (bm25s vs rank-bm25)
# =====================================================================
def generate_fig6_latency(bm25s_rows: list[dict], out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.7))

    method_order = ["bm25s", "dense", "hybrid_bm25s", "rank_bm25", "hybrid_rank_bm25"]
    method_labels = [
        "BM25 (bm25s)",
        "Dense (E5 GPU)",
        "Hybrid (bm25s)",
        "BM25 (rank-bm25)",
        "Hybrid (rank-bm25)",
    ]

    means, medians, p95s = [], [], []
    for m in method_order:
        sub = [r for r in bm25s_rows if r["Method"] == m]
        means.append(mean(float(r["Latency_Mean_ms"]) for r in sub))
        medians.append(mean(float(r["Latency_Median_ms"]) for r in sub))
        p95s.append(mean(float(r["Latency_P95_ms"]) for r in sub))

    y = np.arange(len(method_order))
    h = 0.25

    b1 = ax.barh(y - h, means, h, label="Mean", color="#1F618D", edgecolor="#1C2833", linewidth=0.65)
    b2 = ax.barh(y, medians, h, label="Median", color="#5DADE2", edgecolor="#1C2833", linewidth=0.65)
    b3 = ax.barh(y + h, p95s, h, label="P95", color="#D6EAF8", edgecolor="#1C2833", linewidth=0.65)

    ax.set_xscale("log")
    ax.set_xlim(0.25, 420)
    ax.set_yticks(y)
    ax.set_yticklabels(method_labels, fontweight="bold", fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Retrieval Latency per Query (ms, Log Scale · NVIDIA L4 + 12 vCPUs)", fontweight="bold")
    style_ax(ax, "x")

    for bars, weight in [(b1, "bold"), (b2, "normal"), (b3, "normal")]:
        for b in bars:
            w = b.get_width()
            lbl = f"{w:.2f} ms" if w < 2.0 else f"{w:.1f} ms"
            ax.text(w * 1.12, b.get_y() + b.get_height() / 2, lbl,
                    va="center", ha="left", fontsize=7.4, fontweight=weight, color="#1A252F")

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)
    return save_fig(fig, out_dir, "figure6_latency")


# =====================================================================
# FIGURE 7 (NEW): PARETO FRONTIER + RECALL-VS-ABSTENTION DIAGNOSTICS
# =====================================================================
def generate_fig7_pareto_diagnostics(rows: list[dict], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.65), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel (a): Latency vs. Faithfulness Pareto Frontier (all 15 Chunker x Retriever configs)
    pts = []
    for ch in CHUNK_ORDER:
        for rt in RET_ORDER:
            sub = [r for r in rows if r["Chunker"] == ch and r["Retriever"] == rt]
            lat = mean(r["Latency_Mean_ms"] for r in sub)
            faith = mean(r["Faithfulness"] for r in sub)
            chunks = mean(r["Chunks"] for r in sub)
            pts.append((ch, rt, lat, faith, chunks))

    for ch, rt, lat, faith, chunks in pts:
        size = 38 + (chunks - 14500) / 85.0
        ax1.scatter(
            lat, faith, s=size,
            color=RET_COLORS[rt], marker=CHUNK_MARKERS[ch],
            edgecolors="#1C2833", linewidths=0.8, zorder=4
        )

    # Compute & draw exact Pareto frontier (minimize latency, maximize faithfulness)
    sorted_pts = sorted(pts, key=lambda t: (t[2], -t[3]))
    pareto = []
    best_y = -1.0
    for p in sorted_pts:
        if p[3] > best_y:
            pareto.append(p)
            best_y = p[3]
    px = [p[2] for p in pareto]
    py = [p[3] for p in pareto]
    ax1.plot(px, py, linestyle="--", color="#1A252F", linewidth=1.15, zorder=3, label="Pareto Frontier")

    # Clean non-overlapping annotations for key Dense, Hybrid & BM25 points
    label_offsets = {
        ("FixedChunker", "dense"): (10.5, 0.017, "Fixed+Dense (0.558)"),
        ("AdaptiveChunker", "dense"): (11.5, 0.004, "Adaptive+Dense (0.552)"),
        ("HierarchicalChunker", "dense"): (11.5, -0.013, "Hier.+Dense (0.549)"),
        ("SemanticChunker", "dense"): (10.0, -0.025, "Sem.+Dense (0.540)"),
        ("AdaptiveChunker", "hybrid"): (-17.5, 0.018, "Adaptive+Hybrid (0.529)"),
        ("SemanticChunker", "bm25"): (-1.5, -0.019, "Sem.+BM25 (0.402)"),
    }
    for ch, rt, lat, faith, _ in pts:
        if (ch, rt) in label_offsets:
            dx, dy, txt = label_offsets[(ch, rt)]
            ax1.annotate(
                txt, xy=(lat, faith), xytext=(lat + dx, faith + dy),
                fontsize=6.9, fontweight="bold" if rt == "dense" and ch in ("FixedChunker", "AdaptiveChunker") else "normal",
                color="#1A252F",
                arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.65),
                zorder=5
            )

    ax1.set_xlim(10, 96)
    ax1.set_ylim(0.375, 0.592)
    ax1.set_xlabel("Mean Query Retrieval Latency (ms)", fontweight="bold")
    ax1.set_ylabel("Mean RAGAS Faithfulness", fontweight="bold")
    ax1.set_title("(a) Latency–Faithfulness Pareto Frontier (15 Configs)", fontsize=9.1, fontweight="bold", pad=8)
    style_ax(ax1, "both")

    # Place compact legends cleanly in empty bottom-left & bottom-right regions (zero data point overlap!)
    ret_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=RET_COLORS[r], markeredgecolor="#1C2833", markersize=6.2, label=RET_LABELS[r])
        for r in RET_ORDER
    ]
    ch_handles = [
        Line2D([0], [0], marker=CHUNK_MARKERS[c], color="w", markerfacecolor="#BDC3C7", markeredgecolor="#1C2833", markersize=5.6, label=CHUNK_LABELS[c])
        for c in CHUNK_ORDER
    ]
    leg1 = ax1.legend(handles=ret_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.0, title="Retriever", title_fontsize=7.2)
    ax1.add_artist(leg1)
    ax1.legend(handles=ch_handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.8, title="Chunker", title_fontsize=7.0, handletextpad=0.35)

    # Panel (b): Recall@5 vs. Abstention Rate across all 45 runs (colored by dataset)
    for ds in DS_ORDER:
        sub = [r for r in rows if r["Dataset"] == ds]
        xs = np.array([r["Recall"] for r in sub])
        ys = np.array([r["AbstentionRate"] * 100.0 for r in sub])
        ax2.scatter(
            xs, ys, s=42, color=DS_COLORS[ds], alpha=0.88,
            edgecolors="#1C2833", linewidths=0.65, label=DS_FLAT_LABELS[ds], zorder=4
        )
        # Linear trend line per dataset
        slope, intercept = np.polyfit(xs, ys, 1)
        x_line = np.linspace(xs.min(), xs.max(), 50)
        ax2.plot(x_line, slope * x_line + intercept, color=DS_COLORS[ds], linestyle="--", linewidth=1.1, alpha=0.85, zorder=3)

    ax2.set_xlim(0.47, 1.02)
    ax2.set_ylim(14, 90)
    ax2.set_xlabel("Retrieval Recall@5", fontweight="bold")
    ax2.set_ylabel("Strict-Prompt Abstention Rate (%)", fontweight="bold")
    ax2.set_title("(b) Recall@5 vs. Abstention Across 45 Runs", fontsize=9.1, fontweight="bold", pad=8)
    style_ax(ax2, "both")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    fig.tight_layout(pad=1.05)
    return save_fig(fig, out_dir, "figure7_pareto_diagnostics")


# =====================================================================
# FIGURE 8 (NEW): WEIGHTED RRF ALPHA SWEEP + TOP-K CUTOFF SENSITIVITY
# =====================================================================
def generate_fig8_rrf_topk(rrf_rows: list[dict], topk_rows: list[dict], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.65))

    # Panel (a): Weighted RRF alpha-sweep (bm25s backend — clean modern stack)
    alphas = sorted({float(r["Alpha"]) for r in rrf_rows})
    sub_bm = [r for r in rrf_rows if r["SparseBackend"] == "bm25s"]

    for ds in DS_ORDER:
        ys = [mean(float(r["Recall"]) for r in sub_bm if r["Dataset"] == ds and float(r["Alpha"]) == a) for a in alphas]
        ax1.plot(alphas, ys, marker="o", markersize=4.2, linewidth=1.6, color=DS_COLORS[ds], label=DS_FLAT_LABELS[ds])

    avg_ys = [mean(float(r["Recall"]) for r in sub_bm if float(r["Alpha"]) == a) for a in alphas]
    ax1.plot(alphas, avg_ys, marker="s", markersize=4.5, linewidth=2.1, linestyle="-", color="#1A252F", label="Macro Average")

    ax1.axvline(0.50, color="#7F8C8D", linestyle=":", linewidth=1.1)
    ax1.text(0.515, 0.545, "Default\nα = 0.50", fontsize=7.0, color="#566573", va="bottom")

    ax1.axvline(0.80, color="#2E7D47", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.annotate(
        "SciFact peak\n(0.697 @ α=0.80)",
        xy=(0.80, 0.6967), xytext=(0.56, 0.722),
        fontsize=6.9, fontweight="bold", color="#1E6B3A",
        arrowprops=dict(arrowstyle="->", color="#2E7D47", lw=0.8),
    )

    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(0.51, 1.02)
    ax1.set_xlabel("Dense Fusion Weight α  (0 = BM25, 1 = Dense)", fontweight="bold")
    ax1.set_ylabel("Mean Recall@5 (bm25s + E5 RRF)", fontweight="bold")
    ax1.set_title("(a) Weighted RRF Sensitivity (α from 0 to 1)", fontsize=9.1, fontweight="bold", pad=8)
    style_ax(ax1, "both")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    # Panel (b): Top-k Cutoff Sensitivity (k = 1, 3, 5, 10)
    ks = [1, 3, 5, 10]
    curves = [
        ("bm25", "BM25", "#3B6998", "--", "o"),
        ("hybrid_0.50", "Hybrid (α = 0.50)", "#3D9162", "-.", "s"),
        ("dense", "Dense (E5-base-v2)", "#E68A2E", "-", "^"),
        ("hybrid_0.85", "Weighted Hybrid (α = 0.85)", "#8E44AD", "-", "D"),
    ]
    for ret_key, lbl, col, ls, mk in curves:
        ys = [mean(float(r["Recall"]) for r in topk_rows if r["Retriever"] == ret_key and int(r["TopK"]) == k) for k in ks]
        ax2.plot(ks, ys, marker=mk, markersize=5.2, linewidth=1.8, linestyle=ls, color=col, label=lbl)

    ax2.annotate(
        "Crossover at k = 10:\nWeighted RRF 0.894\nvs. Dense 0.887",
        xy=(10, 0.8940), xytext=(5.1, 0.705),
        fontsize=7.0, fontweight="bold", color="#6C3483",
        arrowprops=dict(arrowstyle="->", color="#8E44AD", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F9F2FC", ec="#8E44AD", lw=0.7)
    )

    ax2.set_xticks(ks)
    ax2.set_xlim(0.6, 10.5)
    ax2.set_ylim(0.40, 0.94)
    ax2.set_xlabel("Retrieval Cutoff Top-k", fontweight="bold")
    ax2.set_ylabel("Mean Recall@k (5 Chunkers × 3 Datasets)", fontweight="bold")
    ax2.set_title("(b) Top-k Cutoff Sensitivity (k = 1, 3, 5, 10)", fontsize=9.1, fontweight="bold", pad=8)
    style_ax(ax2, "both")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

    fig.tight_layout(pad=1.05)
    return save_fig(fig, out_dir, "figure8_rrf_topk_ablation")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 8 IEEE figures from Colab L4 + B1/B2 results.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--copy-to", type=Path, default=None)
    args = parser.parse_args()

    setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with DEFAULT_STATS_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ("Timestamp", "Experiment", "Dataset", "Chunker", "Retriever"):
                r[k] = float(r[k])

    with gzip.open(DEFAULT_PQ_GZ, "rt", encoding="utf-8") as f:
        pq = [json.loads(line) for line in f]

    with DEFAULT_RRF_CSV.open(newline="", encoding="utf-8") as f:
        rrf_rows = list(csv.DictReader(f))
    with DEFAULT_TOPK_CSV.open(newline="", encoding="utf-8") as f:
        topk_rows = list(csv.DictReader(f))
    with DEFAULT_BM25S_CSV.open(newline="", encoding="utf-8") as f:
        bm25s_rows = list(csv.DictReader(f))

    pngs = [
        generate_fig1_architecture(args.out_dir),
        generate_fig2_retrieval(pq, args.out_dir),
        generate_fig3_generation(pq, args.out_dir),
        generate_fig4_chunking(rows, args.out_dir),
        generate_fig5_heatmaps(rows, args.out_dir),
        generate_fig6_latency(bm25s_rows, args.out_dir),
        generate_fig7_pareto_diagnostics(rows, args.out_dir),
        generate_fig8_rrf_topk(rrf_rows, topk_rows, args.out_dir),
    ]

    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for p in pngs:
            shutil.copy2(p, args.copy_to / p.name)
        print(f"Mirrored {len(pngs)} PNGs to {args.copy_to}")

    print("ALL 8 COLAB BENCHMARK + ABLATION FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
