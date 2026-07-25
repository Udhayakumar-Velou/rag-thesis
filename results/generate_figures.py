import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(__file__)

CSV_PATH = os.path.join(
    BASE_DIR,
    "logs",
    "experiment_results.csv",
)

GRAPH_DIR = os.path.join(
    BASE_DIR,
    "graphs",
)

os.makedirs(GRAPH_DIR, exist_ok=True)

# ==========================================================
# LOAD EXPERIMENT RESULTS
# ==========================================================

print("=" * 70)
print("Lightweight RAG - Figure Generator")
print("=" * 70)

print("\nLoading experiment results...")

df = pd.read_csv(CSV_PATH)

print(f"Loaded {len(df)} experiment records.")

# ==========================================================
# IEEE PUBLICATION STYLE
# ==========================================================

plt.style.use("default")

plt.rcParams.update({

    # Fonts
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "Times",
        "DejaVu Serif",
    ],

    # General
    "font.size": 10,

    # Titles
    "axes.titlesize": 11,
    "axes.labelsize": 11,

    # Tick labels
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,

    # Legend
    "legend.fontsize": 9,

    # Lines
    "axes.linewidth": 1.0,

    # Save quality
    "savefig.dpi": 600,

})

# ==========================================================
# COLOUR PALETTE
# ==========================================================

COLORS = {

    "bm25": "#4C78A8",      # Muted Blue
    "dense": "#F2A541",     # Soft Orange
    "hybrid": "#72B36F",    # Muted Green

}

METRIC_COLORS = {

    "Recall": "#4C78A8",
    "Precision": "#F2A541",
    "Faithfulness": "#72B36F",
    "AnswerRelevancy": "#C44E52",

}

# ==========================================================
# LABELS
# ==========================================================

LABELS = {

    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid",

}

ORDER = [
    "bm25",
    "dense",
    "hybrid",
]

# ==========================================================
# CHUNKER DISPLAY NAMES
# ==========================================================

CHUNKER_LABELS = {

    "fixed": "Fixed",
    "fixedchunker": "Fixed",
    "fixed-size": "Fixed",

    "recursive": "Recursive",
    "recursivechunker": "Recursive",

    "semantic": "Semantic",
    "semanticchunker": "Semantic",

    "hierarchical": "Hierarchical",
    "hierarchicalchunker": "Hierarchical",

    "adaptive": "Adaptive",
    "adaptivechunker": "Adaptive",

}

# ==========================================================
# FIGURE SIZE
# ==========================================================

BAR_FIGSIZE = (6.8, 4.2)
HEATMAP_FIGSIZE = (6.2, 4.6)
RADAR_FIGSIZE = (6.5, 6.5)
LATENCY_FIGSIZE = (6.5, 3.8)
# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def ieee_axes(ax, legend_columns=3):

    """
    Apply a consistent IEEE-style appearance
    to all bar charts.
    """

    # Light horizontal grid

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35,
    )

    ax.set_axisbelow(True)

    # Remove unnecessary borders

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Improve remaining borders

    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    # Tick styling

    ax.tick_params(
        axis="both",
        direction="out",
        length=4,
        width=0.8,
    )

    # Legend

    handles, labels = ax.get_legend_handles_labels()

    if len(handles) > 0:

        ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.22),
            ncol=legend_columns,
            frameon=False,
        )


# ==========================================================
# SAVE FIGURE
# ==========================================================

def save_figure(fig, filename):

    pdf_path = os.path.join(
        GRAPH_DIR,
        f"{filename}.pdf",
    )

    png_path = os.path.join(
        GRAPH_DIR,
        f"{filename}.png",
    )

    fig.tight_layout()

    fig.savefig(
        pdf_path,
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"✓ Saved {filename}.pdf")
    print(f"✓ Saved {filename}.png")


# ==========================================================
# COMMON BAR LABELS
# ==========================================================

def add_bar_labels(ax, bars, decimals=2):

    """
    Display values above each bar.
    """

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.015,
            f"{height:.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


# ==========================================================
# SHORT CHUNKER NAME
# ==========================================================

def get_chunker_label(name):

    return CHUNKER_LABELS.get(
        str(name).lower(),
        str(name),
    )
# ==========================================================
# FIGURE 2
# RETRIEVAL PERFORMANCE
# ==========================================================

def generate_retrieval_metrics():

    print("\nGenerating Figure 2 - Retrieval Performance...")

    retrieval = (
        df.groupby("Retriever")[
            [
                "Recall",
                "Precision",
            ]
        ]
        .mean()
        .loc[ORDER]
    )

    metrics = [
        "Recall",
        "Precision",
    ]

    x = np.arange(len(metrics))

    width = 0.24

    fig, ax = plt.subplots(figsize=BAR_FIGSIZE)

    for i, method in enumerate(ORDER):

        values = retrieval.loc[method, metrics].values

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=LABELS[method],
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.6,
        )

        add_bar_labels(ax, bars)

    ax.set_ylabel(
        "Average Score",
        fontweight="bold",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        metrics,
        fontweight="bold",
    )

    ax.set_ylim(0, 1.08)

    ax.set_title(
        "Retrieval Performance Across Retrieval Methods",
        pad=10,
        fontweight="bold",
    )

    ieee_axes(ax)

    save_figure(
        fig,
        "figure2_retrieval_metrics",
    )
    # ==========================================================
# FIGURE 3
# GENERATION QUALITY
# ==========================================================

def generate_generation_quality():

    print("\nGenerating Figure 3 - Generation Quality...")

    generation = (
        df.groupby("Retriever")[
            [
                "Faithfulness",
                "AnswerRelevancy",
            ]
        ]
        .mean()
        .loc[ORDER]
    )

    metrics = [
        "Faithfulness",
        "Answer Relevancy",
    ]

    columns = [
        "Faithfulness",
        "AnswerRelevancy",
    ]

    x = np.arange(len(metrics))

    width = 0.24

    fig, ax = plt.subplots(figsize=BAR_FIGSIZE)

    for i, method in enumerate(ORDER):

        values = generation.loc[method, columns].values

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=LABELS[method],
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.6,
        )

        add_bar_labels(ax, bars)

    ax.set_ylabel(
        "Average Score",
        fontweight="bold",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        metrics,
        fontweight="bold",
    )

    # Use full scale without exaggerating differences
    ax.set_ylim(0, 0.65)

    ax.set_title(
        "Generation Quality Across Retrieval Methods",
        pad=10,
        fontweight="bold",
    )

    ieee_axes(ax)

    save_figure(
        fig,
        "figure3_generation_quality",
    )
    # ==========================================================
# FIGURE 4
# CHUNKING STRATEGY COMPARISON (RADAR CHART)
# ==========================================================

def generate_chunking_comparison():

    print("\nGenerating Figure 4 - Chunking Strategy Comparison...")

    metrics = [
        "Recall",
        "Precision",
        "Faithfulness",
        "AnswerRelevancy",
    ]

    chunking = (
        df.groupby("Chunker")[metrics]
        .mean()
        .reset_index()
    )

    labels = [
        "Recall",
        "Precision",
        "Faithfulness",
        "Answer\nRelevancy",
    ]

    N = len(labels)

    angles = np.linspace(
        0,
        2 * np.pi,
        N,
        endpoint=False,
    ).tolist()

    angles += angles[:1]

    fig, ax = plt.subplots(
        figsize=RADAR_FIGSIZE,
        subplot_kw=dict(polar=True),
    )

    radar_colors = [
        "#4C78A8",
        "#F2A541",
        "#72B36F",
        "#C44E52",
        "#8172B3",
    ]

    for i, (_, row) in enumerate(chunking.iterrows()):

        values = row[metrics].tolist()
        values += values[:1]

        ax.plot(
            angles,
            values,
            linewidth=2,
            color=radar_colors[i],
            label=get_chunker_label(row["Chunker"]),
        )

        ax.fill(
            angles,
            values,
            alpha=0.12,
            color=radar_colors[i],
        )

    ax.set_xticks(angles[:-1])

    ax.set_xticklabels(
        labels,
        fontsize=10,
        fontweight="bold",
    )

    ax.set_ylim(0, 1.0)

    ax.set_yticks(
        [0.2, 0.4, 0.6, 0.8, 1.0]
    )

    ax.set_yticklabels(
        ["0.2", "0.4", "0.6", "0.8", "1.0"],
        fontsize=8,
    )

    ax.grid(
        linestyle="--",
        alpha=0.35,
    )

    ax.set_title(
        "Comparison of Chunking Strategies",
        pad=10,
        fontweight="bold",
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=3,
        frameon=False,
    )

    save_figure(
        fig,
        "figure4_chunking_comparison",
    )
    # ==========================================================
# FIGURE 5
# DATASET × RETRIEVER HEATMAP
# ==========================================================

def generate_heatmap():

    print("\nGenerating Figure 5 - Dataset vs Retriever Heatmap...")

    heatmap = (
        df.groupby(["Dataset", "Retriever"])["Recall"]
        .mean()
        .unstack()
    )

    heatmap = heatmap[ORDER]

    fig, ax = plt.subplots(figsize=HEATMAP_FIGSIZE)

    im = ax.imshow(
        heatmap.values,
        cmap="YlGnBu",
        aspect="auto",
        vmin=0,
        vmax=1,
    )

    # X-axis

    ax.set_xticks(np.arange(len(heatmap.columns)))

    ax.set_xticklabels(
        [LABELS[col] for col in heatmap.columns],
        fontweight="bold",
    )

    # Y-axis

    ax.set_yticks(np.arange(len(heatmap.index)))

    ax.set_yticklabels(
        heatmap.index,
        fontweight="bold",
    )

    # Cell values

    for i in range(heatmap.shape[0]):
        for j in range(heatmap.shape[1]):

            value = heatmap.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black" if value < 0.75 else "white",
            )

    # Title

    ax.set_title(
        "Average Recall Across Datasets and Retrieval Methods",
        pad=10,
        fontweight="bold",
    )

    # Colour bar

    cbar = fig.colorbar(
        im,
        ax=ax,
        shrink=0.88,
    )

    cbar.set_label(
        "Average Recall",
        rotation=270,
        labelpad=18,
        fontweight="bold",
    )

    save_figure(
        fig,
        "figure5_heatmap",
    )
    # ==========================================================
# FIGURE 6
# RETRIEVAL LATENCY
# ==========================================================

def generate_latency_comparison():

    print("\nGenerating Figure 6 - Retrieval Latency...")

    latency = (
        df.groupby("Retriever")["Latency(ms)"]
        .mean()
        .loc[ORDER]
    )

    fig, ax = plt.subplots(figsize=LATENCY_FIGSIZE)

    methods = [LABELS[m] for m in ORDER]
    values = latency.values
    colors = [COLORS[m] for m in ORDER]

    bars = ax.barh(
        methods,
        values,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        height=0.55,
    )

    # Display latency values

    for bar in bars:

        width = bar.get_width()

        ax.text(
            width + max(values) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f} ms",
            va="center",
            fontsize=9,
        )

    ax.set_xlabel(
        "Average Latency (ms)",
        fontweight="bold",
    )

    ax.set_title(
        "Average Retrieval Latency",
        pad=10,
        fontweight="bold",
    )

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    save_figure(
        fig,
        "figure6_latency",
    )
# ==========================================================
# MAIN
# ==========================================================

def main():

    generate_retrieval_metrics()
    generate_generation_quality()
    generate_chunking_comparison()
    generate_heatmap()
    generate_latency_comparison()

    print("\n" + "=" * 70)
    print("All figures generated successfully!")
    print(f"Saved to: {GRAPH_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()