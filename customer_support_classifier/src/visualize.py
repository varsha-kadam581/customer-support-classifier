"""
visualize.py
------------
All Matplotlib charts live here. Each function RETURNS a figure so that the
same code is used by train.py (saves PNG files) and app.py (shows in Streamlit).
"""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# One consistent, readable colour palette
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D"]
PRIORITY_COLORS = {"Low": "#54A24B", "Medium": "#F2B134", "High": "#E45756"}


def _style_axes(ax):
    """Light clean-up shared by all charts."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def plot_distribution(series, title, colors=None):
    """Horizontal bar chart of value counts (used for category and priority)."""
    counts = series.value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    bar_colors = [colors.get(k, PALETTE[0]) for k in counts.index] if colors else PALETTE[0]
    bars = ax.barh(counts.index, counts.values, color=bar_colors)
    for bar, value in zip(bars, counts.values):
        ax.text(value + counts.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                str(value), va="center", fontsize=9)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Number of tickets")
    ax.set_xlim(0, counts.max() * 1.12)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_model_comparison(task_metrics, title):
    """
    Grouped bar chart comparing models on the test set.
    `task_metrics` is metrics["category"] or metrics["priority"] from metrics.json.
    """
    names = list(task_metrics["models"].keys())
    measures = [("accuracy", "Accuracy"), ("precision_macro", "Precision"),
                ("recall_macro", "Recall"), ("f1_macro", "F1 (macro)")]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (key, label) in enumerate(measures):
        values = [task_metrics["models"][n]["test"][key] for n in names]
        ax.bar(x + (i - 1.5) * width, values, width, label=label, color=PALETTE[i])
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title, fontweight="bold")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, labels, title):
    """Heatmap-style confusion matrix with the counts written in each cell."""
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontweight="bold")
    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_top_words(clean_texts, n=15, title="Most frequent words in tickets"):
    """Bar chart of the most common words after preprocessing."""
    counter = Counter(word for text in clean_texts for word in text.split())
    top = counter.most_common(n)[::-1]          # reverse so the biggest is on top
    words = [w for w, _ in top]
    counts = [c for _, c in top]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(words, counts, color=PALETTE[0])
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Frequency")
    _style_axes(ax)
    fig.tight_layout()
    return fig
