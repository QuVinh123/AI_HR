"""Rebuild the report figures from the benchmark CSV files."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR

ACCURACY = "Triplet Acc (%)"
PRETRAINED = "Pre-trained "
FINETUNED = "Fine-Tuned "


def save_figure(fig, filename: str) -> None:
    path = RESULTS_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(path)


def plot_triplet_acc_comparison(benchmark: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(benchmark["Model"], benchmark[ACCURACY], color="#2563eb")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.axvline(50, color="#dc2626", linestyle="--", label="Random choice (50%)")
    ax.set(xlim=(0, 108), xlabel="Triplet Accuracy (%)", title="Triplet Accuracy by Method")
    ax.invert_yaxis()
    ax.legend()
    save_figure(fig, "chart_1_triplet_accuracy_comparison.png")


def plot_contrastive_impact(benchmark: pd.DataFrame) -> None:
    names = benchmark["Model"]
    pretrained = benchmark[names.str.startswith(PRETRAINED)].set_index(
        names[names.str.startswith(PRETRAINED)].str.removeprefix(PRETRAINED)
    )[ACCURACY]
    finetuned = benchmark[names.str.startswith(FINETUNED)].set_index(
        names[names.str.startswith(FINETUNED)].str.removeprefix(FINETUNED)
    )[ACCURACY]
    paired = pd.concat(
        [pretrained.rename("Pre-trained"), finetuned.rename("Fine-tuned")], axis=1, join="inner"
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    if paired.empty:
        ax.text(0.5, 0.5, "No models have both benchmark measurements.", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        paired.plot.bar(ax=ax, color=["#94a3b8", "#2563eb"], rot=0)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set(ylim=(0, 108), ylabel="Triplet Accuracy (%)", xlabel="")
    ax.set_title("Pre-trained and Fine-tuned Models")
    save_figure(fig, "chart_2_contrastive_impact.png")


def plot_roc_auc_f1(benchmark: pd.DataFrame) -> None:
    f1_column = "F1-Score (%)" if "F1-Score (%)" in benchmark else "F1 (opt-thresh)"
    metrics = benchmark.set_index("Model")[["ROC-AUC", f1_column]].copy()
    metrics["ROC-AUC"] *= 100
    metrics = metrics.rename(columns={"ROC-AUC": "ROC-AUC × 100"})
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics.plot.barh(ax=ax, color=["#6366f1", "#0ea5e9"])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set(xlim=(0, 108), xlabel="Score (0–100 scale)", ylabel="", title="ROC-AUC and F1 by Method")
    ax.invert_yaxis()
    save_figure(fig, "chart_3_roc_auc_f1_comparison.png")


def plot_accuracy_vs_latency(benchmark: pd.DataFrame) -> None:
    latency_column = "Latency (ms/triplet)" if "Latency (ms/triplet)" in benchmark else "Latency (ms/CV)"
    measured = benchmark.dropna(subset=[latency_column])
    fig, (acc_ax, time_ax) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    positions = np.arange(len(measured))
    accuracy = acc_ax.barh(positions, measured[ACCURACY], color="#2563eb")
    timings = time_ax.barh(positions, measured[latency_column], color="#dc2626")
    acc_ax.bar_label(accuracy, fmt="%.1f%%", padding=3)
    time_ax.bar_label(timings, fmt="%.1f ms", padding=3)
    acc_ax.set(yticks=positions, yticklabels=measured["Model"], xlim=(0, 108), xlabel=ACCURACY)
    time_ax.set(xlabel=latency_column)
    time_ax.margins(x=0.22)
    acc_ax.invert_yaxis()
    fig.suptitle("Accuracy and Inference Timing")
    save_figure(fig, "chart_4_accuracy_vs_latency_tradeoff.png")


if __name__ == "__main__":
    plt.style.use("seaborn-v0_8-whitegrid")
    single = pd.read_csv(RESULTS_DIR / "benchmark_results.csv")
    multi = pd.read_csv(RESULTS_DIR / "multi_model_benchmark_results.csv")
    plot_triplet_acc_comparison(single)
    plot_contrastive_impact(multi)
    plot_roc_auc_f1(single)
    plot_accuracy_vs_latency(multi)
