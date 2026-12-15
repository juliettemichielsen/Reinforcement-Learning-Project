import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_NAMES = {
    "standard": "MAPPO",
    "attention": "Attention-MAPPO",
    "uniform": "Uniform Attention",
    "matched_mlp": "Matched MLP",
    "gru": "GRU-MAPPO"
}
# Save a completed figure and release its memory.
def save_figure(fig, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout()
    fig.savefig(path, dpi=300)

    plt.close(fig)

    print("Saved:", path)


# Compare architecture performance across independent training seeds.
def plot_model_comparison(
    results,
    metric,
    ylabel,
    output
):

 # Average scenarios within each independent training run.
    per_seed = results.groupby(
        ["model", "training_seed"]
    )[metric].mean()

    # Calculate the mean and standard deviation across seeds.
    summary = per_seed.groupby("model").agg(
        ["mean", "std"]
    )

    names = [
        MODEL_NAMES.get(model, model)
        for model in summary.index
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        names,
        summary["mean"],
        yerr=summary["std"].fillna(0),
        capsize=5
    )

    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)

    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, output)


