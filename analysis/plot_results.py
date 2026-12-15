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


# Extract the type of failure from the database fault description.
def get_fault_type(description):

    description = str(description)

    if description == "healthy":
        return "Healthy"

    # Keep multiple-fault scenarios in a separate category.
    faults = description.split(";")

    if len(faults) > 1:
        return "Multiple faults"

    return faults[0].split("|")[0].capitalize()


# Compare mission success for each fault category.
def plot_fault_types(results, output):

    results = results.copy()

    results["fault_type"] = results["faults"].apply(
        get_fault_type
    )

    # Average within each training seed first.
    per_seed = results.groupby(
        ["model", "training_seed", "fault_type"],
        as_index=False
    )["delivered"].mean()

    # Give each independent training seed equal weight.
    table = per_seed.pivot_table(
        index="fault_type",
        columns="model",
        values="delivered",
        aggfunc="mean"
    )

    table = table.rename(columns=MODEL_NAMES)

    ax = table.plot(
        kind="bar",
        figsize=(11, 5)
    )

    ax.set_ylabel("Mission success rate")
    ax.set_xlabel("Fault type")
    ax.set_ylim(0, 1.05)

    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Architecture")

    save_figure(ax.figure, output)


# Compare performance across environments and team sizes.
def plot_generalization(results, output):

    results = results.copy()

    results["condition"] = (
        results["environment"]
        + " / "
        + results["robots"].astype(str)
        + " robots"
    )

    table = results.pivot_table(
        index="condition",
        columns="model",
        values="success_rate",
        aggfunc="mean"
    )

    table = table.rename(columns=MODEL_NAMES)

    ax = table.plot(
        kind="bar",
        figsize=(12, 5)
    )

    ax.set_ylabel("Mission success rate")
    ax.set_xlabel("Evaluation condition")
    ax.set_ylim(0, 1.05)

    ax.tick_params(axis="x", rotation=25)

    save_figure(ax.figure, output)


# Isolate the effect of increasing the number of robots.
def plot_scalability(results, output):

    fig, ax = plt.subplots(figsize=(8, 5))



