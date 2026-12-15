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
    # Keep the environment fixed when comparing team sizes.
    results = results[
        results["environment"] == "open"
    ]

    for model, group in results.groupby("model"):

        summary = group.groupby("robots")[
            "success_rate"
        ].agg(["mean", "std"])

        ax.errorbar(
            summary.index,
            summary["mean"],
            yerr=summary["std"].fillna(0),
            marker="o",
            capsize=4,
            label=MODEL_NAMES.get(model, model)
        )

    ax.set_xlabel("Number of robots")
    ax.set_ylabel("Mission success rate")

    ax.set_xticks([4, 8])
    ax.set_ylim(0, 1.05)

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, output)


# Plot the attention assigned to robots with triggered faults.
def plot_attention_over_time(results, output):

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        results["step"],
        results["fault_attention"],
        label="Learned attention"
    )

    ax.plot(
        results["step"],
        results["uniform_reference"],
        linestyle="--",
        label="Uniform attention reference"
    )

    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Attention mass")

    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, output)


# Plot how concentrated the attention distribution is over time.
def plot_entropy(results, output):

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        results["step"],
        results["entropy"]
    )

    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Normalized attention entropy")

    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)

    save_figure(fig, output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="results/attention_analysis"
    )

    parser.add_argument(
        "--out",
        default="results/attention_figures"
    )

    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)

    # Load the combined results produced in Task 17.
    results = pd.read_csv(
        root / "combined_results.csv"
    )

    plot_model_comparison(
        results,
        "delivered",
        "Mission success rate",
        out / "01_success_rate.png"
    )

    plot_model_comparison(
        results,
        "fault_cost",
        "Fault-induced performance drop",
        out / "02_fault_cost.png"
    )

    plot_fault_types(
        results,
        out / "03_fault_types.png"
    )

    # Generate generalization figures when results are available.
    generalization_path = root / "generalization.csv"

    if generalization_path.exists():

        generalization = pd.read_csv(
            generalization_path
        )

        plot_generalization(
            generalization,
            out / "04_generalization.png"
        )

        plot_scalability(
            generalization,
            out / "05_scalability.png"
        )
   # Generate attention figures for each recorded trajectory.
    for path in root.glob("*_metrics.csv"):

        trajectory = pd.read_csv(path)

        required = {
            "step",
            "entropy",
            "fault_attention",
            "uniform_reference"
        }

        if not required.issubset(trajectory.columns):
            continue

        plot_attention_over_time(
            trajectory,
            out / f"07_{path.stem}_attention.png"
        )

        plot_entropy(
            trajectory,
            out / f"08_{path.stem}_entropy.png"
        )
if __name__ == "__main__":
    main()

