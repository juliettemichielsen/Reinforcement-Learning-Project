import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis.plot_results import (
    MODEL_NAMES,
    save_figure
)


# Load training logs from all critic architectures.
def load_training_logs(
    root,
    models,
    seeds,
    iteration_column,
    metric_column
):

    records = []

    for model in models:

        for seed in seeds:

            run = f"{model}_open_r4_s{seed}"

            path = Path(root) / run / "log.csv"

            if not path.exists():
                raise FileNotFoundError(path)

            df = pd.read_csv(path)

            # Require the selected iteration and metric columns.
            required = {
                iteration_column,
                metric_column
            }

            if not required.issubset(df.columns):

                raise ValueError(
                    f"{path}: available columns {list(df.columns)}"
                )

            df = df[
                [iteration_column, metric_column]
            ].copy()

            df.columns = ["iteration", "metric"]

            df["model"] = model
            df["seed"] = seed

            records.append(df)

    return pd.concat(records, ignore_index=True)


# Plot the mean learning curve and variability across training seeds.
def plot_learning_curves(results, output):

    fig, ax = plt.subplots(figsize=(10, 5))

    for model, group in results.groupby("model"):

        summary = group.groupby("iteration")[
            "metric"
        ].agg(["mean", "std"])

        iterations = summary.index.to_numpy()
        mean = summary["mean"].to_numpy()
        std = summary["std"].fillna(0).to_numpy()

        line, = ax.plot(
            iterations,
            mean,
            label=MODEL_NAMES.get(model, model)
        )

        # Show one standard deviation across independent training runs.
        ax.fill_between(
            iterations,
            mean - std,
            mean + std,
            color=line.get_color(),
            alpha=0.15
        )

    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Training metric")

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--root", default="runs")

    parser.add_argument(
        "--iteration",
        default="iter"
    )

    parser.add_argument(
        "--metric",
        required=True
    )

    parser.add_argument(
        "--out",
        default="results/attention_figures/06_learning_curves.png"
    )

    args = parser.parse_args()

    results = load_training_logs(
        args.root,
        ["standard", "attention", "uniform", "matched_mlp"],
        [0, 1, 2],
        args.iteration,
        args.metric
    )

    plot_learning_curves(results, args.out)


if __name__ == "__main__":
    main()
