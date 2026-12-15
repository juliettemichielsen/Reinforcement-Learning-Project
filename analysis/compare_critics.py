import argparse
from pathlib import Path

import pandas as pd


# Load scenario-level evaluation results for one trained model.
def load_results(path, model, seed):

    df = pd.read_csv(path)

    # Verify that all required evaluation metrics are available.
    required = {
        "id",
        "env",
        "robots",
        "faults",
        "delivered",
        "fault_cost",
        "mean_steps_to_delivery"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Identify the architecture and training seed.
    df["model"] = model
    df["training_seed"] = seed

    # Each scenario must appear only once per evaluation.
    if df["id"].duplicated().any():
        raise ValueError("Duplicate scenario IDs.")

    return df


# Match baseline and experimental results by scenario ID.
def pair_results(baseline, experimental):

    # Reject comparisons involving different scenario sets.
    if set(baseline["id"]) != set(experimental["id"]):
        raise ValueError("Models evaluated on different scenarios.")

    # Match each experimental scenario to its baseline counterpart.
    paired = baseline.merge(
        experimental,
        on="id",
        suffixes=("_baseline", "_experimental"),
        validate="one_to_one"
    )

    # Positive values indicate improved mission success.
    paired["success_gain"] = (
        paired["delivered_experimental"]
        - paired["delivered_baseline"]
    )

    # Positive values indicate reduced degradation under faults.
    paired["fault_cost_reduction"] = (
        paired["fault_cost_baseline"]
        - paired["fault_cost_experimental"]
    )

    return paired


# Summarize the performance of each model and training seed.
def summarize_models(results):

    return results.groupby(
        ["model", "training_seed", "env", "robots"],
        as_index=False
    ).agg(
        success_rate=("delivered", "mean"),
        mean_fault_cost=("fault_cost", "mean"),
        mean_delivery_steps=("mean_steps_to_delivery", "mean"),
        scenarios=("id", "nunique")
    )


# Compare every experimental model against standard MAPPO.
def compare_models(results):

    comparisons = []

    # Compare models trained with the same random seed.
    for seed, group in results.groupby("training_seed"):

        baseline = group[group["model"] == "standard"]

        if baseline.empty:
            raise ValueError(f"Missing baseline for seed {seed}")

        for model, experimental in group.groupby("model"):

            if model == "standard":
                continue

            paired = pair_results(baseline, experimental)

            paired["model"] = model
            paired["training_seed"] = seed

            comparisons.append(paired)

    if not comparisons:
        raise ValueError("No experimental comparisons available.")

    return pd.concat(comparisons, ignore_index=True)


# Load benchmark results and export comparative metrics.
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="results/database"
    )

    parser.add_argument(
        "--out",
        default="results/attention_analysis"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "standard",
            "attention",
            "uniform",
            "matched_mlp"
        ]
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2]
    )

    args = parser.parse_args()

    results = []

    # Load evaluation results for every architecture and seed.
    for seed in args.seeds:

        for model in args.models:

            run_name = f"{model}_open_r4_s{seed}"

            path = Path(args.root) / run_name / "summary.csv"

            # Stop if a required benchmark has not been completed.
            if not path.exists():
                raise FileNotFoundError(path)

            results.append(
                load_results(path, model, seed)
            )

    # Combine all architectures into one evaluation table.
    results = pd.concat(results, ignore_index=True)

    # Calculate aggregate performance metrics.
    summary = summarize_models(results)

    # Calculate paired scenario-level improvements.
    paired = compare_models(results)

    # Create the output directory.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Export results for subsequent analysis and visualization.
    results.to_csv(
        out / "combined_results.csv",
        index=False
    )

    summary.to_csv(
        out / "model_summary.csv",
        index=False
    )

    paired.to_csv(
        out / "paired_comparisons.csv",
        index=False
    )

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
