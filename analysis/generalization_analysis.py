import argparse
from pathlib import Path

import pandas as pd


# Calculate performance degradation relative to the reference condition.
def generalization_gap(reference, transferred):

    return reference - transferred


# Calculate the fraction of reference performance retained.
def transfer_retention(reference, transferred):

    if reference == 0:
        return float("nan")

    return transferred / reference


# Load the results of all generalization experiments.
def collect_generalization(root):

    records = []

    for path in sorted(Path(root).glob("*/*/summary.csv")):

        df = pd.read_csv(path)

        # Extract the architecture and training seed.
        run_name = path.parent.parent.name

        model, seed = run_name.rsplit("_open_r4_s", 1)

        # Extract the evaluation environment and team size.
        environment, robots = path.parent.name.rsplit("_r", 1)

        # Verify that evaluation results are available.
        required = {"delivered", "fault_cost"}

        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"{path}: missing columns {missing}")

        if df.empty:
            raise ValueError(f"{path}: empty evaluation results")

        # Record performance for this evaluation condition.
        records.append({
            "model": model,
            "training_seed": int(seed),
            "environment": environment,
            "robots": int(robots),
            "success_rate": df["delivered"].mean(),
            "fault_cost": df["fault_cost"].mean(),
            "scenarios": len(df)
        })

    if not records:
        raise ValueError("No generalization results found.")

    return pd.DataFrame(records)


# Compare each evaluation condition against the reference.
def analyze_transfer(results):

    # Reference: open environment with four robots.
    reference = results[
        (results["environment"] == "open")
        & (results["robots"] == 4)
    ][
        ["model", "training_seed", "success_rate"]
    ].rename(
        columns={"success_rate": "reference_success"}
    )

    # Match each model and seed to its own reference performance.
    merged = results.merge(
        reference,
        on=["model", "training_seed"],
        how="left",
        validate="many_to_one"
    )

    # Every transfer experiment requires a reference evaluation.
    if merged["reference_success"].isna().any():
        raise ValueError("Missing reference evaluation.")

    # Calculate absolute performance degradation.
    merged["generalization_gap"] = generalization_gap(
        merged["reference_success"],
        merged["success_rate"]
    )

    # Calculate relative performance retention.
    merged["retention"] = [
        transfer_retention(reference, transferred)
        for reference, transferred in zip(
            merged["reference_success"],
            merged["success_rate"]
        )
    ]

    return merged


# Execute the generalization analysis.
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="results/generalization"
    )

    parser.add_argument(
        "--out",
        default="results/attention_analysis/generalization.csv"
    )

    args = parser.parse_args()

    # Load evaluation results.
    results = collect_generalization(args.root)

    # Calculate transfer performance.
    results = analyze_transfer(results)

    # Create the output directory.
    out = Path(args.out)

    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export one row per architecture, seed and condition.
    results.to_csv(out, index=False)

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
