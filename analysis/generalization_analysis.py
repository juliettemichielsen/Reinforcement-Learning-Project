from pathlib import Path

import argparse
import pandas as pd


# Calculate performance relative to the original evaluation condition.
def generalization_gap(reference, transferred):

    # Positive values indicate worse performance after transfer.
    return reference - transferred


# Calculate the fraction of original performance retained.
def transfer_retention(reference, transferred):
 if reference == 0:
        return float("nan")

    return transferred / reference
# Load the results of all generalization experiments.
def collect_generalization(root):

    records = []

    for path in Path(root).glob("*/*/summary.csv"):

        df = pd.read_csv(path)
# Extract the architecture and seed from the run name.
        run_name = path.parent.parent.name

        model, seed = run_name.rsplit("_open_r4_s", 1)

        # Extract the evaluation environment and team size.
        environment, robots = path.parent.name.rsplit("_r", 1)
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
# Compare each transfer experiment against open four-robot performance.
def analyze_transfer(results):

    reference = results[
        (results["environment"] == "open")
        & (results["robots"] == 4)
    ][
        ["model", "training_seed", "success_rate"]
    ].rename(
        columns={"success_rate": "reference_success"}
    )

    # Match each experiment with its original evaluation condition.
    merged = results.merge(
        reference,
        on=["model", "training_seed"],
        how="left",
        validate="many_to_one"
    )

    if merged["reference_success"].isna().any():
        raise ValueError("Missing reference evaluation.")

    # Measure the change in performance after transfer.
    merged["generalization_gap"] = (
        merged["reference_success"]
        - merged["success_rate"]
    )
     merged["retention"] = [
        transfer_retention(reference, transferred)
        for reference, transferred in zip(
            merged["reference_success"],
            merged["success_rate"]
        )
    ]

    return merged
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

    results = collect_generalization(args.root)
    results = analyze_transfer(results)

    # Export one row per architecture, seed and evaluation condition.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(out, index=False)

    print(results.to_string(index=False))

 if __name__ == "__main__":
    main()
