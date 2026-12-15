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
