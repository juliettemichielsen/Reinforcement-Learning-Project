import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# Calculate normalized attention entropy at each timestep.
def compute_entropy(attention):

    attention = np.asarray(attention)

    n_agents = attention.shape[-1]

    if n_agents <= 1:
        return np.zeros(attention.shape[0])

    # Avoid numerical errors when attention weights are zero.
    safe = np.clip(attention, 1e-12, 1)

    entropy = -(attention * np.log(safe)).sum(axis=-1)

    # Normalize entropy to compare different team sizes.
    entropy /= np.log(n_agents)

    # Average across attention heads and query robots.
    return entropy.mean(axis=(1, 2))


# Calculate attention allocated to faulty robots.
def compute_fault_attention(
    attention,
    trigger_steps,
    fault_robots,
    active_faults=None
):

    n_steps = attention.shape[0]
    n_agents = attention.shape[-1]

    mass = np.zeros(n_steps)
    uniform_reference = np.zeros(n_steps)

    # Validate the active fault mask when available.
    if active_faults is not None:

        active_faults = np.asarray(active_faults, dtype=bool)

        if active_faults.shape != (n_steps, n_agents):
            raise ValueError("Invalid active fault mask dimensions.")

    for step in range(n_steps):

        if active_faults is not None:

            # Identify robots that are currently faulty.
            robots = np.flatnonzero(active_faults[step]).tolist()

        else:

            # Support older trajectories containing fault onset only.
            robots = sorted({
                int(robot)
                for trigger, robot in zip(
                    trigger_steps[step],
                    fault_robots[step]
                )
                if trigger >= 0 and 0 <= robot < n_agents
            })

        if not robots:
            continue

        # Select attention weights assigned to faulty key robots.
        selected = attention[step][..., robots]

        # Sum across faulty robots and average across heads and queries.
        mass[step] = selected.sum(axis=-1).mean()

        # Expected attention mass under uniform allocation.
        uniform_reference[step] = len(robots) / n_agents

    return mass, uniform_reference


# Convert a recorded trajectory into attention metrics.
def analyze_trajectory(path):

    with np.load(path, allow_pickle=False) as data:

        attention = data["attention"]

        trigger_steps = data["trigger_steps"]
        fault_robots = data["fault_robots"]

        active_faults = (
            data["active_faults"]
            if "active_faults" in data.files
            else None
        )

    # Verify the time, head, query and key dimensions.
    if attention.ndim != 4:
        raise ValueError("Expected four attention dimensions.")

    if attention.shape[-2] != attention.shape[-1]:
        raise ValueError("Attention matrices must be square.")

    if attention.size == 0:
        raise ValueError("Empty attention trajectory.")

    if not np.isfinite(attention).all():
        raise ValueError("Non-finite attention weights.")

    if np.any(attention < 0):
        raise ValueError("Negative attention weights.")

    # Each attention row must represent a probability distribution.
    np.testing.assert_allclose(
        attention.sum(axis=-1),
        1,
        atol=1e-5
    )

    # Calculate attention allocated to faulty robots.
    mass, reference = compute_fault_attention(
        attention,
        trigger_steps,
        fault_robots,
        active_faults=active_faults
    )

    # Warn when temporary fault recovery cannot be identified.
    if active_faults is None:
        print(
            "Warning: active fault masks unavailable. "
            "Metrics represent previously triggered faults."
        )

    # Assemble timestep-level metrics.
    return pd.DataFrame({
        "step": np.arange(len(attention)),
        "entropy": compute_entropy(attention),
        "fault_attention": mass,
        "uniform_reference": reference,
        "attention_difference": mass - reference
    })


# Analyze a saved trajectory and export its metrics.
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)

    parser.add_argument(
        "--out",
        default="results/attention_analysis/trajectory_metrics.csv"
    )

    args = parser.parse_args()

    results = analyze_trajectory(args.input)

    output = Path(args.out)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output, index=False)

    print(results.head())
    print("Saved:", output)


if __name__ == "__main__":
    main()
