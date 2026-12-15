import argparse
from pathlib import Path

import numpy as np
import pandas as pd
# Calculate attention entropy at each simulation step.
def compute_entropy(attention):

    safe = np.clip(attention, 1e-12, 1)

    entropy = -(attention * np.log(safe)).sum(axis=-1)

    n_agents = attention.shape[-1]
# Normalize entropy so that different team sizes are comparable.
    if n_agents <= 1:
        return np.zeros(attention.shape[0])

    entropy /= np.log(n_agents)

    # Average across heads and query robots.
    return entropy.mean(axis=(1, 2))
# Measure attention assigned to robots whose faults have started.
def compute_fault_attention(
    attention,
    trigger_steps,
    fault_robots
):

    n_steps = attention.shape[0]
    n_agents = attention.shape[-1]

    mass = np.zeros(n_steps)
    uniform_reference = np.zeros(n_steps)
for step in range(n_steps):

        # Identify robots associated with triggered faults.
        robots = {
            int(robot)
            for trigger, robot in zip(
                trigger_steps[step],
                fault_robots[step]
            )
            if trigger >= 0 and 0 <= robot < n_agents
        }

        if not robots:
            continue

        # Sum attention assigned to the affected key robots.
        selected = attention[step][..., sorted(robots)]

        mass[step] = selected.sum(axis=-1).mean()

        # Calculate the expected mass under uniform attention.
        uniform_reference[step] = len(robots) / n_agents

    return mass, uniform_reference
# Convert a recorded trajectory into a table of attention metrics.
def analyze_trajectory(path):

    data = np.load(path)

    attention = data["attention"]

    # Verify the expected time, head, query and key dimensions.
    if attention.ndim != 4:
        raise ValueError("Expected four attention dimensions.")

    if attention.shape[-2] != attention.shape[-1]:
        raise ValueError("Attention matrices must be square.")
 # Every attention row should represent a probability distribution.
    np.testing.assert_allclose(
        attention.sum(axis=-1),
        1,
        atol=1e-5
    )

    mass, reference = compute_fault_attention(
        attention,
        data["trigger_steps"],
        data["fault_robots"]
    )

    return pd.DataFrame({
        "step": np.arange(len(attention)),
        "entropy": compute_entropy(attention),
        "fault_attention": mass,
        "uniform_reference": reference,
        "attention_difference": mass - reference
    })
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
