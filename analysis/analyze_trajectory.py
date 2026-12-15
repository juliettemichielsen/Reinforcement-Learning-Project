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
