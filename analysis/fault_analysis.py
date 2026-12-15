import numpy as np


# Calculate the proportion of successful missions.
def success_rate(delivered):

    delivered = np.asarray(delivered, dtype=float)

    if delivered.size == 0:
        raise ValueError("No mission results provided.")

    return float(np.mean(delivered))


# Calculate performance degradation caused by faults.
def fault_cost(healthy, faulted):

    healthy = np.asarray(healthy, dtype=float)
    faulted = np.asarray(faulted, dtype=float)

    # Healthy and faulted results must represent matched scenarios.
    if healthy.shape != faulted.shape:
        raise ValueError(
            "Healthy and faulted results must have matching shapes."
        )

    if healthy.size == 0:
        raise ValueError("No paired mission results provided.")

    # Positive values indicate degradation under faults.
    return float(np.mean(healthy - faulted))


# Calculate the fraction of healthy performance retained under faults.
def performance_retention(healthy, faulted):

    healthy = np.asarray(healthy, dtype=float)
    faulted = np.asarray(faulted, dtype=float)

    if healthy.shape != faulted.shape:
        raise ValueError(
            "Healthy and faulted results must have matching shapes."
        )

    healthy_success = success_rate(healthy)
    faulted_success = success_rate(faulted)

    # Retention is undefined when healthy performance is zero.
    if healthy_success == 0:
        return float("nan")

    return float(faulted_success / healthy_success)
