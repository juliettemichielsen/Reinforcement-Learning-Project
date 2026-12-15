import numpy as np
# Calculate the fraction of successful missions.
def success_rate(successes):
  successes = np.asarray(successes, dtype=float)
if successes.size == 0:
        raise ValueError("No mission results provided.")
return successes.mean()
# Calculate the performance decrease caused by robot failures.
def fault_cost(healthy, faulted):

    healthy = np.asarray(healthy, dtype=float)
    faulted = np.asarray(faulted, dtype=float)
 # Compare results from matched scenario pairs.
    if healthy.shape != faulted.shape:
        raise ValueError("Scenario pairs must have matching shapes.")
 if healthy.size == 0:
        raise ValueError("No scenario pairs provided.")

    # Positive values indicate degradation under faults.
    return np.mean(healthy - faulted)
# Calculate the relative fraction of healthy performance retained.
def performance_retention(healthy, faulted):

    healthy_rate = success_rate(healthy)
    faulted_rate = success_rate(faulted)

    # Relative retention is undefined when healthy success is zero.
    if healthy_rate == 0:
        return np.nan

    return faulted_rate / healthy_rate
