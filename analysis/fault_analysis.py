import numpy as np
# Calculate the fraction of successful missions.
def success_rate(successes):
  successes = np.asarray(successes, dtype=float)
if successes.size == 0:
        raise ValueError("No mission results provided.")
return successes.mean()
