import numpy as np


# Calculate a bootstrap confidence interval for paired differences.
def paired_bootstrap(
    baseline,
    experimental,
    n_bootstrap=10000,
    seed=0
):
 baseline = np.asarray(baseline, dtype=float)
 experimental = np.asarray(experimental, dtype=float)
