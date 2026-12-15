import numpy as np


# Calculate a bootstrap confidence interval for paired differences.
def paired_bootstrap(
    baseline,
    experimental,
    n_bootstrap=10000,
    seed=0
):
