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
# Require one experimental result per baseline result.
    if baseline.shape != experimental.shape:
        raise ValueError("Results must contain matched pairs.")
  if baseline.ndim != 1 or baseline.size == 0:
        raise ValueError("Expected nonempty one-dimensional arrays.")
# Calculate the difference for each matched observation.
    differences = experimental - baseline
 # Initialize a reproducible random number generator.
    rng = np.random.default_rng(seed)
 estimates = np.empty(n_bootstrap)

    # Resample complete pairs rather than individual model results.
    for i in range(n_bootstrap):

        sample = rng.choice(
            differences,
            size=len(differences),
            replace=True
        )
 estimates[i] = sample.mean()

    # Estimate the lower and upper confidence interval limits.
    lower, upper = np.percentile(
        estimates,
        [2.5, 97.5]
    )

    return {
        "mean_difference": float(differences.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper)
    }
