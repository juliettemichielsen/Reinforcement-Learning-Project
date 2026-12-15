import numpy as np


# Estimate a confidence interval for paired performance differences.
def paired_bootstrap(
    baseline,
    experimental,
    n_bootstrap=10000,
    seed=0
):

    # Convert evaluation results into numerical arrays.
    baseline = np.asarray(baseline, dtype=float)
    experimental = np.asarray(experimental, dtype=float)

    # Require one-dimensional arrays of matched results.
    if baseline.ndim != 1 or experimental.ndim != 1:
        raise ValueError("Expected one-dimensional arrays.")

    if baseline.shape != experimental.shape:
        raise ValueError("Results must contain matched pairs.")

    if baseline.size == 0:
        raise ValueError("No paired results provided.")

    if not np.isfinite(baseline).all():
        raise ValueError("Non-finite baseline results.")

    if not np.isfinite(experimental).all():
        raise ValueError("Non-finite experimental results.")

    if n_bootstrap <= 0:
        raise ValueError("Number of bootstrap samples must be positive.")

    # Calculate the performance difference for each matched scenario.
    differences = experimental - baseline

    # Calculate the observed mean performance difference.
    mean_difference = float(differences.mean())

    # Initialize a reproducible random number generator.
    rng = np.random.default_rng(seed)

    n_samples = len(differences)

    bootstrap_means = np.empty(n_bootstrap)

    # Resample paired differences with replacement.
    for i in range(n_bootstrap):

        indices = rng.integers(
            0,
            n_samples,
            size=n_samples
        )

        bootstrap_means[i] = differences[indices].mean()

    # Estimate the 95% percentile confidence interval.
    ci_lower, ci_upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    return {
        "mean_difference": mean_difference,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper)
    }
