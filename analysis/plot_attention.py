from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Visualize attention allocation across three fault phases.
def plot_attention_phases(before, during, after, output_path):

    matrices = [
        np.asarray(before),
        np.asarray(during),
        np.asarray(after)
    ]

    titles = [
        "Before fault",
        "During fault",
        "After fault"
    ]

    # Verify that all attention matrices have matching dimensions.
    shape = matrices[0].shape

    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("Expected square attention matrices.")

    for matrix in matrices:

        if matrix.shape != shape:
            raise ValueError("Attention matrix dimensions must match.")

        if not np.isfinite(matrix).all():
            raise ValueError("Attention weights must be finite.")

        if np.any(matrix < 0) or np.any(matrix > 1):
            raise ValueError("Attention weights must lie in [0, 1].")

    n_agents = shape[0]

    # Create one subplot for each fault phase.
    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4),
        constrained_layout=True
    )

    for ax, matrix, title in zip(axes, matrices, titles):

        # Use the same probability scale across all phases.
        image = ax.imshow(
            matrix,
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        ax.set_title(title)

        # Rows represent queries and columns represent keys.
        ax.set_xlabel("Key robot")
        ax.set_ylabel("Query robot")

        ax.set_xticks(range(n_agents))
        ax.set_yticks(range(n_agents))

        ax.set_xticklabels(range(1, n_agents + 1))
        ax.set_yticklabels(range(1, n_agents + 1))

    # Add a shared colorbar for direct comparison.
    fig.colorbar(
        image,
        ax=axes,
        label="Attention weight",
        shrink=0.8
    )

    # Create the destination directory if necessary.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Export a high-resolution figure for the report.
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
