from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Visualize attention before, during and after a robot failure.
def plot_attention_phases(
    before,
    during,
    after,
    output_path
):

    matrices = [
        np.asarray(before),
        np.asarray(during),
        np.asarray(after)
    ]
# Use identical scales to make the phases comparable.
    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4),
        constrained_layout=True
    )

    titles = [
        "Before fault",
        "During fault",
        "After fault"
    ]
 for ax, matrix, title in zip(
        axes, matrices, titles
    ):

        image = ax.imshow(
            matrix,
            vmin=0,
            vmax=1,
            cmap="viridis"
        )
        ax.set_title(title)
        ax.set_xlabel("Key robot")
        ax.set_ylabel("Query robot")

        n_agents = matrix.shape[0]

        ax.set_xticks(range(n_agents))
        ax.set_yticks(range(n_agents))
# Add a shared color scale for all attention matrices.
    fig.colorbar(
        image,
        ax=axes,
        label="Attention weight"
    )
 # Create the output directory if necessary.
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
# Save the figure for subsequent experimental analysis.
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
