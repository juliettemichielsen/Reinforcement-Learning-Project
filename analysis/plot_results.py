import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_NAMES = {
    "standard": "MAPPO",
    "attention": "Attention-MAPPO",
    "uniform": "Uniform Attention",
    "matched_mlp": "Matched MLP",
    "gru": "GRU-MAPPO"
}
# Save a completed figure and release its memory.
def save_figure(fig, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout()
    fig.savefig(path, dpi=300)

    plt.close(fig)

    print("Saved:", path)


# Compare architecture performance across independent training seeds.
def plot_model_comparison(
    results,
    metric,
    ylabel,
    output
):

   
