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
