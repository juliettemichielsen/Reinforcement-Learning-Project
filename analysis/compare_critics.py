from pathlib import Path

import argparse
import numpy as np
import pandas as pd
# Load the scenario-level results for one trained model.
def load_results(path, model, seed):

    df = pd.read_csv(path)

    # Check that the required evaluation metrics are available.
    required = {
        "id", "env", "robots", "faults",
        "delivered", "fault_cost",
        "mean_steps_to_delivery"
    }
