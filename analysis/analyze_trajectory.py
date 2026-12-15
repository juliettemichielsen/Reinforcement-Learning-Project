import argparse
from pathlib import Path

import numpy as np
import pandas as pd
# Calculate attention entropy at each simulation step.
def compute_entropy(attention):

    safe = np.clip(attention, 1e-12, 1)

    entropy = -(attention * np.log(safe)).sum(axis=-1)

    n_agents = attention.shape[-1]
