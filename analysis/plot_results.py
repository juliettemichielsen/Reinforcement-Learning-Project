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




