from pathlib import Path

import argparse
import pandas as pd


# Calculate performance relative to the original evaluation condition.
def generalization_gap(reference, transferred):

    # Positive values indicate worse performance after transfer.
    return reference - transferred


# Calculate the fraction of original performance retained.
def transfer_retention(reference, transferred):
 if reference == 0:
        return float("nan")

    return transferred / reference
