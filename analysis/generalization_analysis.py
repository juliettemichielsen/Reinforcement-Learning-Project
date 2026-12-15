from pathlib import Path

import argparse
import pandas as pd


# Calculate performance relative to the original evaluation condition.
def generalization_gap(reference, transferred):
