import pandas as pd

from analysis.compare_critics import pair_results


# Compare attention and GRU on identical scenario IDs.
def compare_attention_gru(attention_path, gru_path):
