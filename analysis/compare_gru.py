import pandas as pd

from analysis.compare_critics import pair_results


# Compare attention and GRU on identical scenario IDs.
def compare_attention_gru(attention_path, gru_path):
 attention = pd.read_csv(attention_path)
    gru = pd.read_csv(gru_path)

    # Treat GRU as the reference architecture.
    paired = pair_results(
        baseline=gru,
        experimental=attention
    )
