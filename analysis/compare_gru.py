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
 # Positive values indicate an advantage for attention.
    summary = {
        "attention_success": attention["delivered"].mean(),
        "gru_success": gru["delivered"].mean(),
        "success_difference": paired["success_gain"].mean(),
        "fault_cost_reduction": (
            paired["fault_cost_reduction"].mean()
        ),
        "scenarios": len(paired)
    }

    return summary, paired
