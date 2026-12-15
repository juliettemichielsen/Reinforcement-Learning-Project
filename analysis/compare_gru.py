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
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--attention", required=True)
    parser.add_argument("--gru", required=True)

    parser.add_argument(
        "--out",
        default="results/attention_analysis/gru_comparison"
    )

    args = parser.parse_args()

    summary, paired = compare_attention_gru(
        args.attention,
        args.gru
    )

    output = Path(args.out)

    output.mkdir(
        parents=True,
        exist_ok=True
    )
 # Save the overall comparison.
    pd.DataFrame([summary]).to_csv(
        output / "summary.csv",
        index=False
    )

    # Save the individual matched scenario comparisons.
    paired.to_csv(
        output / "paired_results.csv",
        index=False
    )

    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
