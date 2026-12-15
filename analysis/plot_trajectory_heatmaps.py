import argparse

import numpy as np

from analysis.plot_attention import plot_attention_phases


# Average attention matrices over a specified time window.
def average_window(attention, start, stop):

    window = attention[start:stop]

    if len(window) == 0:
        raise ValueError("Empty attention window.")

    # Average across simulation steps and attention heads.
    return window.mean(axis=(0, 1))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)

    # Specify phase boundaries using the actual fault schedule.
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)

    parser.add_argument("--window", default=20, type=int)

    parser.add_argument(
        "--out",
        default="results/attention_figures/09_attention_heatmaps.png"
    )

    args = parser.parse_args()

    data = np.load(args.input)

    attention = data["attention"]

    n_steps = len(attention)

    # Require valid before, during and after-fault intervals.
    if not 0 < args.start < args.end < n_steps:
        raise ValueError("Invalid fault phase boundaries.")

    before = average_window(
        attention,
        max(0, args.start - args.window),
        args.start
    )

    during = average_window(
        attention,
        args.start,
        min(args.end, args.start + args.window)
    )

    after = average_window(
        attention,
        args.end,
        min(n_steps, args.end + args.window)
    )

    plot_attention_phases(
        before,
        during,
        after,
        args.out
    )


if __name__ == "__main__":
    main()
