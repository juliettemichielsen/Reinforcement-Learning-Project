"""Compare V2 and V3 training configurations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V2 = Path("results/dataset_curriculum_v2")
V3 = Path("results/dataset_curriculum_v3")

old = pd.read_csv(V2 / "per_seed_metrics.csv")
new = pd.read_csv(V3 / "per_seed_metrics.csv")

KEYS = ["split", "robots", "arm", "seed"]

paired = old.merge(
    new,
    on=KEYS,
    suffixes=("_v2", "_v3"),
    validate="one_to_one",
)

assert len(paired) == 140

METRICS = [
    "faulty_pct",
    "faulty_capped_steps",
    "fault_cost_pp",
]

records = []

for metric in METRICS:
    paired[f"{metric}_change"] = (
        paired[f"{metric}_v3"]
        - paired[f"{metric}_v2"]
    )

    for (split, arm), group in paired.groupby(["split", "arm"]):
        delta = (
            group.groupby("seed")[f"{metric}_change"]
            .mean()
        )

        assert len(delta) == 7

        mean = delta.mean()
        sd = delta.std(ddof=1)
        margin = (
            stats.t.ppf(0.975, 6)
            * sd / np.sqrt(7)
        )

        p = (
            stats.ttest_1samp(delta, 0).pvalue
            if sd > 0
            else (1.0 if mean == 0 else np.nan)
        )

        records.append({
            "split": split,
            "arm": arm,
            "metric": metric,
            "n_seeds": len(delta),
            "v2_mean": group[f"{metric}_v2"].mean(),
            "v3_mean": group[f"{metric}_v3"].mean(),
            "mean_change": mean,
            "ci_low": mean - margin,
            "ci_high": mean + margin,
            "p_value": p,
        })

out = pd.DataFrame(records)

out["p_holm"] = np.nan

p = out.p_value.dropna().sort_values()

out.loc[p.index, "p_holm"] = np.minimum(
    1.0,
    np.maximum.accumulate(
        p.to_numpy() * np.arange(len(p), 0, -1)
    )
)

paired.to_csv(V3 / "version_paired_metrics.csv", index=False)
out.to_csv(V3 / "version_comparison.csv", index=False)

arms = ["natural", "matched", "forward", "reverse", "optimized"]

for split in ("test", "heldout"):
    sub = out[
        (out.split == split)
        & (out.metric == "faulty_pct")
    ].set_index("arm").reindex(arms)

    x = np.arange(len(arms))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        x - width / 2,
        sub.v2_mean,
        width,
        label="V2: 200 rounds",
    )

    ax.bar(
        x + width / 2,
        sub.v3_mean,
        width,
        label="V3: 800 rounds",
    )

    ax.set_xticks(x, [a.title() for a in arms])
    ax.set_ylabel("Faulty mission success (%)")
    ax.set_title(f"V2 versus V3: {split} performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    for ext in ("png", "pdf"):
        fig.savefig(
            V3 / "figures" / f"version_{split}.{ext}",
            dpi=300,
        )

    plt.close(fig)

print(out.round(4).to_string(index=False))

print(
    "\nIMPORTANT: V2 versus V3 compares training configurations, "
    "not an isolated training-duration effect. "
    "Training and evaluation devices also changed."
)
