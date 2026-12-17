from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "final_analysis"
OUT.mkdir(exist_ok=True)

MODELS = ["standard", "attention", "uniform", "matched_mlp"]
SEEDS = [0, 1, 2]
ITERS = [16, 32, 48, 64, 80, 88]

LABELS = {
    "standard": "Standard MAPPO",
    "attention": "Learned attention",
    "uniform": "Uniform attention",
    "matched_mlp": "Matched MLP",
}

COLORS = {
    "standard": "#64748b",
    "attention": "#2563eb",
    "uniform": "#16a34a",
    "matched_mlp": "#ea580c",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

def save(fig, name):
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight"
        )
    plt.close(fig)

# 1. Validate common development checkpoints

rows = []
reference_ids = None

for model in MODELS:
    for seed in SEEDS:
        for iteration in ITERS:
            path = (
                ROOT / "convergence_gpu"
                / f"convergence_gpu_{model}_s{seed}"
                / f"iter_{iteration:06d}"
                / "summary.csv"
            )

            assert path.exists(), f"Missing: {path}"

            df = pd.read_csv(path)

            assert len(df) == 24, path
            assert df["id"].nunique() == 24, path
            assert df["episodes"].eq(20).all(), path
            assert df["robots"].eq(4).all(), path
            assert df["split"].eq("dev").all(), path
            assert df["env"].eq("open").all(), path
            assert np.isfinite(df["delivered"]).all(), path
            assert df["delivered"].between(0, 1).all(), path

            ids = set(df["id"])

            if reference_ids is None:
                reference_ids = ids

            assert ids == reference_ids, path

            rows.append({
                "model": model,
                "seed": seed,
                "iteration": iteration,
                "frames": iteration * 79200,
                "delivery": 100 * df["delivered"].mean(),
            })

dev = pd.DataFrame(rows)

assert len(dev) == 72

dev.to_csv(OUT / "development_seed_results.csv", index=False)

summary = (
    dev.groupby(["model", "iteration", "frames"])
    ["delivery"]
    .agg(["mean", "std"])
    .reset_index()
)

summary.to_csv(
    OUT / "development_summary.csv",
    index=False
)

print("PASS: all 72 common development evaluations")
print(summary.round(3).to_string(index=False))

# 2. Development learning curves

fig, ax = plt.subplots(figsize=(7.5, 4.5))

for model in MODELS:
    d = summary[summary["model"] == model].sort_values("frames")

    x = d["frames"].to_numpy() / 1e6
    y = d["mean"].to_numpy()
    sd = d["std"].to_numpy()

    ax.plot(
        x, y,
        marker="o",
        linewidth=2,
        label=LABELS[model],
        color=COLORS[model]
    )

    ax.fill_between(
        x, y - sd, y + sd,
        color=COLORS[model],
        alpha=0.12
    )

ax.set_xlabel("Training frames (millions)")
ax.set_ylabel("Development delivery (%)")
ax.set_ylim(0, 100)
ax.grid(alpha=0.2)
ax.legend(frameon=False)

save(fig, "01_learning_curves")

# 3. Test benchmark

early = pd.read_csv(
    ROOT / "overnight_gpu/final_summary.csv"
)

late = pd.read_csv(
    ROOT / "final_gpu_88/final_summary.csv"
)

early["frames"] = 2534400
late["frames"] = 6969600

test = pd.concat([early, late], ignore_index=True)

assert len(test) == 16
assert not test.duplicated(
    ["model", "robots", "frames"]
).any()
assert np.isfinite(test[["mean", "std"]]).all().all()

test.to_csv(OUT / "test_summary.csv", index=False)

# 4. Four-robot architectural comparison

fig, ax = plt.subplots(figsize=(7.5, 4.5))

x = np.arange(len(MODELS))
width = 0.34

for j, (frames, label, color) in enumerate([
    (2534400, "2.53M frames", "#94a3b8"),
    (6969600, "6.97M frames", "#2563eb")
]):
    d = test[
        (test["robots"] == 4)
        & (test["frames"] == frames)
    ].set_index("model").loc[MODELS]

    ax.bar(
        x + (j - 0.5) * width,
        d["mean"],
        width,
        yerr=d["std"],
        capsize=3,
        color=color,
        label=label
    )

ax.set_xticks(x)
ax.set_xticklabels(
    ["Standard", "Learned\nattention",
     "Uniform\nattention", "Matched MLP"]
)
ax.set_ylabel("Test delivery (%)")
ax.set_ylim(0, 100)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save(fig, "02_architecture_ablation")

# 5. Zero-shot team-size transfer

fig, ax = plt.subplots(figsize=(7.5, 4.5))

for j, (robots, color) in enumerate([
    (4, "#94a3b8"),
    (8, "#2563eb")
]):
    d = test[
        (test["robots"] == robots)
        & (test["frames"] == 6969600)
    ].set_index("model").loc[MODELS]

    ax.bar(
        x + (j - 0.5) * width,
        d["mean"],
        width,
        yerr=d["std"],
        capsize=3,
        color=color,
        label=f"{robots} robots"
    )

ax.set_xticks(x)
ax.set_xticklabels(
    ["Standard", "Learned\nattention",
     "Uniform\nattention", "Matched MLP"]
)
ax.set_ylabel("Test delivery (%)")
ax.set_ylim(0, 105)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save(fig, "03_team_size_transfer")

# 6. Gains over standard MAPPO

gains = []

for (frames, robots), group in test.groupby(
    ["frames", "robots"]
):
    baseline = group.loc[
        group["model"] == "standard", "mean"
    ].iloc[0]

    for _, row in group.iterrows():
        gains.append({
            "frames": frames,
            "robots": robots,
            "model": row["model"],
            "gain_pp": row["mean"] - baseline,
        })

gains = pd.DataFrame(gains)
gains.to_csv(OUT / "gains_over_standard.csv", index=False)

print("\nGAINS OVER STANDARD MAPPO")
print(gains.round(3).to_string(index=False))

print("\nALL FIGURES GENERATED")
print(OUT.resolve())
