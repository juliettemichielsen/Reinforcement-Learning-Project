"""Verify the matched scene bank and report the prospective five-seed decision."""
import csv
import hashlib
import json
import math
import platform
import statistics
from importlib.metadata import version
from itertools import product

from evaluate_position_study import HORIZON, MODES
from position_teacher import BURST_LENGTH
from run_position_study import ARMS, EPISODES, EVAL_SEEDS, OUTPUT, ROOT, SEEDS

CONDITIONS = [("clean", 0)] + list(product(MODES, (0, BURST_LENGTH)))
PRIMARY = ("adversarial", 0)
# Two-sided 95% Student t critical value for the five planned training pairs.
T975_DF4 = 2.7764451051977987


def interval(values):
    if len(values) != len(SEEDS):
        raise ValueError("Expected one contrast for every training seed")
    mean = statistics.mean(values)
    half = T975_DF4 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def read_scenes(run, seed, arm, filename="scenes.csv", *, layout_seeds=EVAL_SEEDS):
    with (run / filename).open(newline="") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            key = (row["mode"], int(row["onset"]), int(row["side_hidden"]))
            group = groups.setdefault(key, {})
            scene = int(row["layout_seed"]), int(row["scene"])
            if (row["arm"], int(row["training_seed"])) != (arm, seed) or scene in group:
                raise ValueError(f"Unexpected arm, seed or duplicate layout in {run}")
            delivery, steps = int(row["delivered"]), int(row["steps_capped"])
            if delivery not in (0, 1) or not 1 <= steps <= HORIZON or (not delivery and steps != HORIZON):
                raise ValueError(f"Invalid delivery outcome in {run}")
            group[scene] = (row["victim"], row["side_at_onset"], delivery)
    expected = {(m, t, 0) for m, t in CONDITIONS}
    if arm == "type_side":
        expected.add((*PRIMARY, 1))
    bank = set(product(layout_seeds, range(EPISODES)))
    if set(groups) != expected or any(set(group) != bank for group in groups.values()):
        raise ValueError(f"Incomplete or unexpected test grid in {run}")
    return groups


def summarize():
    primary, secondary, positions = [], [], []
    checkpoint_hashes = {}
    for seed in SEEDS:
        data = []
        for arm in ARMS:
            run = OUTPUT / f"{arm}_s{seed}"
            data.append(read_scenes(run, seed, arm))
            checkpoint_hashes[run.name] = hashlib.sha256((run / "policy.pt").read_bytes()).hexdigest()
        control, teacher = data
        for mode, onset in CONDITIONS:
            left, right = control[mode, onset, 0], teacher[mode, onset, 0]
            if any(left[i][0] != right[i][0] for i in left):
                raise ValueError("Arms were evaluated with different affected robots")
            rates = [100 * statistics.mean(v[2] for v in arm.values()) for arm in (left, right)]
            secondary.append(dict(seed=seed, fault=mode, onset=onset, control_pct=rates[0],
                                  teacher_pct=rates[1], difference_pp=rates[1] - rates[0]))
            if (mode, onset) == PRIMARY:
                hidden = teacher[mode, onset, 1]
                if any(left[i][:2] != right[i][:2] or left[i][:2] != hidden[i][:2] for i in left):
                    raise ValueError("Primary arms have mismatched initial geometry")
                if any(v[1] not in ("-1", "1") for v in left.values()):
                    raise ValueError("Missing primary onset position")
                counts = [sum(x[2] for x in arm.values()) for arm in (left, right, hidden)]
                primary.append(dict(seed=seed, layouts=len(left), control=counts[0], teacher=counts[1],
                                    teacher_side_hidden=counts[2],
                                    difference_pp=100 * (counts[1] - counts[0]) / len(left)))
                for sign, name in [("-1", "behind"), ("1", "goal side")]:
                    ids = [i for i in left if left[i][1] == sign]
                    positions.append(dict(seed=seed, side=name, layouts=len(ids),
                                          control=sum(left[i][2] for i in ids),
                                          teacher=sum(right[i][2] for i in ids)))
    return primary, secondary, positions, checkpoint_hashes


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def plot_primary(primary, avg, low, high):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    ys = list(range(len(primary)))
    ax.scatter([r["difference_pp"] for r in primary], ys, color="#294e72", label="Paired seed")
    ax.errorbar(avg, len(ys), xerr=[[avg - low], [high - avg]], fmt="D", capsize=4,
                color="#a14b23", label="Mean and 95% interval")
    ax.axvline(0, color="#55636f", lw=1)
    ax.axvline(5, color="#69866b", ls="--", lw=1.4, label="Required mean gain")
    ax.set_yticks(ys + [len(ys)], [str(r["seed"]) for r in primary] + ["Mean"])
    ax.set_ylabel("Training seed")
    ax.set_xlabel("Teacher minus type-only delivery (percentage points)")
    ax.set_title("Early opposing fault · 400 matched layouts", loc="left")
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8, frameon=False)
    fig.savefig(OUTPUT / "primary.png", dpi=180)
    plt.close(fig)


def main():
    primary, secondary, positions, hashes = summarize()
    differences = [row["difference_pp"] for row in primary]
    avg = statistics.mean(differences)
    margin = T975_DF4 * statistics.stdev(differences) / math.sqrt(len(SEEDS))
    low, high = avg - margin, avg + margin
    passed = avg >= 5 and low > 0
    plot_primary(primary, avg, low, high)
    write_csv(OUTPUT / "primary.csv", primary)
    write_csv(OUTPUT / "secondary.csv", secondary)
    write_csv(OUTPUT / "initial_side.csv", positions)
    counts = [statistics.mean(r[key] / r["layouts"] for r in primary) * 100
              for key in ("control", "teacher", "teacher_side_hidden")]
    manuscript = [
        "# Position-aware teacher experiment", "",
        f"**Primary decision: {'PASS' if passed else 'DID NOT PASS'}.**",
        "",
        f"Under a 75-action opposing fault at episode start, the fault-type control delivered "
        f"{counts[0]:.2f}% of crates and the position-aware teacher delivered {counts[1]:.2f}%. "
        f"The paired difference was {avg:+.2f} percentage points "
        f"(95% CI {low:+.2f} to {high:+.2f}, five independent fine-tuning seeds, "
        "400 matched held-out layouts per seed).",
        "",
        "The prespecified criterion requires a mean gain of at least 5 percentage points and "
        "a lower confidence bound above zero. The interval describes variation between training "
        "seeds for one nominal initialization on this fixed bank of layouts.",
        "",
        "| Training seed | Type only, delivered | Type + side, delivered | Difference (pp) |",
        "|---:|---:|---:|---:|",
    ]
    for r in primary:
        manuscript.append(f"| {r['seed']} | {r['control']}/400 | {r['teacher']}/400 | {r['difference_pp']:+.2f} |")
    manuscript += ["", "## Secondary checks", "",
                   f"With side withheld from the same trained teacher at evaluation, "
                   f"primary delivery was {counts[2]:.2f}% (side visible minus hidden "
                   f"{counts[1]-counts[2]:+.2f} points).", "",
                   "| Fault | Start | Type only (%) | Type + side (%) | Difference (pp) |",
                   "|---|---:|---:|---:|---:|"]
    for mode, onset in CONDITIONS:
        group = [r for r in secondary if (r["fault"], r["onset"]) == (mode, onset)]
        values = [statistics.mean(r[k] for r in group) for k in ("control_pct", "teacher_pct", "difference_pp")]
        manuscript.append(f"| {mode} | {onset} | {values[0]:.2f} | {values[1]:.2f} | {values[2]:+.2f} |")
    manuscript += ["", "Onset-position strata for the primary condition:", "",
                   "| Initial side | Layouts per seed | Type only (%) | Type + side (%) |",
                   "|---|---:|---:|---:|"]
    for side in ("behind", "goal side"):
        group = [r for r in positions if r["side"] == side]
        estimates = [100 * statistics.mean(r[k] / r["layouts"] for r in group)
                     for k in ("control", "teacher")]
        manuscript.append(f"| {side} | {group[0]['layouts']} | {estimates[0]:.2f} | {estimates[1]:.2f} |")
    manuscript += ["", "Scene-level outcomes are in each full run’s scenes.csv. "
                   "The paired decision uses training seeds as replicates. Secondary cells do not determine the decision."]
    manuscript += ["", "![Paired effects on the prespecified endpoint](primary.png)"]
    (OUTPUT / "RESULTS.md").write_text("\n".join(manuscript) + "\n")
    sources = ["train.py", "position_teacher.py", "actor_memory.py", "faulty_transport.py",
               "evaluate_critic_study.py", "run_position_study.py", "evaluate_position_study.py",
               "report_position_study.py", "POSITION_TEACHER.md", "runs/baseline/policy.pt"]
    manifest = dict(training_seeds=SEEDS, evaluation_seeds=EVAL_SEEDS, cpu=platform.machine(),
                    python=platform.python_version(), system=platform.platform(),
                    versions={k: version(k) for k in ("torch", "vmas", "tensordict", "torchrl", "numpy")},
                    checkpoints=hashes, sources={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in sources},
                    mean_difference_pp=avg, ci95_pp=[low, high], pass_primary=passed)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n".join(manuscript[:5]))


if __name__ == "__main__":
    main()
