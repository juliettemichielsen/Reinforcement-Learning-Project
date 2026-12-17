"""Print the paper tables and paired differences from the published counts."""

import argparse
from decimal import ROUND_HALF_UP, Decimal
from statistics import mean, stdev

from experiments.extension.verify import SEEDS, TABLES, paired_interval, read, select

PANELS = {"D8": "res_contact", "C4": "ours", "C8": "ours"}
OPPOSED = "opposing start"
FIXED = {"near", "teacher", "rear"}


def display(value, places=1):
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def schedule_rates(rows, panel, arm):
    data = select(rows, panel=panel, arm=arm)
    rates = {}
    for group, schedule in [
        ("all", None),
        ("healthy", "healthy"),
        (OPPOSED, "adversarial|closest|step:0|perm"),
    ]:
        sample = data if schedule is None else select(data, schedule=schedule)
        hits = sum(int(r["delivered"]) for r in sample)
        n = sum(int(r["attempts"]) for r in sample)
        rates[group] = 100 * hits / n
    return rates


def profile(rows):
    print("Table 1   All   Healthy   Opposed (%)")
    for panel in ("O4", "O8", "D4", "D8", "C4", "C8"):
        values = schedule_rates(rows, panel, "plain")
        print(panel, *(display(v) for v in values.values()))


def scores(panel):
    if panel == "C8":
        rows = select(read(f"{TABLES}/transfer_seeds"), size="8", split="test")
    else:
        setting = "doorway" if panel == "D8" else "corner"
        rows = select(read("matched/tables/seeds"), setting=setting, split="test")
    return [r for r in rows if r["budget"] in ("0", "16")]


def rates(rows, arm, group, field="delivery"):
    sample = sorted(select(rows, arm=arm, group=group), key=lambda r: r["seed"])
    expected = ["-1"] if arm in FIXED else sorted(SEEDS)
    assert [r["seed"] for r in sample] == expected, (arm, group)
    # Recover integer counts before rounding. Each mission contributes 100 starts.
    values = []
    for r in sample:
        n = int(r["episodes"])
        hits = float(r[field]) * n / 100
        assert abs(hits - round(hits)) < 0.001
        values.append(100 * round(hits) / n)
    return values


def comparison(rear):
    paired = select(read(f"{TABLES}/corner8_paired_seeds"), split="test")
    arms = {
        "D8": "plain mapush residual dagger distill near rear res_contact",
        "C4": "plain mapush residual dagger teacher ours",
        "C8": "plain residual dagger teacher ours",
    }
    print("\nTable 2   All   Opposed (% ± seed SD)")
    for panel, names in arms.items():
        rows = scores(panel)
        for arm in names.split():
            cells = []
            for group in ("all", OPPOSED):
                if arm == "rear":
                    values = [rear[group]]
                elif panel == "C8" and arm in ("residual", "ours"):
                    key = "handoff" if arm == "ours" else "residual"
                    sample = select(paired, group=group)
                    assert {r["seed"] for r in sample} == SEEDS and len(sample) == 5
                    values = [100 * int(r[key]) / int(r["attempts"]) for r in sample]
                else:
                    values = rates(rows, arm, group)
                cell = str(display(mean(values)))
                if len(values) > 1:
                    cell += f" ± {display(stdev(values))}"
                cells.append(cell)
            print(panel, arm, *cells, sep="\t")


def differences():
    # The figure uses the original transfer panel. Table 2 pairs handoff with routed PPO.
    print("\nFigure 2a   Ours minus plain MAPPO (pp, paired 95% interval)")
    for panel, arm in PANELS.items():
        rows = scores(panel)
        for group in ("all", OPPOSED):
            ours, plain = (rates(rows, a, group) for a in (arm, "plain"))
            delta, lo, hi = paired_interval([a - b for a, b in zip(ours, plain)])
            print(panel, group, f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]")


def allocation():
    """Reproduce the paired bootstrap in Appendix C with NumPy."""
    import numpy as np

    rows = read("paper/allocation")
    original = select(rows, pusher="original")
    shifted = [r for r in rows if r["pusher"] != "original"]
    assert len(original) == 60 and len(shifted) == 300
    for label, group in (("Original", original), ("New pushers", shifted)):
        group.sort(key=lambda r: (r["pusher"], int(r["batch"])))
        batches = np.array(
            [
                (
                    int(r["starts"]),
                    int(r["opposed_rear"]) - int(r["opposed_rotated"]),
                    int(r["healthy_rear"]) - int(r["healthy_rotated"]),
                )
                for r in group
            ]
        )
        n, opposed, healthy = batches.sum(axis=0)
        print(
            f"{label}: {n} starts, opposed {opposed:+}, healthy {healthy:+}, "
            f"gap reduction {100 * (opposed - healthy) / n:+.2f} pp"
        )
        if group is original:
            # Resample 30 paired batches within each of two layout families.
            rng = np.random.default_rng(51271)
            draw = np.hstack([rng.integers(i, i + 30, (10000, 30)) for i in (0, 30)])
            starts, o, h = batches[draw].sum(axis=1).T
            lo, hi = np.percentile(100 * (o - h) / starts, [2.5, 97.5])
            print(f"Paired bootstrap 95% interval [{lo:.2f}, {hi:.2f}]")


def faults():
    print("\nTable A1   Healthy   Assigned   Frozen   Random   Opposed   Half force   Two faults")
    for panel, ours in PANELS.items():
        rows = scores(panel)
        onset = "door_straddle" if panel == "D8" else "turn_mid"
        partial = f"schedule partial|closest|{onset}|perm"
        for arm in ("plain", ours):
            cells = []
            for group in (
                "healthy",
                "faulted",
                "start frozen",
                "start random",
                OPPOSED,
                partial,
                "two",
            ):
                cell = str(display(mean(rates(rows, arm, group))))
                if group in ("faulted", partial, "two"):
                    cell += f" / {display(mean(rates(rows, arm, group, 'trigger_coverage')))}"
                cells.append(cell)
            print(panel, arm, *cells, sep="\t")


def pushers():
    rows = read(f"{TABLES}/contact_pusher_counts")
    print("\nTable C1   All   Healthy   Assigned   Opposed   Held-out (%)")
    for arm in ("plain", "contact", "rear", "res_contact"):
        cells = []
        for group in ("all", "healthy", "faulted", OPPOSED, "heldout"):
            split = "heldout" if group == "heldout" else "test"
            sample = select(rows, split=split, group="all" if split == "heldout" else group)
            assert len(sample) == len({r["pusher"] for r in sample}) == 5
            cells.append(display(mean(100 * int(r[arm]) / int(r["attempts"]) for r in sample), 2))
        print(arm, *cells, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation", action="store_true", help="include the NumPy bootstrap")
    args = parser.parse_args()
    counts = read("paper/profile_and_rear")
    profile(counts)
    comparison(schedule_rates(counts, "D8", "rear"))
    differences()
    faults()
    pushers()
    if args.allocation:
        allocation()
