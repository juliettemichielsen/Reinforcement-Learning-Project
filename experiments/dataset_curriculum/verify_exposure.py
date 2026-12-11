"""Verify matched training missions and summarize fault exposure."""

from pathlib import Path
from collections import Counter

import pandas as pd


def main():
    rows = []
    passed = 0

    for env in ("open", "doorway"):
        for robots in (4, 8):
            for seed in (201, 202, 203):
                schedules = {}

                for arm in ("forward", "reverse", "matched", "natural"):
                    p = Path(
                        f"runs/dc_{env}_r{robots}_{arm}_s{seed}"
                    )

                    m = pd.read_csv(p / "missions.csv")
                    log = pd.read_csv(p / "log.csv")

                    assert len(m) == len(log) == 200
                    assert log["frames"].iloc[-1] == 1980000

                    schedules[arm] = Counter(m["id"])

                    if arm != "natural":
                        assert m["faulty_mission"].sum() == 75

                    rows.append({
                        "env": env,
                        "robots": robots,
                        "seed": seed,
                        "arm": arm,
                        "faulty_missions_pct":
                            100 * m["faulty_mission"].mean(),
                        "actual_faulty_pct":
                            100 * log["frac_faulty"].mean(),
                    })

                assert schedules["forward"] == schedules["reverse"]
                assert schedules["forward"] == schedules["matched"]

                passed += 1
                print(f"PASS {env} r{robots} s{seed}")

    assert passed == 12

    df = pd.DataFrame(rows)

    df.to_csv(
        "results/dataset_curriculum/fault_exposure.csv",
        index=False,
    )

    print(f"\n{passed}/12 MATCHED MISSION COMPARISONS VERIFIED")

    print(
        df.groupby(["env", "robots", "arm"])[
            ["faulty_missions_pct", "actual_faulty_pct"]
        ].mean().round(3).to_string()
    )


if __name__ == "__main__":
    main()
