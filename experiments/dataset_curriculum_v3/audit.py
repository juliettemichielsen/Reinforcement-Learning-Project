"""Validate V3 training schedules, checkpoints and evaluation outputs."""

from collections import Counter
from pathlib import Path
import json

import pandas as pd

from experiments.dataset_curriculum_v3.evaluate_all import (
    MODELS, model_name, valid_eval
)
from experiments.dataset_curriculum_v3.train_all import valid_run

ROOT = Path("results/dataset_curriculum_v3")
RUNS = Path("runs")

ARMS = ["natural", "matched", "forward", "reverse", "optimized"]
CONTROLLED = ["matched", "forward", "reverse", "optimized"]

manifest = pd.read_csv("results/database/manifest.csv")
train_ids = set(manifest.loc[manifest.split == "train", "id"])

total_frames = 0
total_rounds = 0
total_checkpoints = 0
total_episodes = 0

exposure = []
eval_ids = {}

print("===== TRAINING INTEGRITY =====")

for robots, arm, seed in MODELS:
    name = model_name(robots, arm, seed)
    run = RUNS / name

    assert valid_run(name), name

    cfg = json.loads((run / "config.json").read_text())
    log = pd.read_csv(run / "log.csv")
    missions = pd.read_csv(run / "missions.csv")

    assert len(log) == 800
    assert len(missions) == 800
    assert log.frames.iloc[-1] == 7920000
    assert set(missions.id).issubset(train_ids)
    assert missions.round_seed.nunique() == 800

    assert cfg["device"] == "cpu"
    assert cfg["num_epochs"] == 20
    assert cfg["minibatch_size"] == 1000
    assert abs(cfg["entropy_coef"] - 0.003) < 1e-9
    assert abs(cfg["lr"] - 0.0001) < 1e-9

    faulty = missions.faults.ne("healthy")
    counts = faulty.groupby(missions.stage).sum().tolist()

    if arm in CONTROLLED:
        assert faulty.sum() == 300, name

    expected = {
        "forward": [0, 50, 100, 150],
        "reverse": [150, 100, 50, 0],
        "optimized": [30, 60, 90, 120],
    }

    if arm in expected:
        assert counts == expected[arm], (name, counts)

    exposure.append({
        "robots": robots,
        "arm": arm,
        "seed": seed,
        "faulty_pct": 100 * faulty.mean(),
    })

    total_frames += int(log.frames.iloc[-1])
    total_rounds += len(log)
    total_checkpoints += len(list(run.glob("policy_round*.pt")))

print("70/70 training runs passed")

print("\n===== PAIRED MISSION INTEGRITY =====")

for robots in (4, 8):
    for seed in range(201, 208):
        multisets = []

        for arm in CONTROLLED:
            name = model_name(robots, arm, seed)
            missions = pd.read_csv(RUNS / name / "missions.csv")

            multisets.append(Counter(
                zip(missions.id, missions.round_seed)
            ))

        assert all(m == multisets[0] for m in multisets)

print("14/14 controlled groups passed")

print("\n===== FINAL EVALUATION INTEGRITY =====")

for split in ("test", "heldout"):
    expected = 74 if split == "test" else 64

    for robots, arm, seed in MODELS:
        name = model_name(robots, arm, seed)
        out = ROOT / split / name

        assert valid_eval(out, expected), out

        df = pd.read_csv(out / "episodes.csv")

        assert df.groupby("id").size().eq(20).all()
        assert df.delivered.isin([0, 1]).all()

        faulty = df[df.faults != "healthy"]

        assert faulty.split.eq(split).all()
        assert not set(faulty.id).intersection(train_ids)

        ids = set(df.id)
        key = (split, robots)

        if key in eval_ids:
            assert ids == eval_ids[key]
        else:
            eval_ids[key] = ids

        total_episodes += len(df)

print("140/140 final evaluations passed")

print("\n===== DEVELOPMENT EVALUATION INTEGRITY =====")

panel = pd.read_csv(ROOT / "dev_panel.csv")

complete_rounds = []
dev_episodes = 0

for r in range(0, 801, 50):
    valid = 0

    for robots, arm, seed in MODELS:
        name = model_name(robots, arm, seed)
        out = ROOT / "dev" / name / f"round{r:04d}"

        if not valid_eval(out, 12):
            continue

        df = pd.read_csv(out / "episodes.csv")

        expected_ids = set(
            panel.loc[panel.robots == robots, "id"]
        )

        assert set(df.id) == expected_ids
        assert df.split.eq("dev").all()
        assert df.groupby("id").size().eq(20).all()
        assert not set(df.id).intersection(train_ids)

        valid += 1
        dev_episodes += len(df)

    if valid == 70:
        complete_rounds.append(r)

    print(f"Round {r:04d}: {valid}/70")

assert total_frames == 554400000
assert total_rounds == 56000
assert total_checkpoints == 1190
assert total_episodes == 193200

exposure = pd.DataFrame(exposure)

result = {
    "training_models": 70,
    "training_rounds": total_rounds,
    "training_frames": total_frames,
    "round_checkpoints": total_checkpoints,
    "paired_groups": 14,
    "final_evaluation_jobs": 140,
    "final_evaluation_episodes": total_episodes,
    "development_episodes": dev_episodes,
    "total_evaluation_episodes": total_episodes + dev_episodes,
    "complete_checkpoint_rounds": complete_rounds,
    "complete_checkpoint_cohorts": len(complete_rounds),
    "natural_faulty_exposure_pct": float(
        exposure.loc[
            exposure.arm == "natural", "faulty_pct"
        ].mean()
    ),
}

(ROOT / "audit.json").write_text(
    json.dumps(result, indent=2) + "\n"
)

print("\n===== AUDIT SUMMARY =====")
print(json.dumps(result, indent=2))
print("ALL AVAILABLE RESULTS PASSED INTEGRITY AUDIT")
