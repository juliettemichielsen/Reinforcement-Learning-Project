"""Train or reuse a complete equal-budget CPU study run."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from experiments.protocol import ROOT

ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def validate(run, expected, healthy):
    config = json.loads((run / "config.json").read_text())
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{run}: expected {key}={value}")
    with (run / "log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["frames"]) for r in rows] != list(range(10000, 10000 * (expected["n_iters"] + 1), 10000)):
        raise ValueError(f"Incomplete or duplicated update in {run}")
    if any(float(r["frac_faulty"]) > 0 for r in rows) == healthy:
        raise ValueError(f"Fault exposure mismatch in {run}")
    if not (run / "policy.pt").is_file():
        raise ValueError(f"Missing policy in {run}")


def train(dest, options):
    expected = dict(
        device="cpu",
        lr=0.0001,
        num_epochs=8,
        frames_per_batch=10000,
        fault_mode="balanced",
        critic_focal=True,
        **options,
    )
    healthy = bool(options.get("healthy_team"))
    if dest.exists():
        validate(dest, expected, healthy)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as tmp:
        stage = Path(tmp) / "run"
        cmd = [sys.executable, "-u", "-m", "transport.train", "--run_name", str(stage)]
        for key, value in expected.items():
            cmd.append("--" + key)
            if value is not True:
                cmd.append(str(value))
        with (Path(tmp) / "training.txt").open("w") as log:
            result = subprocess.run(
                cmd,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, **ENV, "PYTHONHASHSEED": str(options["seed"])},
            )
        if result.returncode:
            raise RuntimeError((Path(tmp) / "training.txt").read_text()[-6000:])
        validate(stage, expected, healthy)
        (Path(tmp) / "training.txt").rename(stage / "training.txt")
        cfg = json.loads((stage / "config.json").read_text())
        cfg["run_name"] = relative(dest)
        (stage / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        stage.rename(dest)
    print(f"Completed {dest.name}", flush=True)
