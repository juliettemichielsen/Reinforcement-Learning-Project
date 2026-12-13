"""Build a self-contained learning curve and endpoint explorer from the audited CSVs."""

import csv
import json
from pathlib import Path

from experiments.longrun.report import OUT

LABELS = {
    "plain": "Fast MAPPO · 20 epochs",
    "plain4": "Fast MAPPO · 4 epochs",
    "plain_z": "Fast MAPPO · 4, pre-tanh",
    "mapush": "MAPush adaptation",
    "residual": "Residual RL",
    "bc": "Hierarchical cloning",
    "clone": "Direct cloning",
    "dagger": "DAgger",
    "ours": "First handoff",
    "adaptive": "Revised handoff",
    "contact": "Learned contact",
    "distill": "Contact DAgger",
    "gru": "Recovery · GRU",
    "memoryless": "Recovery · current input",
    "reset": "GRU · history cleared",
    "near": "Fixed contact",
    "track": "Local tracking",
    "teacher": "Original teacher",
    "script": "Script",
    "route": "Local routing",
    "strong": "Fixed higher gain",
}


def load(table):
    with (OUT / (table + ".csv")).open() as f:
        return list(csv.DictReader(f))


def build():
    data = {"labels": LABELS, "stable": load("stability"), "curves": [], "scores": {}}
    for r in load("curves"):
        data["curves"].append(
            [r["setting"], r["arm"], int(r["seed"]), int(r["steps"]), float(r["delivery"])]
        )
    for r in load("summary"):
        if r["group"] not in (
            "all",
            "healthy",
            "opposing start",
            "faulted",
            "two",
            "noisy",
            "early",
            "event single",
        ):
            continue
        key = "|".join(r[k] for k in ("setting", "arm", "split", "group"))
        data["scores"][key] = round(float(r["delivery"]), 5)
    html = Path(__file__).with_suffix(".html").read_text()
    (OUT / "learning.html").write_text(
        html.replace("/*INPUT*/", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    build()
