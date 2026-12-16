"""Build an offline view from the validated per-seed tables. No third-party assets."""

import csv
import json
from pathlib import Path


def build(root=Path("results/handoff/tables")):
    def table(name):
        with (root / name).open() as file:
            return list(csv.DictReader(file))

    rows = table("seeds.csv")
    cols = [
        "setting",
        "split",
        "group",
        "arm",
        "seed",
        "rows",
        "delivery",
        "entry",
        "no_entry_fail",
        "after_entry_fail",
        "cost_pp",
        "trigger_coverage",
        "success_steps",
        "after_entry_delivery",
    ]
    items = [
        [r[k] if i < 4 else float(r[k]) if r[k] else None for i, k in enumerate(cols)] for r in rows
    ]
    content = Path(__file__).with_name("view.html").read_text()
    out = root / "comparison.html"
    out.write_text(content.replace("/*DATA*/[]", json.dumps(items, separators=(",", ":"))))
    return out


if __name__ == "__main__":
    print(build())
