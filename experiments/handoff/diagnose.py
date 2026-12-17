"""Report the dev screen, including failure stages and timing of each robot's first release."""

import argparse
import json

from experiments.handoff.common import ROOT, SIZE, missions


def stats(v):
    episodes = sum(x["episodes"] for x in v)
    success = sum(x["delivered"] for x in v)
    reaches = sum(x["crossed"] for x in v)
    early = stuck = late = fail = 0
    both = sum(bool(c and t) for x in v for c, t in zip(x["cross"], x["finish"]))
    if "release" in v[0]:
        for x in v:
            for c, t, rs in zip(x["cross"], x["finish"], x["release"]):
                # Time stamps are one-based. A gate opened on the crossing action is early.
                majority = sorted(r or 10000 for r in rs)[len(rs) // 2]
                early += majority <= c and c > 0
                stuck += not c and majority < 10000
                late += c > 0 and majority > c + 20
                fail += not c

    def pct(num, den):
        return round(100 * num / den, 2) if den else "-"

    return [
        len(v),
        pct(success, episodes),
        pct(reaches, episodes),
        pct(both, reaches),
        *([pct(early, reaches), pct(stuck, fail), pct(late, reaches)] if "release" in v[0] else []),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="screen")
    p.add_argument("--env", nargs="+", default=list(SIZE))
    p.add_argument("--details", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = p.parse_args()
    print(
        "env arm group nrows delivery entry finish/entry early%_of_cross released%_of_uncrossed late%_of_cross"
    )
    for name in args.env:
        rows = missions(name, "dev")
        ids = {
            r["id"]
            for r in rows
            if r["faults"] in ("healthy", "frozen|closest|step:0|perm", "random|closest|step:0|perm")
        }
        for folder in sorted((ROOT / args.out / name).glob("*")):
            data = []
            for seed in [-1, *args.seeds]:
                files = sorted((folder / f"s{seed}").glob("*.json"))
                if {f.stem for f in files} == ids:
                    data.extend([json.loads(f.read_text()) for f in files])
            if not data:
                continue
            filters = ["", "healthy", "frozen", "random"]
            if args.details:
                filters += ["a0.10", "a0.00"] + (
                    ["w0.45", "w0.60", "w0.90"] if name == "doorway" else ["l0.50", "l0.30"]
                )
            for key in filters:
                print(name, folder.name, key or "all", *stats([d for d in data if key in d["id"]]))
