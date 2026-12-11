"""Offline analysis of the completed geometry-noise benchmark. No VMAS or training."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

EVENTS = dict(open=("contact", "progress:0.5", "progress:0.8"),
              doorway=("contact", "door_entry", "door_straddle"),
              corner=("contact", "turn_entry", "turn_mid"))
COUNTS = dict(open=4, doorway=48, corner=80)
HORIZON = dict(open=300, doorway=300, corner=500)
ARMS = ("control", "jitter", "persistent")
SEEDS = tuple(range(201, 206))
HOLDS = (1, 15, 75)
METRICS = ("success_pct", "fault_cost_pp", "delay_actions", "delay_pct_horizon",
           "exposed_pct", "exposure_steps", "crossing_pct", "crossing_loss_pp")
ROOT = Path("results/model_random/geometry_noise")


def read(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def ci(values):
    m = mean(values)
    if len(values) == 1:
        return m, "", ""
    if len(values) != 5:
        raise ValueError("Expected five matched training seeds")
    half = 2.776445 * stdev(values) / math.sqrt(5)
    return m, m - half, m + half


def collect(root, env):
    folder = root / env
    p = json.loads((folder / "protocol.json").read_text())
    if (p["env"], p["split"], p["episodes"], p["angles"], p["holds"]) != (
            env, "test", 5, [90], list(HOLDS)):
        raise ValueError(f"Unexpected evaluation protocol: {env}")
    if p.get("limit") is not None or p.get("nominal_only"):
        raise ValueError(f"Not a full evaluation: {env}")
    if not (folder / "summary.csv").is_file():
        raise ValueError(f"{env} has not finished summarizing")
    manifest = read(p["manifest"])
    expected = {r["id"]: r for r in manifest if r["env"] == env and
                r["robots"] == "4" and r["split"] == "test" and r["faults"] == "healthy"}
    if len(expected) != COUNTS[env]:
        raise ValueError(f"Unexpected manifest count: {env}")
    models = {f"geo_{env}_{a}_s{s}": (a, s) for a in ARMS for s in SEEDS}
    models[f"db_{env}_r4"] = ("reference", None)
    if set(p["who"]) != set(models):
        raise ValueError(f"Unexpected policy set: {env}")
    cases = [("nominal", 0, 1)] + [(e, 90, h) for e in EVENTS[env] for h in HOLDS]
    groups = defaultdict(dict)
    raw = read(folder / "episodes.csv")
    n = len(models) * len(cases) * len(expected) * 5
    if len(raw) != n:
        raise ValueError(f"{env}: {len(raw)} rows; expected {n}")
    for r in raw:
        who = r["who"]
        arm, seed = models[who]
        if r["arm"] != arm or (seed is not None and int(r["train_seed"]) != seed):
            raise ValueError(f"Policy metadata mismatch: {who}")
        for k in ("env", "geometry", "robots", "faults", "noise", "seed", "split"):
            if r[k] != expected[r["id"]][k]:
                raise ValueError(f"Manifest mismatch: {r['id']}, {k}")
        case = (r["event"], int(r["angle"]), int(r["hold"]))
        scene = (r["id"], int(r["episode"]))
        if case not in cases or scene[1] not in range(5):
            raise ValueError("Unexpected case or episode index")
        bucket = groups[(who, *case)]
        if scene in bucket:
            raise ValueError(f"Duplicate scene: {who}, {case}, {scene}")
        for k in ("delivered", "capped_time", "exposed", "exposure_steps"):
            r[k] = int(r[k])
        if r["crossed"] != "":
            r["crossed"] = int(r["crossed"])
        bucket[scene] = r
    scenes = {(i, s) for i in expected for s in range(5)}
    rows = []
    for who, (arm, seed) in models.items():
        nominal = groups[(who, "nominal", 0, 1)]
        for event, angle, hold in cases:
            group = groups[(who, event, angle, hold)]
            if group.keys() != scenes or nominal.keys() != scenes:
                raise ValueError(f"Missing matched scenes: {env}, {who}, {event}, {hold}")
            backgrounds = ["all"] + sorted({r["noise"] for r in group.values()})
            for bg in backgrounds:
                rs = [r for r in group.values() if bg == "all" or r["noise"] == bg]
                hs = [nominal[(r["id"], int(r["episode"]))] for r in rs]
                delay = mean(r["capped_time"]-h["capped_time"] for r, h in zip(rs, hs))
                rows.append(dict(env=env, who=who, arm=arm,
                    train_seed=seed if seed is not None else int(rs[0]["train_seed"]),
                    event=event, angle=angle, hold=hold, background=bg, episodes=len(rs),
                    success_pct=100*mean(r["delivered"] for r in rs),
                    fault_cost_pp=100*mean(h["delivered"]-r["delivered"] for r,h in zip(rs,hs)),
                    delay_actions=delay, delay_pct_horizon=100*delay/HORIZON[env],
                    exposed_pct=100*mean(r["exposed"] for r in rs),
                    exposure_steps=mean(r["exposure_steps"] for r in rs),
                    crossing_pct=100*mean(r["crossed"] for r in rs) if env!="open" else "",
                    crossing_loss_pp=100*mean(h["crossed"]-r["crossed"] for r,h in zip(rs,hs))
                    if env!="open" else ""))
    print(f"Verified {env}: {n:,} episodes", flush=True)
    return rows


def analyze(rows):
    by = defaultdict(list)
    index = {}
    for r in rows:
        k = tuple(r[x] for x in ("env", "arm", "event", "angle", "hold", "background"))
        by[k].append(r)
        index[k+(r["train_seed"],)] = r
    cells, contrasts, persistence, interaction = [], [], [], []
    fields = ("env", "arm", "event", "angle", "hold", "background")
    for k, rs in by.items():
        env, arm, event, angle, hold, bg = k
        base = dict(zip(fields, k))
        n = 1 if arm == "reference" else 5
        if len(rs) != n or (n == 5 and {r["train_seed"] for r in rs} != set(SEEDS)):
            raise ValueError(f"Missing or duplicate training seeds: {k}")
        row = dict(base, seeds=n, episodes=sum(r["episodes"] for r in rs))
        for m in METRICS:
            if rs[0][m] == "":
                continue
            row[m], row[m+"_lo"], row[m+"_hi"] = ci([r[m] for r in rs])
        cells.append(row)
        if arm in ARMS[1:]:
            cs = [index[(env,"control",event,angle,hold,bg,r["train_seed"])] for r in rs]
            for metric, vals in [
                ("success_gain_pp", [r["success_pct"]-c["success_pct"] for r,c in zip(rs,cs)]),
                ("fault_cost_reduction_pp", [c["fault_cost_pp"]-r["fault_cost_pp"] for r,c in zip(rs,cs)]),
                ("delay_reduction_actions", [c["delay_actions"]-r["delay_actions"] for r,c in zip(rs,cs)])]:
                v,lo,hi = ci(vals)
                contrasts.append(dict(base, metric=metric, estimate=v, ci_low=lo, ci_high=hi, seeds=5))
        if event != "nominal" and hold in (15,75):
            js = [index[(env,arm,event,angle,1,bg,r["train_seed"])] for r in rs]
            for m in ("fault_cost_pp","delay_actions","delay_pct_horizon","exposed_pct"):
                v,lo,hi = ci([r[m]-j[m] for r,j in zip(rs,js)])
                persistence.append(dict(base, metric=m, estimate=v, ci_low=lo, ci_high=hi, seeds=n))
            if arm == "persistent":
                # Difference of differences, paired on fine-tuning seed.
                for m in ("fault_cost_pp","delay_actions"):
                    vals = []
                    for r,j in zip(rs,js):
                        s = r["train_seed"]
                        c = index[(env,"jitter",event,angle,hold,bg,s)]
                        c1 = index[(env,"jitter",event,angle,1,bg,s)]
                        vals.append((r[m]-j[m])-(c[m]-c1[m]))
                    v,lo,hi = ci(vals)
                    interaction.append(dict(base, metric=m, estimate=v, ci_low=lo, ci_high=hi, seeds=5))
    return cells, contrasts, persistence, interaction


def plots(out, cells, contrasts, envs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(control="#64748b", jitter="#277da1", persistent="#059669", reference="#d97706")
    for metric, name, label in [
        ("fault_cost_pp", "fault_cost", "Delivery loss (percentage points)"),
        ("delay_pct_horizon", "capped_delay", "Additional capped delay (% of horizon)"),
        ("exposed_pct", "fault_exposure", "Actual angular exposure (%)")]:
        fig, axes = plt.subplots(len(envs), 3, figsize=(13, 3.4*len(envs)), squeeze=False,
                                 constrained_layout=True, sharey="row")
        for row, env in zip(axes,envs):
            for ax,event in zip(row,EVENTS[env]):
                for arm in (*ARMS,"reference"):
                    rs = sorted([r for r in cells if r["env"]==env and r["arm"]==arm and
                                 r["event"]==event and r["background"]=="all"],key=lambda r:r["hold"])
                    vals = [r[metric] for r in rs]
                    err = None if arm=="reference" else [max(0,r[metric+"_hi"]-r[metric]) for r in rs]
                    ax.errorbar([0,1,2],vals,yerr=err,marker="o",capsize=3,label=arm,color=colors[arm])
                ax.set_title(f"{env} | {event}")
                ax.set_xticks([0,1,2],["1","15","75"])
                if metric != "exposed_pct":
                    ax.axhline(0,color="#94a3b8",lw=.8)
                ax.grid(alpha=.2)
                ax.set_xlabel("Angle hold (actions)")
            row[0].set_ylabel(label)
        axes[0,-1].legend(fontsize=8)
        fig.suptitle("±90° angular noise | 95% intervals across five training seeds")
        fig.savefig(out/(name+".png"),dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1,len(envs),figsize=(5*len(envs),4.2),squeeze=False,
                             constrained_layout=True)
    for ax,env in zip(axes[0],envs):
        for arm in (*ARMS,"reference"):
            r = next(r for r in cells if r["env"]==env and r["arm"]==arm and
                     r["event"]=="nominal" and r["background"]=="all")
            m = r["success_pct"]
            error = None if arm=="reference" else max(0,r["success_pct_hi"]-m)
            ax.bar(arm,m,yerr=error,capsize=3,color=colors[arm])
        ax.set_title(env)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Nominal delivery (%)")
        ax.tick_params(axis="x",rotation=25)
    fig.savefig(out/"nominal_success.png",dpi=180)
    plt.close(fig)


def report(out, cells, contrasts, envs, n):
    lines = ["# Geometry-aware angular-noise analysis", "",
             f"Verified evaluation episodes: **{n:,}**.", "",
             "## Nominal delivery and contact-stage robustness", "",
             "| Environment | Training arm | Nominal success (%) | Contact hold-1 loss (pp) | Contact hold-75 loss (pp) | Hold-75 exposure (%) |",
             "|---|---|---:|---:|---:|---:|"]
    for env in envs:
        for arm in (*ARMS, "reference"):
            def pick(event,hold):
                return next(r for r in cells if r["env"]==env and r["arm"]==arm and
                            r["event"]==event and r["hold"]==hold and r["background"]=="all")
            a,b,c = pick("nominal",1),pick("contact",1),pick("contact",75)
            lines.append(f"| {env} | {arm} | {a['success_pct']:.2f} | {b['fault_cost_pp']:.2f} | "
                         f"{c['fault_cost_pp']:.2f} | {c['exposed_pct']:.2f} |")
    lines += ["", "## Unseen persistent disturbance: hold 75", "",
              "Positive fault-cost reduction means less loss than the matched control.", "",
              "| Environment | Event | Training arm | Cost reduction (pp) | 95% interval |",
              "|---|---|---|---:|---|"]
    for r in contrasts:
        if r["hold"]==75 and r["metric"]=="fault_cost_reduction_pp" and r["background"]=="all":
            lines.append(f"| {r['env']} | {r['event']} | {r['arm']} | {r['estimate']:.2f} | "
                         f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}] |")
    lines += ["", "## Figures", "",
              "![Nominal delivery](nominal_success.png)", "",
              "![Fault cost](fault_cost.png)", "",
              "![Normalized delay](capped_delay.png)", "",
              "![Actual exposure](fault_exposure.png)", "",
              "## Interpretation limits", "",
              "- Evaluation angle is fixed at ±90°; hold 75 was unseen during fine-tuning.",
              "- Paired contrasts use five training seeds; intervals are exploratory t intervals, "
              "not 105,600 independent observations. Reference has one checkpoint and no interval.",
              "- Fault cost and delay compare each policy to its nominal twin. Positive loss is worse.",
              "- All cases, including untriggered ones, remain in the unconditional metrics. "
              "Exposure is shown separately; low exposure is not necessarily robustness.",
              "- Geometries use different mission banks, horizons and initializers. Cross-geometry "
              "differences are descriptive; contact is the shared named milestone.",
              "- Normalized delay divides capped delay by the 300/500-action deadline.",
              "- Native Gaussian background strata are available in every CSV (background column).",
              "- Persistence contrasts subtract hold 1 from hold 15 or 75. In interaction.csv, "
              "negative differences mean persistent training reduces the persistence penalty relative "
              "to jitter training; these are exploratory paired differences of differences.",
              "- No new training or rollouts were performed by this analysis.",
              ""]
    (out/"RESULTS.md").write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"test")
    p.add_argument("--out",type=Path,default=ROOT/"analysis")
    p.add_argument("--envs",nargs="+",choices=list(EVENTS),default=list(EVENTS))
    a = p.parse_args()
    if len(set(a.envs)) != len(a.envs):
        p.error("Duplicate environment")
    rows = [r for env in a.envs for r in collect(a.root,env)]
    cells, contrasts, persistence, interaction = analyze(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,rs in [("seed_metrics",rows),("geometry_metrics",cells),("training_contrasts",contrasts),
                    ("persistence_contrasts",persistence),("interaction",interaction)]:
        write(a.out/(name+".csv"),rs)
    plots(a.out,cells,contrasts,a.envs)
    report(a.out,cells,contrasts,a.envs,sum(r["episodes"] for r in rows if r["background"]=="all"))
    print(f"Analysis saved: {a.out}",flush=True)


if __name__ == "__main__":
    main()
