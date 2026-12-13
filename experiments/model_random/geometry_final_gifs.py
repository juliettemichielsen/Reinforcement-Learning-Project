"""Generate geometry/noise GIFs from completed held-out evaluation.

Matched comparisons use common fault exposure. The optional delivery examples
show successful control trials under hold 75. Both modes preserve the benchmark.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/model_random/geometry_noise")
EVENTS = {"open": "progress:0.5", "doorway": "door_entry", "corner": "turn_mid"}
LABELS = {"progress:0.5": "50% route progress", "door_entry": "Doorway entry",
          "turn_mid": "Turn midpoint", "turn_entry": "Turn entry", "contact": "First crate contact"}
COUNTS = {"open": 3200, "doorway": 38400, "corner": 64000}
DB_V2_COUNTS = {"open": 2400, "doorway": 28800, "corner": 38400}
DB_V2_SEEDS = (0, 1, 2)
DB_V2_EVENTS = {**EVENTS, "corner": "turn_entry"}
DB_V2_MANIFEST_SHA256 = "2ec1a1d17e145b33862f4922a963a02509c53fbf88fd3604e252bcb5a6c3b9a9"
HORIZON = {"open": 300, "doorway": 300, "corner": 500}
ARMS = ("control", "jitter", "persistent")
NAMES = {"reference": "Plain MAPPO reference", "control": "Control fine-tune",
         "jitter": "Jitter-trained", "persistent": "Persistent-trained"}
BLUE, RED, GREEN, ORANGE = "#2164bb", "#d9534f", "#23964b", "#d97706"


def read(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def case_specs(env, seed, db_v2=False):
    prefix = "geo_v2" if db_v2 else "geo"
    models = {a: f"{prefix}_{env}_{a}_s{seed}" for a in ARMS}
    models["reference"] = f"db_v2_{env}_r4_s{seed}" if db_v2 else f"db_{env}_r4"
    training = [(a, models[a], 75) for a in ("reference", *ARMS)]
    persistence = [(a, models[a], h) for a in ("control", "persistent") for h in (1, 75)]
    return training, persistence


def choose(records, env, event, seed, models):
    required = {(who, hold) for _, who, hold in models}
    index = {}
    for r in records:
        if r["event"] != event or int(r["angle"]) != 90:
            continue
        key = (r["who"], int(r["hold"]), r["id"], int(r["episode"]))
        if key[:2] not in required:
            continue
        if key in index:
            raise ValueError(f"Duplicate evaluation scene: {key}")
        index[key] = r
    candidates = sorted({(r["id"], int(r["episode"])) for r in index.values()})
    for row_id, scene in candidates:
        group = [index.get((who, h, row_id, scene)) for who, h in required]
        if not all(r is not None and int(r["exposed"]) for r in group):
            continue
        # Clean Gaussian background isolates the extra angular fault.
        if any(r["noise"] != "action=0.00;state=0.00" for r in group):
            continue
        # Holds share the same pre-fault trajectory for the same checkpoint.
        for who in {w for w, h in required}:
            first = [int(r["first_applied"]) for r in group if r["who"] == who]
            if len(set(first)) != 1:
                raise ValueError(f"Hold-dependent pre-fault onset: {who}, {row_id}/{scene}")
        return row_id, scene, index
    return None


def choose_delivery(records, event, who):
    candidates = [
        r for r in records
        if r["who"] == who and r["event"] == event
        and int(r["angle"]) == 90 and int(r["hold"]) == 75
        and r["noise"] == "action=0.00;state=0.00"
        and int(r["delivered"]) and int(r["exposed"])
        and int(r["exposure_steps"]) > 0
        and 0 <= int(r["first_applied"]) < int(r["capped_time"])
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda r: (int(r["exposure_steps"]) != 75, r["id"], int(r["episode"])))
    row = candidates[0]
    row_id, scene = row["id"], int(row["episode"])
    matching = [r for r in candidates if (r["id"], int(r["episode"])) == (row_id, scene)]
    if len(matching) != 1:
        raise ValueError(f"Duplicate delivery case: {who}/{event}/{row_id}/{scene}.")
    return row_id, scene, {(who, 75, row_id, scene): row}


def select(folder, env, event, seeds, geo, db_v2=False, successful_deliveries=False):
    p = json.loads((folder / "protocol.json").read_text())
    if (p["env"], p["split"], p["episodes"], p["device"]) != (env, "test", 5, "cpu"):
        raise ValueError("Use the original CPU held-out five-scene benchmark.")
    if 90 not in p["angles"] or not {1, 75}.issubset(p["holds"]):
        raise ValueError("Missing required angular conditions.")
    counts = DB_V2_COUNTS if db_v2 else COUNTS
    if db_v2:
        manifest_hash = hashlib.sha256(Path(p["manifest"]).read_bytes()).hexdigest()
        if manifest_hash != DB_V2_MANIFEST_SHA256:
            raise ValueError("DB-v2 replay requires the corrected manifest.")
        policies = {who for seed in DB_V2_SEEDS
                    for _, who, _ in case_specs(env, seed, db_v2=True)[0]}
        if set(p["who"]) != policies:
            raise ValueError(f"Unexpected DB-v2 policy bank for {env}.")
    records = read(folder / "episodes.csv")
    if len(records) != counts[env] or not (folder / "summary.csv").is_file():
        raise ValueError(f"Incomplete {env} evaluation.")
    for seed in seeds:
        training, persistence = case_specs(env, seed, db_v2)
        if successful_deliveries:
            training = [case for case in training if case[0] == "control"]
            persistence = []
            selected = choose_delivery(records, event, training[0][1])
        else:
            specs = list(dict.fromkeys(training + persistence))
            selected = choose(records, env, event, seed, specs)
        if selected is None:
            continue
        row_id, scene, index = selected
        rows = geo.read_manifest(p["manifest"], id=row_id, env=env, split="test",
                                 robots=4, faults="healthy")
        if len(rows) != 1:
            raise ValueError(f"Mission not found in original manifest: {row_id}")
        return p, rows[0], scene, seed, training, persistence, index
    if successful_deliveries:
        raise ValueError(f"No exposed hold-75 control delivery with clean background for {env}/{event}.")
    raise ValueError(f"No commonly exposed clean-background scene for {env}/{event}.")


def replay_all(p, row, scene, event, specs, index, geo, successful_deliveries=False):
    traces, selected = {}, []
    for arm, who, hold in specs:
        print(f"Replay {who} | {event} | hold {hold}", flush=True)
        expected = index[(who, hold, row["id"], scene)]
        rs, trace = geo.rollout(row, who, p["episodes"], event, 90, hold,
                                scene=scene, device=p["device"])
        actual = rs[scene]
        fields = ("delivered", "capped_time", "triggered", "onset", "first_applied",
                  "exposed", "exposure_steps", "crossed")
        if any(str(expected[k]) != str(actual[k]) for k in fields):
            raise RuntimeError(f"Replay mismatch: {who} / {row['id']} / {hold}. "
                               "Check checkpoints, thread count and simulator version.")
        trace.update(arm=arm, hold=hold, record=actual)
        traces[(who, hold)] = trace
        selection = (
            "delivered after angular fault onset under hold 75"
            if successful_deliveries else "first common exposed clean scene"
        )
        selected.append(dict(**actual, title=NAMES[arm], selection=selection))
    ref = next(iter(traces.values()))
    for tr in traces.values():
        if tr["victim"] != ref["victim"]:
            raise ValueError("Different affected robot on matched scene")
        for k in ("pos", "crate", "rot"):
            np.testing.assert_allclose(tr["frames"][0][k], ref["frames"][0][k], atol=1e-6)
        np.testing.assert_allclose(tr["goal"], ref["goal"], atol=1e-6)
        np.testing.assert_allclose([p for p,r in tr["walls"]],
                                   [p for p,r in ref["walls"]], atol=1e-6)
    for r in selected:
        r["victim_robot_1based"] = ref["victim"] + 1
    return traces, selected


def render(traces, row, scene, event, seed, kind, out, stride=5, fps=12, dpi=105):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
    from matplotlib.transforms import Affine2D

    H = HORIZON[row["env"]]
    # Use the common trajectory bounds across all panels, rather than rescaling them.
    points = np.vstack([p for tr in traces for p in (
        tr["goal"][None,:], np.stack([f["crate"] for f in tr["frames"]]),
        np.concatenate([f["pos"] for f in tr["frames"]]))])
    center = (points.max(0) + points.min(0)) / 2
    margin = max(.32, max(max(tr["size"])/2 for tr in traces) + .14)
    half = max(.65, np.ptp(points, axis=0).max()/2 + margin)
    panels = 1 if kind == "delivery" else 2
    size = (7.6, 7.6) if panels == 1 else (10.6, 10.8)
    fig, axes = plt.subplots(panels, panels, figsize=size, facecolor="white", squeeze=False)
    fig.subplots_adjust(left=.055, right=.945, bottom=.10, top=.835, wspace=.12, hspace=.35)
    env = {"open":"Open floor", "doorway":"Doorway", "corner":"Corner"}[row["env"]]
    heading = {"training": "Training-regime comparison",
               "persistence": "Persistence comparison",
               "delivery": "Delivery after fault onset"}[kind]
    fig.suptitle(f"{env} | {heading}", y=.975, fontsize=18, fontweight="bold", color="#162337")
    fig.text(.5,.939,f"{LABELS[event]}  •  ±90°  •  75-action burst  •  deadline {H}",
             ha="center", fontsize=11, color="#334155")
    fig.text(.5,.912,row["id"] + f" | scene {scene} | training seed {seed}",
             ha="center", fontsize=9, color="#475569")
    fig.text(.5,.887,"Juliette's held-out mission | same initial scene and affected robot | no added Gaussian noise",
             ha="center", fontsize=9, color="#475569")
    legend = [Line2D([],[],marker=m,color=c,linestyle="None",label=l,markersize=7)
              for m,c,l in [("o",BLUE,"Robot"),("o",ORANGE,"Active angular fault"),
                            ("s",RED,"Crate"),("o",GREEN,"Goal"),("o","#151515","Wall")]]
    legend += [Line2D([],[],color="#64748b",ls="--",label="Pre-rotation force"),
               Line2D([],[],color=ORANGE,lw=2,label="Rotated force"),
               Line2D([],[],color="#8092a8",lw=1.5,label="Crate path")]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.043),ncol=4,
               frameon=False,fontsize=9)
    fig.text(.5,.023,"Robot markers enlarged ×1.65 (display only). Walls and crate to simulator scale. Arrows show direction.",
             ha="center", fontsize=8, color="#475569")
    caption = (
        "Illustrative scene selected for delivery after fault onset. See the benchmark for delivery rates."
        if kind == "delivery"
        else "Illustrative replay selected using common exposure only; see aggregate statistics for conclusions."
    )
    fig.text(.5, .005, caption, ha="center", fontsize=8, color="#475569")

    end = max(tr["frames"][-1]["t"] for tr in traces)
    timeline = set(range(0, end+1, stride)) | {end}
    for tr in traces:
        # Include exact onset, end of disturbance and terminal state.
        on = int(tr["record"]["first_applied"]) + 1  # rendered completed action count
        off = on + int(tr["record"]["exposure_steps"])
        timeline.update(t for t in (on-1,on,off-1,off,tr["frames"][-1]["t"]) if 0<=t<=end)
    times = [0] * (fps // 2) + sorted(timeline) + [end] * fps

    def draw(t):
        for ax,tr in zip(axes.ravel(),traces):
            ax.clear()
            f = tr["frames"][min(t,len(tr["frames"])-1)]
            ax.set(xlim=(center[0]-half,center[0]+half),
                   ylim=(center[1]-half,center[1]+half),aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#a3afbb")
            for p,r in tr["walls"]:
                ax.add_patch(Circle(p,r,fc="#151515",ec="none",zorder=1))
            ax.add_patch(Circle(tr["goal"],tr["goal_radius"],fc="#b6e6bf",
                                ec=GREEN,lw=1.5,zorder=2))
            trail = np.array([q["crate"] for q in tr["frames"][:f["t"]+1]])
            ax.plot(*trail.T,color="#8092a8",lw=1.4,alpha=.8,zorder=3)
            L,W = tr["size"]
            rect = Rectangle((-L/2,-W/2),L,W,fc=GREEN if f["delivered"] else RED,
                             ec="#334155",lw=1.1,zorder=4)
            rect.set_transform(Affine2D().rotate(f["rot"]).translate(*f["crate"])+ax.transData)
            ax.add_patch(rect)
            for j,p in enumerate(f["pos"]):
                active = f["active"] and j==tr["victim"]
                color = ORANGE if active else BLUE
                ax.add_patch(Circle(p,1.65*tr["radius"],fc=color,ec="white",lw=1.1,zorder=5))
                if j==tr["victim"]:
                    ax.add_patch(Circle(p,1.95*tr["radius"],fc="none",ec=ORANGE,
                                        lw=1.3,ls="-" if active else "--",zorder=6))
                ax.text(*p,str(j+1),color="white",ha="center",va="center",fontsize=9,
                        fontweight="bold",zorder=7)
            if f["active"]:
                p = f["pos"][tr["victim"]]
                for v,c,ls in ((f["before"],"#64748b","--"),(f["after"],ORANGE,"-")):
                    norm = np.linalg.norm(v)
                    if norm>1e-8:
                        ax.add_patch(FancyArrowPatch(p,p+.23*v/norm,arrowstyle="-|>",
                            mutation_scale=14,lw=2.1,color=c,linestyle=ls,zorder=8))
            on = int(tr["record"]["first_applied"])+1
            if f["delivered"]:
                status, color = f"DELIVERED at action {f['delivered']}",GREEN
            elif f["t"]>=H:
                status,color="DEADLINE MISSED","#b91c1c"
            elif f["active"]:
                status,color=f"FAULT ACTIVE | {f['angle']:+.0f}°",ORANGE
            elif f["t"]>=on+75:
                status,color="POST-FAULT RECOVERY","#0f766e"
            else:
                status,color="Awaiting fault milestone","#475569"
            ax.set_title(f"{NAMES[tr['arm']]}  |  hold {tr['hold']}",fontsize=12,
                         fontweight="bold",pad=20)
            ax.text(.5,1.01,status,ha="center",va="bottom",transform=ax.transAxes,
                    fontsize=10,color=color,fontweight="medium")
            ax.text(.025,.025,f"Action {f['t']:03d}/{H}  •  Robot {tr['victim']+1}",
                    color="#334155",fontsize=8,transform=ax.transAxes,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.9,pad=2),zorder=9)
        return []

    out.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, draw, frames=times, interval=1000/fps, repeat=True,
                         cache_frame_data=False)
    try:
        anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    finally:
        plt.close(fig)
    print(f"Saved {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db-v2", action="store_true", help="Replay corrected DB-v2 policies and missions")
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--envs", nargs="+", choices=list(EVENTS), default=list(EVENTS))
    p.add_argument("--seed", type=int,
                   help="Preferred seed. Try the remaining seeds if it has no common exposed scene.")
    p.add_argument("--threads", type=int, help="Override the evaluator's recorded thread count")
    p.add_argument("--contact", action="store_true", help="Use common contact stage instead of geometry-specific milestones.")
    p.add_argument("--successful-deliveries", action="store_true",
                   help="Render one exposed hold-75 control delivery per geometry")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--dpi", type=int, default=105)
    a = p.parse_args()
    if min(a.stride,a.fps,a.dpi)<1 or len(set(a.envs))!=len(a.envs):
        p.error("Use positive render settings and distinct environments.")
    if a.threads is not None and a.threads < 1:
        p.error("Threads must be positive.")
    from experiments.model_random import geometry_noise as geo
    a.root = a.root or ROOT / ("db_v2_test" if a.db_v2 else "test")
    if a.out is None:
        a.out = a.root / "visualizations" if a.db_v2 else ROOT / "visualizations" / "final"
        if a.successful_deliveries:
            a.out /= "successful_deliveries"
    bank = DB_V2_SEEDS if a.db_v2 else tuple(range(201, 206))
    preferred = bank[0] if a.seed is None else a.seed
    if preferred not in bank:
        p.error(f"Seed must be one of {bank}.")
    seeds = [preferred, *(seed for seed in bank if seed != preferred)]
    events = DB_V2_EVENTS if a.db_v2 else EVENTS
    a.out.mkdir(parents=True,exist_ok=True)
    selections = []
    for env in a.envs:
        event = "contact" if a.contact else events[env]
        protocol, row, scene, seed, training, persistence, index = select(
            a.root / env, env, event, seeds, geo, db_v2=a.db_v2,
            successful_deliveries=a.successful_deliveries,
        )
        geo.torch.set_num_threads(a.threads or protocol["threads"])
        specs = list(dict.fromkeys(training+persistence))
        traces, selected = replay_all(
            protocol, row, scene, event, specs, index, geo,
            successful_deliveries=a.successful_deliveries,
        )
        selections.extend(selected)
        prefix = "contact" if a.contact else "milestone"
        comparisons = (("delivery", training),) if a.successful_deliveries else (
            ("training", training), ("persistence", persistence),
        )
        for kind, cases in comparisons:
            filename = f"{env}_{prefix}_{kind}.gif"
            render([traces[(who,h)] for _,who,h in cases],row,scene,event,seed,kind,
                   a.out/filename,a.stride,a.fps,a.dpi)
        suffix = f"{prefix}_delivery" if a.successful_deliveries else prefix
        write(a.out / f"{env}_{suffix}_replay_cases.csv", selected)
    if selections:
        write(a.out / f"{suffix}_replay_cases.csv", selections)


if __name__ == "__main__":
    main()
