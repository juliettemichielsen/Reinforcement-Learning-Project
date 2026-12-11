"""Generate six matched geometry/noise GIFs from completed held-out evaluation.

The scene selection uses exposure only, never delivery success or delay.
Replays preserve Juliette's manifest, simulator, policy weights and batch size.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/model_random/geometry_noise")
EVENTS = {"open": "progress:0.5", "doorway": "door_entry", "corner": "turn_mid"}
LABELS = {"progress:0.5": "50% route progress", "door_entry": "Doorway entry",
          "turn_mid": "Turn midpoint", "contact": "First crate contact"}
COUNTS = {"open": 3200, "doorway": 38400, "corner": 64000}
HORIZON = {"open": 300, "doorway": 300, "corner": 500}
ARMS = ("control", "jitter", "persistent")
NAMES = {"reference": "Juliette's reference", "control": "Control fine-tune",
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


def case_specs(env, seed):
    models = {a: f"geo_{env}_{a}_s{seed}" for a in ARMS}
    models["reference"] = f"db_{env}_r4"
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


def select(folder, env, event, seeds, geo):
    p = json.loads((folder / "protocol.json").read_text())
    if (p["env"], p["split"], p["episodes"], p["device"]) != (env, "test", 5, "cpu"):
        raise ValueError("Use the original CPU held-out five-scene benchmark.")
    if 90 not in p["angles"] or not {1, 75}.issubset(p["holds"]):
        raise ValueError("Missing required angular conditions.")
    records = read(folder / "episodes.csv")
    if len(records) != COUNTS[env] or not (folder / "summary.csv").is_file():
        raise ValueError(f"Incomplete {env} evaluation.")
    for seed in seeds:
        training, persistence = case_specs(env, seed)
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
    raise ValueError(f"No commonly exposed clean-background scene for {env}/{event}.")


def replay_all(p, row, scene, event, specs, index, geo):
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
        selected.append(dict(**actual, title=NAMES[arm], selection="first common exposed clean scene"))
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
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 10.8), facecolor="white")
    fig.subplots_adjust(left=.055, right=.945, bottom=.10, top=.835, wspace=.12, hspace=.35)
    env = {"open":"Open floor", "doorway":"Doorway", "corner":"Corner"}[row["env"]]
    heading = "Training-regime comparison" if kind=="training" else "Persistence comparison"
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
    fig.text(.5,.005,"Illustrative replay selected using common exposure only; see aggregate statistics for conclusions.",
             ha="center", fontsize=8, color="#475569")

    end = max(tr["frames"][-1]["t"] for tr in traces)
    timeline = set(range(0, end+1, stride)) | {end}
    for tr in traces:
        # Include exact onset, end of disturbance and terminal state.
        on = int(tr["record"]["first_applied"]) + 1  # rendered completed action count
        off = on + int(tr["record"]["exposure_steps"])
        timeline.update(t for t in (on-1,on,off-1,off,tr["frames"][-1]["t"]) if 0<=t<=end)
    times = sorted(timeline)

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
    p.add_argument("--root", type=Path, default=ROOT/"test")
    p.add_argument("--out", type=Path, default=ROOT/"visualizations"/"final")
    p.add_argument("--envs", nargs="+", choices=list(EVENTS), default=list(EVENTS))
    p.add_argument("--seed", type=int, choices=range(201,206), default=201,
                   help="Preferred seed; others tried in ascending order only if no common exposed scene.")
    p.add_argument("--contact", action="store_true", help="Use common contact stage instead of geometry-specific milestones.")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--dpi", type=int, default=105)
    a = p.parse_args()
    if min(a.stride,a.fps,a.dpi)<1 or len(set(a.envs))!=len(a.envs):
        p.error("Use positive render settings and distinct environments.")
    from experiments.model_random import geometry_noise as geo
    seeds = [a.seed]+[s for s in range(201,206) if s!=a.seed]
    a.out.mkdir(parents=True,exist_ok=True)
    selections = []
    for env in a.envs:
        event = "contact" if a.contact else EVENTS[env]
        protocol,row,scene,seed,training,persistence,index = select(a.root/env,env,event,seeds,geo)
        geo.torch.set_num_threads(protocol["threads"])
        specs = list(dict.fromkeys(training+persistence))
        traces, selected = replay_all(protocol,row,scene,event,specs,index,geo)
        selections.extend(selected)
        for kind, cases in (("training",training),("persistence",persistence)):
            filename = f"{env}_{'contact' if a.contact else 'milestone'}_{kind}.gif"
            render([traces[(who,h)] for _,who,h in cases],row,scene,event,seed,kind,
                   a.out/filename,a.stride,a.fps,a.dpi)
        # Write per-environment manifest immediately so finished GIFs remain reproducible.
        suffix = "contact" if a.contact else "milestone"
        write(a.out/f"{env}_{suffix}_replay_cases.csv",selected)
    if selections:
        write(a.out/("contact_replay_cases.csv" if a.contact else "milestone_replay_cases.csv"),selections)


if __name__ == "__main__":
    main()
