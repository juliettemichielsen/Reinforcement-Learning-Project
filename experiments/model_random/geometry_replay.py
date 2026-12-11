"""Geometry-aware GIF renderer; all wall and crate positions come from VMAS."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.transforms import Affine2D

BLUE, ORANGE, RED, GREEN = "#2164bb", "#ea9518", "#d9534f", "#23964b"


def render(traces, row, a):
    if a.stride < 1 or a.fps < 1:
        raise ValueError("Stride and FPS must be positive.")
    ref = traces[0]
    for tr in traces[1:]:
        assert tr["victim"] == ref["victim"]
        for k in ("pos", "crate"):
            np.testing.assert_allclose(tr["frames"][0][k], ref["frames"][0][k], atol=1e-6)
        np.testing.assert_allclose(tr["goal"], ref["goal"], atol=1e-6)
        np.testing.assert_allclose([p for p,r in tr["walls"]], [p for p,r in ref["walls"]], atol=1e-6)
    points = np.vstack([p for tr in traces for p in [tr["goal"][None,:],
                       np.stack([f["crate"] for f in tr["frames"]]),
                       np.concatenate([f["pos"] for f in tr["frames"]])]])
    center = (points.max(0)+points.min(0))/2
    margin = max(.30, max(max(tr["size"])/2 for tr in traces)+.12)
    half = max(.62, np.ptp(points,axis=0).max()/2+margin)
    n = len(traces)
    cols, rows = min(2,n), (n+min(2,n)-1)//min(2,n)
    h = 5.6*rows+.75
    fig, grid = plt.subplots(rows,cols,figsize=(5.8*cols,h),squeeze=False,facecolor="white")
    fig.subplots_adjust(left=.035,right=.965,bottom=.9/h,top=1-1.38/h,wspace=.08,hspace=.25)
    fig.suptitle(f"{row['env'].title()} · angular-noise recovery",fontsize=15,fontweight="bold",y=1-.08/h)
    geometry = row["geometry"].replace(";", " · ") or "open floor"
    fig.text(.5,1-.47/h,geometry,ha="center",fontsize=9,color="#475569")
    fig.text(.5,1-.69/h,f"{a.event} | ±{a.angle}° | hold {a.hold} | seed {row['seed']} | scene {a.scene}",
             ha="center",fontsize=9,color="#475569")
    legend = [Line2D([],[],marker=m,color=c,linestyle="None",label=l) for m,c,l in
              [("o",BLUE,"Robot"),("o",ORANGE,"Active angular fault"),("s",RED,"Crate"),
               ("o",GREEN,"Goal"),("o","#20242a","Wall")]]
    legend += [Line2D([],[],color="#64748b",ls="--",label="Before rotation"),
               Line2D([],[],color=ORANGE,lw=2,label="Applied direction")]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.25/h),ncol=3,
               frameon=False,fontsize=8)
    fig.text(.5,.1/h,"Robot display radius ×1.75; walls and crate to scale; arrows show direction.",
             ha="center",fontsize=8,color="#475569")
    for ax in grid.ravel()[n:]:
        ax.axis("off")
    end = max(tr["frames"][-1]["t"] for tr in traces)
    times = sorted(set(range(0,end+1,a.stride)) | {end})

    def draw(t):
        for ax,tr in zip(grid.ravel(),traces):
            ax.clear()
            f = tr["frames"][min(t,len(tr["frames"])-1)]
            ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#cbd5e1")
            for p,r in tr["walls"]:
                ax.add_patch(Circle(p,r,color="#20242a",zorder=1))
            ax.add_patch(Circle(tr["goal"],tr["goal_radius"],fc="#b6e6bf",ec=GREEN,lw=1.5,zorder=2))
            trail = np.array([q["crate"] for q in tr["frames"][:f["t"]+1]])
            ax.plot(*trail.T,color="#7b8da3",lw=1.4,alpha=.7,zorder=3)
            L,W = tr["size"]
            rect = Rectangle((-L/2,-W/2),L,W,fc=GREEN if f["delivered"] else RED,ec="#334155",lw=1,zorder=4)
            rect.set_transform(Affine2D().rotate(f["rot"]).translate(*f["crate"])+ax.transData)
            ax.add_patch(rect)
            for j,p in enumerate(f["pos"]):
                color = ORANGE if f["active"] and j==tr["victim"] else BLUE
                ax.add_patch(Circle(p,1.75*tr["radius"],fc=color,ec="white",lw=1,zorder=5))
                ax.text(*p,str(j+1),color="white",ha="center",va="center",fontsize=8,
                        fontweight="bold",zorder=6)
            if f["active"]:
                p = f["pos"][tr["victim"]]
                for v,c,ls in [(f["before"],"#64748b","--"),(f["after"],ORANGE,"-")]:
                    norm = np.linalg.norm(v)
                    if norm>1e-8:
                        ax.add_patch(FancyArrowPatch(p,p+.24*v/norm,arrowstyle="-|>",mutation_scale=14,
                                                    lw=2.2,color=c,linestyle=ls,zorder=8))
            status = (f"DELIVERED · {f['delivered']} actions" if f["delivered"] else
                      "DEADLINE MISSED" if f["t"]==({"corner":500}.get(row["env"],300)) else
                      f"ANGULAR FAULT · {f['angle']:+.1f}°" if f["active"] else
                      "No active angular fault")
            ax.set_title(f"{tr['who']}  |  Action {f['t']:03d}",fontsize=10,fontweight="bold",pad=19)
            ax.text(.5,1.01,status,ha="center",va="bottom",transform=ax.transAxes,fontsize=10,
                    color=GREEN if f["delivered"] else "#b45309" if f["active"] else "#475569")
    output=Path(a.out)
    output.parent.mkdir(parents=True,exist_ok=True)
    anim=FuncAnimation(fig,draw,frames=times,interval=1000/a.fps,repeat=True)
    anim.save(output,writer=PillowWriter(fps=a.fps),dpi=110)
    plt.close(fig)
    print("Saved",output,flush=True)
