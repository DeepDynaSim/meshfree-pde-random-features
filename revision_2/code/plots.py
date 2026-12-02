"""Vector and high-resolution raster figures derived from the archived revision."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Rectangle
import numpy as np

from run_revision import ROOT
from benchmark import quadrature
from pde import WALL, Wave, design, evaluate, mode_indices, mode_values
from problems import cases

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
COLORS = ("#076a83", "#bd552f", "#42733f", "#705181", "#383d4b")
SHORT = {"smooth":"Smooth", "multiscale":"Multiscale", "localized":"Localized",
         "prescribed":"Prescribed", "high_frequency":"High freq.", "mixed_sign":"Mixed sign",
         "anisotropic":"Anisotropic", "reaction":"Reaction", "variable":"Variable"}
OUT = ROOT / "figures"


def save(fig, name):
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=420, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def geometry(iterations):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25, 3.24), constrained_layout=True)
    for point, color, tag in (((0, 0), COLORS[0], "Incumbent ball"),
                              ((6, 0), COLORS[1], "Proposal ball")):
        a.add_patch(Circle(point, 5, color=color, alpha=.15))
        a.add_patch(Circle(point, 5, fill=False, edgecolor=color, linewidth=1.2, label=tag))
    x = np.linspace(1, 5, 400)
    height = np.sqrt(np.minimum(25 - x**2, 25 - (x-6)**2))
    a.fill_between(x, -height, height, color=COLORS[2], alpha=.23)
    a.scatter([3], [-4], color=COLORS[4], s=26)
    a.annotate(r"$h_*=(3,-4)$", xy=(3,-4), xytext=(4.2,-4.55),
               arrowprops={"arrowstyle":"-", "lw":.7})
    a.axhline(-5, color="#aaa", lw=.7, ls="--")
    a.set(aspect="equal", xlim=(-5.4,11.4), ylim=(-5.7,5.4), xlabel=r"Axial coordinate",
          ylabel=r"Objective coordinate", title="(a) Both tail constraints active")
    a.legend(loc="upper center", frameon=False, fontsize=7.5)

    v = iterations["controlled"]["independent_analytic"]
    alpha = np.linspace(0, 1, 301)
    loss = lambda rho: 2 * alpha * rho - alpha**2 * v["direction_norm_squared"]
    b.plot(alpha, loss(v["low_correlation"]), lw=1.5, color=COLORS[0], label="Retained-mode proxy")
    b.plot(alpha, loss(v["complete_correlation"]), lw=1.5, color=COLORS[1], label="Continuum gain")
    b.axvline(v["projection_alpha"], color=COLORS[4], ls=":", lw=.9)
    b.scatter([v["projection_alpha"]], [v["projection_gain"]], color=COLORS[1], s=26)
    b.scatter([0], [0], color=COLORS[4], s=18, label="Certified abstention")
    b.axhline(0, color="#aaa", lw=.7)
    b.set(xlabel=r"Blend coefficient $\alpha$", ylabel="Squared gain",
          title="(b) Constructed hard-wall stress")
    b.legend(frameon=False, fontsize=7.5)
    save(fig, "geometry")


def evidence(study):
    fig, (a,b) = plt.subplots(1, 2, figsize=(7.55, 3.32), gridspec_kw={"width_ratios":[.86, 1.14]},
                               constrained_layout=True)
    cuts = study["protocol"]["cuts"]
    rows = study["trials"]
    for rule, color, lab, style in (("one",COLORS[0],"One tail","o-"),
                                    ("lens",COLORS[1],"Two tails","s--"),
                                    ("separate",COLORS[2],"Separate","^:")):
        totals = [sum(row["cuts"][str(k)]["endpoint"][rule] > 0 for row in rows) for k in cuts]
        a.plot(cuts, totals,style,color=color,label=lab,ms=5)
    a.set(xlabel=r"Square cutoff $K$", ylabel="Full steps certified", xticks=cuts,
          ylim=(-2, 146), title="(a) Matched model pairs")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    grouped = []
    labels = []
    for case in study["protocol"]["cases"]:
        eta = [r["cuts"]["8"]["joint"]["effectivity"] for r in rows if r["case"] == case]
        yes = [v for v in eta if v is not None]
        if yes:
            labels.append(SHORT[case])
            grouped.append(yes)
    artists = b.boxplot(grouped, vert=False, labels=labels, patch_artist=True, widths=.52,
                        showfliers=True, flierprops={"markersize":2.8})
    for patch in artists["boxes"]:
        patch.set(facecolor="#c2dfe7", edgecolor=COLORS[0])
    for median in artists["medians"]:
        median.set(color="#1e3440", linewidth=1.2)
    b.invert_yaxis()
    b.set(xlim=(0,1.04), xlabel="Certified / observed gain", title="(b) Joint effectivity at K = 8")
    save(fig, "evidence")


def data_for(study, label):
    selected = next(t for t in study["trials"] if t["case"] == label
                    and t["seed"] == study["protocol"]["seeds"][0])
    case = next(p for p in cases() if p.name == label)
    waves = [Wave(i,j,s,px=WALL,py=WALL) for i,j,s in selected["dictionary"]]
    ca, cb = (np.array([float.fromhex(x) for x in row]) for row in selected["readouts_hex"][:2])
    alpha = selected["cuts"]["8"]["joint"]["alpha"]
    return case, waves, ca, cb, alpha, selected


def fields(study):
    case, waves, ca, cb, alpha, selected = data_for(study, "localized")
    axis = np.linspace(0, 1, 155)
    xx, yy = np.meshgrid(axis, axis)
    xy = np.column_stack((xx.ravel(),yy.ravel()))
    vp, bp = (design(waves, xy) @ co for co in (ca,cb))
    data = [case.truth(xy), vp, bp, vp + alpha*(bp-vp)]
    errors = [x-data[0] for x in data[1:]]
    fig, axes = plt.subplots(2,4,figsize=(7.25,3.74),constrained_layout=True)
    mn = min(x.min() for x in data)
    mx = max(x.max() for x in data)
    for i,(ax, field, lab) in enumerate(zip(axes[0], data, ("Exact field","Incumbent","Proposal","Safeguarded"))):
        z = ax.imshow(field.reshape(xx.shape), origin="lower", extent=(0,1,0,1),
                      cmap="viridis", vmin=mn, vmax=mx, interpolation="bilinear")
        ax.set(title=lab, xticks=[], yticks=[0,.5,1] if i==0 else [])
    fig.colorbar(z, ax=list(axes[0]), fraction=.028, pad=.018, label="Field")
    span = max(np.max(np.abs(x)) for x in errors)
    axes[1,0].axis("off")
    axes[1,0].text(.02,.45,f"Localized load\nSeed {selected['seed']}\n$K=8$, $\\alpha={alpha:.3f}$",
                   transform=axes[1,0].transAxes, va="center", linespacing=1.5)
    for i,(ax, delta, lab) in enumerate(zip(axes[1,1:], errors, ("Incumbent error","Proposal error","Guarded error"))):
        z2 = ax.imshow(delta.reshape(xx.shape), origin="lower", extent=(0,1,0,1),
                       cmap="RdBu_r", vmin=-span,vmax=span,interpolation="bilinear")
        ax.set(title=lab, xticks=[0,.5,1], yticks=[0,.5,1] if i==0 else [])
    fig.colorbar(z2, ax=list(axes[1]), fraction=.028, pad=.018, label="Signed error")
    save(fig, "fields")


def residual(study):
    case, waves, ca, cb, _, trial = data_for(study,"mixed_sign")
    points, weights = quadrature(96)
    K = 20
    modes = mode_indices(K)
    basis = mode_values(points, modes)
    h = np.column_stack([evaluate(case.apply((w,)),points) for w in waves])
    f = case.forcing(points)
    r = [np.abs(basis.T @ ((f-h @ co)*weights)).reshape(K,K) for co in (ca,cb)]
    fig, (a,b,c) = plt.subplots(1,3,figsize=(7.9,2.9),constrained_layout=True,
                               gridspec_kw={"width_ratios":[1,1,1.32]})
    top = max(v.max() for v in r)
    floor = top*1e-6
    for label,x,ax in zip(("Incumbent","Proposal"),r,(a,b)):
        img = ax.imshow(np.maximum(x.T,floor), origin="lower", extent=(.5,K+.5,.5,K+.5),
                        norm=LogNorm(floor,top),cmap="magma",interpolation="nearest")
        ax.add_patch(Rectangle((.5,.5),8,8,fill=False,ls="--",linewidth=1.1,color="#4eece0"))
        ax.set(xlabel=r"Mode $i$", ylabel=r"Mode $j$" if ax is a else None, title=label,
               xticks=[1,8,16,20],yticks=[1,8,16,20])
    fig.colorbar(img, ax=[a,b], fraction=.035, pad=.017, label="Residual moment")
    cuts = [int(x) for x in trial["cuts"]]
    for side, color,label in (("before",COLORS[0],"Incumbent tail"),("after",COLORS[1],"Proposal tail")):
        tail = [np.sqrt(max(0,d[f"residual_{side}_tail_sq"][1])) for d in trial["cuts"].values()]
        c.plot(cuts,tail,"o-",color=color,label=label,lw=1.4,ms=4)
    c.set(xlabel=r"Cutoff $K$", ylabel=r"Omitted residual norm",xticks=cuts,title="Omitted residual")
    c.legend(frameon=False,fontsize=7)
    save(fig, "residual")


def gallery(study):
    axis=np.linspace(0,1,151)
    xx,yy=np.meshgrid(axis,axis)
    xy=np.column_stack((xx.ravel(),yy.ravel()))
    fig, axes=plt.subplots(3,4,figsize=(7.9,5.65),constrained_layout=True)
    for row,label in enumerate(("smooth","high_frequency","variable")):
        p,waves,ca,cb,alpha,_=data_for(study,label)
        values=design(waves,xy)
        exact=p.truth(xy)
        a=values @ ca
        out=a+alpha*(values @ cb-a)
        lo=min(x.min() for x in (exact,a,out))
        hi=max(x.max() for x in (exact,a,out))
        for col,field in enumerate((exact,a,out)):
            ax=axes[row,col]
            image=ax.imshow(field.reshape(xx.shape),origin="lower",extent=(0,1,0,1),
                            vmin=lo,vmax=hi,cmap="viridis")
            ax.set(xticks=[0,.5,1] if row==2 else [],yticks=[0,.5,1] if col==0 else [])
            if row==0: ax.set_title(("Analytic","Incumbent","Safeguarded")[col])
            if col==0: ax.set_ylabel(SHORT[label])
        fig.colorbar(image,ax=list(axes[row,:3]),fraction=.029,pad=.014)
        error=out-exact
        span=max(float(np.max(np.abs(error))),np.finfo(float).eps)
        ep=axes[row,3].imshow(error.reshape(xx.shape),origin="lower",extent=(0,1,0,1),
                            vmin=-span,vmax=span,cmap="RdBu_r")
        axes[row,3].set(xticks=[0,.5,1] if row==2 else [],yticks=[])
        if row==0: axes[row,3].set_title("Safeguarded error")
        fig.colorbar(ep,ax=axes[row,3],fraction=.046,pad=.022)
    save(fig,"gallery")


def channel(data):
    from channel import field
    from independent_reference import solve_poisson
    y=np.linspace(0,1,171)
    exact=y*(1-y)/2
    model=[Wave(0,k,s,py=WALL) for k,s in data["dictionary"]]
    a,b=(np.array([float.fromhex(c) for c in coef]) for coef in data["readouts_hex"])
    mat=field(model,y)
    alpha=data["cuts"][str(data["config"]["primary_cutoff"])]["alpha"]
    initial=mat @ a
    result=initial+alpha*(mat @ b-initial)
    err=result-exact
    fd=solve_poisson(lambda nodes:np.ones(len(nodes)),64,dimension=1).predict(y[:,None])
    fig,axes=plt.subplots(2,2,figsize=(7.3,3.7),constrained_layout=True)
    def strip(ax,value,low,high,cmap,title):
        im=ax.imshow(np.repeat(value[:,None],144,axis=1),origin="lower",
                     extent=(0,4,0,1),aspect="auto",cmap=cmap,vmin=low,vmax=high,
                     interpolation="bilinear")
        ax.set(title=title,xlabel=r"Streamwise position $x/h$",ylabel=r"$\eta=y/h$",
               yticks=[0,.5,1])
        fig.colorbar(im,ax=ax,fraction=.058,pad=.022)
    for ax, values, title in ((axes[0,0],exact,"(a) Exact axial velocity"),
                              (axes[0,1],result,"(b) Safeguarded axial velocity")):
        strip(ax,values,0,.125,"viridis",title)
    span=float(np.max(np.abs(err)))
    strip(axes[1,0],err,-span,span,"RdBu_r","(c) Safeguarded minus exact")
    ax=axes[1,1]
    ax.plot(y,exact,color=COLORS[4],label="Exact",lw=1.65)
    ax.plot(y,result,"--",color=COLORS[0],label="Safeguarded",lw=1.4)
    ax.plot(y,initial,":",color=COLORS[1],label="Incumbent",lw=1.2)
    ax.plot(y[::16],fd[::16],"o",mfc="none",color=COLORS[2],label="FD-64",ms=3.7)
    ax.set(title="(d) Cross-channel profiles",xlabel=r"$\eta=y/h$",ylabel="Axial velocity",
           xlim=(0,1))
    ax.legend(frameon=False,fontsize=7.2,loc="lower center",ncol=2)
    save(fig,"channel")


def cost(study, sensitivity, repeated):
    fig, axes = plt.subplots(2,2,figsize=(7.35,5.08),constrained_layout=True)
    for axis, factor, label in ((axes[0,0],"width","Feature width"),(axes[0,1],"points","Training points")):
        for case,color in (("smooth",COLORS[0]),("mixed_sign",COLORS[1])):
            rows = [q for q in sensitivity["summaries"] if q["factor"]==factor and q["case"]==case]
            axis.plot([r["level"] for r in rows],[100*r["relative"]["incumbent"]["median"] for r in rows],
                      "o--",ms=3,color=color,label=SHORT[case]+" fit")
            keep = [r for r in rows if r["audited"]]
            axis.plot([r["level"] for r in keep],[100*r["relative"]["joint"]["median"] for r in keep],
                      "s-",ms=3,color=color,label=SHORT[case]+" guarded")
        axis.set(xlabel=label,ylabel="Median relative L² (%)",yscale="log",xscale="log")
    axes[0,0].set_title("(a) Width sweep")
    axes[0,1].set_title("(b) Point sweep")
    axes[0,1].legend(frameon=False,fontsize=7)
    ax=axes[1,0]
    rows = [q for q in sensitivity["summaries"] if q["factor"]=="width" and q["case"]=="smooth"]
    ax.plot([r["level"] for r in rows],[r["seconds"]["fit"]["median"] for r in rows],
            "o--",color=COLORS[0],label="Three fits")
    keep=[r for r in rows if r["audited"]]
    ax.plot([r["level"] for r in keep],
            [sum(r["seconds"][stage]["median"] for stage in ("gram","source","correction","cut"))
             for r in keep],"s-",color=COLORS[1],label="Audit stages")
    ax.set(title="(c) Cold interval work",xlabel="Feature width", ylabel="Wall seconds",
           xscale="log",yscale="log")
    ax.legend(frameon=False,fontsize=7)
    ax=axes[1,1]
    for entry,color in zip(repeated["repeated"],COLORS):
        steps=entry["steps"]
        before=steps[0]["before"]
        ax.plot(range(len(steps)+1),[1]+[r["after"]/before for r in steps],"o-",ms=2.5,label=SHORT[entry["case"]],color=color)
    ax.set(title="(d) Repeated fixed-space decisions",xlabel="Candidate index",ylabel="Squared error / initial")
    ax.legend(frameon=False,fontsize=7)
    save(fig, "cost")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    def load(name):
        return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))
    study, iter_data, sensitivity, channel_data = map(load, ("study","iterations","sensitivity","channel"))
    geometry(iter_data)
    evidence(study)
    fields(study)
    residual(study)
    gallery(study)
    cost(study, sensitivity, iter_data)
    channel(channel_data)
