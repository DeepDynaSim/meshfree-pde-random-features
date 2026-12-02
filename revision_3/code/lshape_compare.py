"""Compare the locked decoder to the independent P1 field and draw the duct."""

from fractions import Fraction
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np

from lshape_certificate import CONFIG, blend, evaluate, features
from lshape_reference import GridSolution, mesh, triangle_rule


ROOT = Path(__file__).resolve().parents[1]


def diagnostic(p1, candidate_fields, order):
    grid = mesh(p1.intervals)
    triangles = grid.vertices[grid.triangles].transpose(0, 2, 1)/grid.intervals
    node_values = p1.grid.ravel()[grid.triangles]
    all_errors = np.zeros(len(candidate_fields)+1)
    for shape, weight in triangle_rule(order):
        points = triangles @ shape
        truth = node_values @ shape
        errors = [truth, *(truth-evaluate(p,points) for p in candidate_fields)]
        all_errors += weight*np.array([v@v for v in errors])
    return all_errors*grid.area


def figure(p1, v, guarded, flow):
    plt.rcParams.update({"font.size":10.0,"axes.titlesize":10.4,"axes.labelsize":10,
                         "xtick.labelsize":9,"ytick.labelsize":9,"svg.fonttype":"none",
                         "pdf.fonttype":42,"savefig.facecolor":"white"})
    x = np.linspace(0,1,301)
    xx, yy = np.meshgrid(x,x)
    sample = np.column_stack((xx.ravel(),yy.ravel()))
    reference = p1.sample(sample).reshape(xx.shape)
    initial = evaluate(v,sample).reshape(xx.shape)
    corrected = evaluate(guarded,sample).reshape(xx.shape)
    fig = plt.figure(figsize=(8.4,5.9), constrained_layout=True)
    gs = fig.add_gridspec(2,4,width_ratios=[1,1,1,.045],wspace=.10,hspace=.07)
    panels = [(0,0,"(a) Finite-element reference",reference),
              (0,1,"(b) Incumbent",initial),(0,2,"(c) Certified correction",corrected),
              (1,0,"(d) Incumbent error",initial-reference),(1,1,"(e) Corrected error",corrected-reference)]
    lower = min(0,np.nanmin(initial),np.nanmin(corrected))
    upper = max(np.nanmax(reference),np.nanmax(initial),np.nanmax(corrected))
    radius = max(np.nanmax(np.abs(initial-reference)),np.nanmax(np.abs(corrected-reference)))
    field_norm, error_norm = Normalize(lower,upper), TwoSlopeNorm(0,-radius,radius)
    plotted = []
    for row,col,name,field in panels:
        ax = fig.add_subplot(gs[row,col])
        cmap, norm = ("viridis",field_norm) if row==0 else ("RdBu_r",error_norm)
        plotted.append(ax.pcolormesh(xx,yy,field,cmap=cmap,norm=norm,shading="auto",rasterized=True))
        ax.plot([0,1,1,.5,.5,0,0],[0,0,.5,.5,1,1,0],color="#374854",lw=.75)
        ax.set(aspect="equal", xlim=(-.018,1.018), ylim=(-.018,1.018), xticks=[0,.5,1],yticks=[0,.5,1],
               title=name, xlabel="Transverse x/ℓ" if row else None,
               ylabel="Transverse y/ℓ" if col==0 else None)
        if col:
            ax.tick_params(labelleft=False)
    fig.colorbar(plotted[0],cax=fig.add_subplot(gs[0,3]),label="Axial velocity (m/s)")
    fig.colorbar(plotted[-1],cax=fig.add_subplot(gs[1,3]),label="Signed error (m/s)")
    ax = fig.add_subplot(gs[1,2])
    ax.axvspan(*flow["reference_bracket"],color="#263c56",alpha=.25,zorder=1)
    ax.axvline(flow["reference_bracket"][0],color="#263c56",lw=1.25)
    cases = [("Incumbent","#87a6b3","incumbent"),("Guarded","#197f85","guarded"),("Proposal","#b87636","proposal")]
    for i,(label,color,key) in enumerate(cases):
        ax.barh(i,flow[key],color=color,height=.55,zorder=3)
    ax.set(title="(f) Volumetric flow", xlabel="Flow (mL/min)",yticks=range(3),
           yticklabels=[a[0] for a in cases],xlim=(0,3.42))
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.18)
    output = ROOT/"figures"
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"duct.png",dpi=420)
    fig.savefig(output/"duct.pdf",dpi=420)
    plt.close(fig)


def run():
    results = ROOT/"results"
    data = json.loads((results/"lshape_certificate.json").read_text(encoding="utf-8"))
    reference = json.loads((results/"lshape_reference.json").read_text(encoding="utf-8"))["levels"][-1]["duct"]
    pairs,basis = features(CONFIG)
    assert [list(p) for p in pairs] == data["basis_indices"]
    full = data["cases"]["duct"]
    v,b = (blend(basis,[float.fromhex(x) for x in full[f"{name}_hex"]]) for name in ("initial","proposal"))
    step = Fraction(float.fromhex(full["updates"]["ritz"]["best"]["alpha_hex"]))
    guarded = v+step*(b-v)
    with np.load(results/"lshape_reference_fields.npz") as fields:
        p1 = GridSolution(reference["intervals"],"duct",fields["duct"],reference)
    registered = (v,b,guarded,2*v-b)
    estimate, check = (diagnostic(p1, registered, m) for m in (4,6))
    assert np.max(np.abs(estimate-check)) < 1e-12
    labels = ("incumbent","proposal","guarded","reverse")
    relative = {key:float(np.sqrt(e/check[0])) for key,e in zip(labels,check[1:])}
    physical = CONFIG["physical_duct"]
    scale = physical["pressure_gradient_Pa_per_m"]*physical["outer_width_m"]**4/physical["viscosity_Pa_s"]*60e6
    flow = {"incumbent":scale*full["incumbent_integral"],
            "proposal":scale*full["updates"]["ritz"]["endpoint_integral"],
            "guarded":scale*full["updates"]["ritz"]["integral"],
            "reference_bracket":reference["flow"]["brackets"]["flow_mL_per_min"]}
    report = {"reference_intervals":p1.intervals,"relative_l2_to_p1":relative,
              "measured_squared_gain_against_p1":float(check[1]-check[3]),
              "measured_reverse_full_gain_against_p1":float(check[1]-check[4]),
              "maximum_square_change_between_quadratures":float(np.max(np.abs(estimate-check))),
              "quadrature_tensor_orders":[4,6],"flow_mL_per_min":flow}
    (results/"lshape_comparison.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    figure(p1,v,guarded,flow)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    run()
