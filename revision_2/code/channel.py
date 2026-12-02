"""Certified fixed-readout demonstration for the plane Poiseuille reduction."""

from dataclasses import replace
from fractions import Fraction
import json

from run_revision import ROOT, commit_json
from joint import dot, lens_floor, select_step, square
from enclosure import endpoints, inner, interval_waves, nonnegative, norm_squared
from independent_reference import solve_poisson
from pde import WALL, Wave, differentiate, evaluate

from mpmath import iv
import numpy as np
from scipy import linalg
from scipy.stats import qmc


def points(y):
    return np.column_stack((np.zeros_like(y), y))


def operator(waves):
    return tuple(replace(term,scale=-term.scale) for w in waves
                 for term in differentiate(w,1,2))


def field(waves, y, op=False):
    xy=points(y)
    return np.column_stack([evaluate(operator((w,)) if op else (w,),xy) for w in waves])


def fit(waves, cfg):
    y=qmc.Sobol(1,scramble=True,seed=cfg["point_seed"]).random_base2(cfg["samples_power"])[:,0]
    h=field(waves,y,op=True)
    k=np.arange(1,cfg["training_cutoff"]+1)
    t=np.sqrt(2)*np.sin(np.pi*y[:,None]*k)/(k*k)
    m=t.T @ h / len(y)
    f=t.mean(axis=0)
    r=np.sqrt(cfg["ridge"])*np.eye(len(waves))
    no=np.zeros(len(waves))
    g=np.vstack((h/np.sqrt(len(y)),r))
    a=linalg.lstsq(g,np.r_[np.ones(len(y))/np.sqrt(len(y)),no])[0]
    w=np.sqrt(cfg["strong_weight"]/len(y))
    b=linalg.lstsq(np.vstack((w*h,m,r)),np.r_[np.full(len(y),w),f,no])[0]
    return a,b


def certify(waves, a, b, cutoffs):
    convert=lambda coeff:[iv.mpf(float(k)) for k in coeff]
    ca,cb=convert(a),convert(b)
    d=[y-x for x,y in zip(ca,cb)]
    def sum_atoms(weights, op=False, loads=None):
        out={} if loads is None else interval_waves(loads)
        for wave,c in zip(waves,weights):
            interval_waves(operator((wave,)) if op else (wave,),factor=c,target=out)
        return out
    load=(Wave(0,0),)
    r=[sum_atoms([-x for x in c],True,load) for c in (ca,cb)]
    p=sum_atoms(d)
    ap=sum_atoms(d,True)
    r2=[norm_squared(x) for x in r]
    d2,c2=norm_squared(p),norm_squared(ap)
    coefficients=[]
    for k in range(1,max(cutoffs)+1):
        phi=interval_waves((Wave(0,k,sine=True),),factor=iv.sqrt(2))
        coefficients.append(tuple(inner(a,phi) for a in [*r,p,ap]))
    out={}
    for k in cutoffs:
        rv,rb,dk,cd=zip(*coefficients[:k])
        rv_tail,rb_tail=(nonnegative(norm-square(v)) for norm,v in zip(r2,(rv,rb)))
        d_tail=nonnegative(d2-square(dk))
        ad_tail=nonnegative(c2-square(cd))
        dot_known=dot(rv,[v/(iv.pi*i)**2 for i,v in enumerate(dk,1)])
        t=iv.sqrt(d_tail)/(iv.pi*(k+1))**2
        support,theta=lens_floor(rv_tail,rb_tail,ad_tail,d_tail,t)
        decision=select_step((dot_known+support).a,d2)
        out[k]={**decision,"theta_numerator":theta,"residual_before_tail_sq":endpoints(rv_tail),
                "residual_after_tail_sq":endpoints(rb_tail),"direction_sq":endpoints(d2)}
    return out


def run():
    cfg=json.loads((ROOT/"data/channel_protocol.json").read_text(encoding="utf-8"))
    pool=[(k,s) for k in range(1,cfg["frequency_cap"]+1) for s in (False,True)]
    rng=np.random.default_rng(cfg["dictionary_seed"])
    waves=tuple(Wave(0,pool[i][0],pool[i][1],py=WALL)
                for i in rng.choice(len(pool),cfg["features"],replace=False))
    a,b=fit(waves,cfg)
    cuts=certify(waves,a,b,cfg["audit_cutoffs"])
    q=cuts[cfg["primary_cutoff"]]
    fd=solve_poisson(lambda nodes: np.ones(len(nodes)),cfg["reference_intervals"],dimension=1)
    nodes,w=np.polynomial.legendre.leggauss(cfg["gauss_order"])
    y=(nodes+1)/2
    w=w/2
    exact=y*(1-y)/2
    va,vb=(field(waves,y) @ z for z in (a,b))
    guarded=va+q["alpha"]*(vb-va)
    fd_grid=fd.predict(y[:,None])
    norm=lambda v:float(w @ ((v-exact)**2))
    assert norm(va)-norm(guarded)+2e-13 >= q["floor"]
    wall=field(waves,np.array([0.,1.]))
    assert np.max(np.abs(wall)) == 0
    result={"config":cfg,"dictionary":[[v.ky,v.sine] for v in waves],
            "readouts_hex":[[float(u).hex() for u in x] for x in (a,b)],"cuts":cuts,
            "relative_l2":{k:float(np.sqrt(120*norm(val))) for k,val in
                      (("incumbent",va),("proposal",vb),("guarded",guarded),("fd",fd_grid))},
            "observed_gain":norm(va)-norm(guarded),
            "flow_rate":{"exact":1/12,"guarded":float(w @ guarded)},
            "fd_stencil_defect":fd.relative_stencil_defect,
            "output_wall_value_max_abs":float(np.max(np.abs(wall)))}
    commit_json(ROOT/"results/channel.json",result)
    print(json.dumps({k:result[k] for k in ("relative_l2","observed_gain","flow_rate")},indent=2))


if __name__=="__main__":
    run()
