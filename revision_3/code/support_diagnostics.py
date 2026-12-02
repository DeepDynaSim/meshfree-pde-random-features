"""Separate two-tail support, its finite search and the combined comparator."""

from hashlib import sha256
import json
from math import isclose, pi, sqrt
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "revision_2"
sys.path.insert(0, str(V2/"code"))

from run_revision import commit_json
from joint import dot, lval, set_precision, square
from enclosure import eigenmode, endpoints, inner, interval_waves, midpoint, nonnegative
from pde import WALL, Wave, mode_indices
from problems import cases
from mpmath import iv


REFINEMENT = 24


def continuous_support(a2, b2, c2, pairing, t):
    """Evaluate the exact support formula in binary64 for diagnostics."""
    if t == 0:
        return 0.0
    a, b, c = sqrt(a2), sqrt(b2), sqrt(c2)
    assert c <= a+b+1e-12*max(a,b,c)
    if c == 0:
        return -t*min(a,b)
    if a2+c2+2*a*pairing/t <= b2:
        return -a*t
    if b2+c2-2*b*pairing/t <= a2:
        return pairing-b*t
    x = (a2+c2-b2)/(2*c)
    return x*pairing/c-sqrt(max(0.,a2-x*x))*sqrt(max(0.,t*t-pairing*pairing/c2))


def grid_support(a2, b2, c2, pairing, t, denominator):
    values = []
    for n in range(denominator+1):
        theta = n/denominator
        radius2 = (1-theta)*a2+theta*b2-theta*(1-theta)*c2
        assert radius2 >= -1e-13*max(a2,b2,c2)
        values.append(theta*pairing-t*sqrt(max(0.,radius2)))
    return max(values)


def archived_admissions(study):
    by_cut, by_case = {}, {}
    labels = {"one_residual":"one","two_residual_only":"lens",
              "separate":"separate","combined":"joint"}
    for k in study["protocol"]["cuts"]:
        sets = {"all":[r["cuts"][str(k)] for r in study["trials"]]}
        sets.update({case:[r["cuts"][str(k)] for r in study["trials"] if r["case"]==case]
                     for case in study["protocol"]["cases"]})
        for key,trials in sets.items():
            entry = {
                "n":len(trials),
                "rules":{name:{"positive_step":sum(r[label]["alpha"]>0 for r in trials),
                              "positive_full":sum(r["endpoint"][label]>0 for r in trials)}
                         for name,label in labels.items()},
                "lens_only_additional_step_vs_one":sum(
                    r["lens"]["alpha"]>0 and r["one"]["alpha"]==0 for r in trials),
                "lens_only_additional_full_vs_one":sum(
                    r["endpoint"]["lens"]>0>=r["endpoint"]["one"] for r in trials),
                "combined_additional_step_vs_lens":sum(
                    r["joint"]["alpha"]>0 and r["lens"]["alpha"]==0 for r in trials),
                "combined_additional_full_vs_lens":sum(
                    r["endpoint"]["joint"]>0>=r["endpoint"]["lens"] for r in trials),
                "combined_strictly_better_full_floor":sum(
                    r["endpoint"]["joint"]>r["endpoint"]["lens"] for r in trials),
                "combined_cross_floor_differs":sum(
                    r["cross_floors"]["joint"]!=r["cross_floors"]["lens"] for r in trials),
                "combined_binary_step_or_floor_differs":sum(
                    (r["joint"]["alpha_hex"],r["joint"]["floor"])!=
                    (r["lens"]["alpha_hex"],r["lens"]["floor"]) for r in trials),
            }
            if key=="all":
                by_cut[str(k)] = entry
            else:
                by_case.setdefault(key,{})[str(k)] = entry
    return by_cut, by_case


def least_outside(problem, k):
    return min(problem.eigenfactor(k+1,1),problem.eigenfactor(1,k+1))


def tail_comparison(row, problem, feature_modes, config):
    a,b = [[iv.mpf(float.fromhex(value)) for value in values] for values in row["readouts_hex"][:2]]
    d = tuple(y-x for x,y in zip(a,b))
    modes = {key:dot(values,d) for key,values in feature_modes.items()}
    direction2 = iv.mpf(row["cuts"][str(config["primary_cut"])]["direction_sq"])
    residual2 = nonnegative(direction2-square(modes.values()))
    lambda_m = iv.pi**2*lval(least_outside(problem,REFINEMENT))+lval(problem.reaction)
    unseen2 = residual2/lambda_m**2
    inverse_modes = {key: (value / (iv.pi**2*lval(problem.eigenfactor(*key))
                      + lval(problem.reaction)))**2 for key,value in modes.items()}
    results = {}
    for k in config["cuts"]:
        record = row["cuts"][str(k)]
        near = sum((value for key,value in inverse_modes.items() if max(key)>k),iv.mpf(0))
        t_refined = iv.sqrt(iv.mpf([near.a,(near+unseen2).b]))
        a2,b2,c2,q,mu = [midpoint(iv.mpf(record[key])) for key in (
            "residual_before_tail_sq","residual_after_tail_sq",
            "shift_tail_sq","direction_tail_sq","projected_cross")]
        lambda_k = pi**2*float(least_outside(problem,k))+float(problem.reaction)
        t_relaxed = sqrt(q)/lambda_k
        t = midpoint(t_refined)
        assert t_refined.a <= iv.mpf(t_relaxed)+1e-15
        den = config["theta_denominator"]
        continuous = continuous_support(a2,b2,c2,q,t)
        grid_refined = grid_support(a2,b2,c2,q,t,den)
        grid_relaxed = grid_support(a2,b2,c2,q,t_relaxed,den)
        assert continuous+1e-12 >= grid_refined
        assert grid_refined+1e-12 >= grid_relaxed
        results[str(k)] = {
            "refined_dual_tail_norm":endpoints(t_refined),
            "dual_tail_midpoint":t,"relaxed_dual_tail":t_relaxed,"refined_over_relaxed":t/t_relaxed,
            "continuous_support_refined":continuous,
            "seventeen_weight_support_refined":grid_refined,
            "seventeen_weight_support_relaxed":grid_relaxed,
            "grid_loss":max(0.,continuous-grid_refined),
            "upper_scale_relaxation_loss":max(0.,grid_refined-grid_relaxed),
            "half_twidth_times_max_radius":(upper_width(t_refined)/2)*max(sqrt(a2),sqrt(b2)),
            "archive_lens_cross_difference":mu+grid_relaxed-record["cross_floors"]["lens"],
        }
    return results


def upper_width(value):
    lo,hi = endpoints(value)
    return hi-lo


def summarize_refinement(rows,cuts):
    return {str(k):{
        "n":len(rows),"median_grid_loss":median(c[str(k)]["grid_loss"] for c in rows.values()),
        "max_grid_loss":max(c[str(k)]["grid_loss"] for c in rows.values()),
        "median_relaxation_loss":median(c[str(k)]["upper_scale_relaxation_loss"] for c in rows.values()),
        "max_relaxation_loss":max(c[str(k)]["upper_scale_relaxation_loss"] for c in rows.values()),
        "median_refined_over_relaxed":median(c[str(k)]["refined_over_relaxed"] for c in rows.values()),
        "max_abs_archive_roundoff_difference":max(abs(c[str(k)]["archive_lens_cross_difference"])
                                                   for c in rows.values()),
    } for k in cuts}


def main():
    start = perf_counter()
    payload = (V2/"results/study.json").read_bytes()
    study = json.loads(payload)
    config = study["protocol"]
    set_precision(config["decimal_digits"])
    by_cut,by_case = archived_admissions(study)
    seed = config["seeds"][0]
    rows = {r["case"]:r for r in study["trials"] if r["seed"]==seed}
    problems = {p.name:p for p in cases() if p.is_diagonal}
    features = rows["smooth"]["dictionary"]
    assert all(rows[name]["dictionary"]==features for name in problems)
    atoms = [interval_waves((Wave(i,j,s,px=WALL,py=WALL),)) for i,j,s in features]
    moments = {key:tuple(inner(atom,eigenmode(*key)[1]) for atom in atoms)
               for key in mode_indices(REFINEMENT)}
    refined = {name:tail_comparison(rows[name],p,moments,config) for name,p in problems.items()}
    witness = {"a":5,"b":5,"c":[6,0],"z":[2,8],"theta_star":"2/3"}
    theorem_value = continuous_support(25,25,36,12,sqrt(68))
    grid_value = grid_support(25,25,36,12,sqrt(68),16)
    assert isclose(theorem_value,-26) and grid_value<theorem_value
    witness.update({"closed_form_support":theorem_value,"seventeen_weight_support":grid_value,
                    "grid_loss":theorem_value-grid_value})
    output = {
        "source_study_sha256":sha256(payload).hexdigest(),"admission_by_cut":by_cut,
        "admission_by_case_and_cut":by_case,"refinement_seed":seed,"refinement_cutoff":REFINEMENT,
        "controlled_both_active_witness":witness,
        "diagonal_continuous_vs_grid":refined,
        "refinement_summary":summarize_refinement(refined,config["cuts"]),
        "runtime_seconds":perf_counter()-start,
    }
    (ROOT/"results").mkdir(parents=True,exist_ok=True)
    commit_json(ROOT/"results/support_diagnostics.json",output)
    print(json.dumps({"admission_by_cut":by_cut,"refinement_summary":output["refinement_summary"],
                      "witness":witness,"runtime_seconds":output["runtime_seconds"]},indent=2))


if __name__=="__main__":
    main()
