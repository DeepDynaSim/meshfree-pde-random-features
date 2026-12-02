"""Recheck frozen variable-diffusion pairs with minimum-residual sine adjoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import solve
from mpmath import iv

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "revision_2"
sys.path.insert(0, str(V2 / "code"))

from joint import dot, lval, quadratic, radius2, select_step, set_precision, square
from enclosure import (eigenmode, endpoints, inner, interval_waves, lower, midpoint,
                       monomial_integral, nonnegative, upper)
from pde import WALL, Wave, sine_mode
from problems import cases
from run_revision import commit_json


PROBLEM = next(item for item in cases() if item.name == "variable")
ORIGINAL_CUTOFF = 8
ADJOINT_CUTOFFS = (8, 12, 16)


def archived_interval(values):
    return iv.mpf(values)


@lru_cache(maxsize=None)
def mode_terms(i, j):
    return interval_waves(PROBLEM.apply(sine_mode(i, j, normalized=True)))


@lru_cache(maxsize=100000)
def feature_moments(wave, i, j):
    atom = interval_waves((wave,))
    return inner(atom, eigenmode(i, j)[1]), inner(atom, mode_terms(i, j))


@lru_cache(maxsize=None)
def load_moment(i, j):
    return inner(interval_waves(PROBLEM.source), eigenmode(i, j)[1])


@lru_cache(maxsize=None)
def gram_entry(i, k, j):
    """Integrate the applied sine modes after using y-orthogonality."""
    p = PROBLEM
    ai = iv.pi**2 * lval(p.ax*i*i + p.ay*j*j) + lval(p.reaction)
    ak = iv.pi**2 * lval(p.ax*k*k + p.ay*j*j) + lval(p.reaction)
    bi, bk = (iv.pi**2 * lval(p.slope*n*n) for n in (i, k))
    ci, ck = (iv.pi * lval(p.slope*n) for n in (i, k))
    ss = (ai*ak, ai*bk + bi*ak, bi*bk)
    sc = (-ai*ck, -bi*ck)
    cs = (-ci*ak, -ci*bk)
    value = iv.mpf(0)
    for n in range(3):
        plus = monomial_integral(n, i+k)
        minus = monomial_integral(n, i-k)
        value += ss[n] * (minus.real - plus.real)
        if n < 2:
            value += sc[n] * (plus.imag + minus.imag)
            value += cs[n] * (plus.imag - minus.imag)
        if n == 0:
            value += ci*ck * (plus.real + minus.real)
    return value


def crosscheck_gram():
    pairs = ((1, 1, 1), (1, 2, 4), (3, 4, 7), (6, 14, 10), (16, 16, 16))
    for i, k, j in pairs:
        diagonal_block = gram_entry(i, k, j)
        full_product = inner(mode_terms(i, j), mode_terms(k, j))
        assert (diagonal_block - full_product).a <= 0 <= (diagonal_block - full_product).b
    cross_block = inner(mode_terms(1, 2), mode_terms(2, 3))
    assert cross_block.a <= 0 <= cross_block.b
    return len(pairs) + 1


@lru_cache(maxsize=None)
def gram_block(k, j):
    triangle = tuple(tuple(gram_entry(i, n, j) for n in range(1, i+1)) for i in range(1, k+1))
    matrix = np.zeros((k, k))
    for i, row in enumerate(triangle):
        for n, value in enumerate(row):
            matrix[i, n] = matrix[n, i] = midpoint(value)
    return triangle, matrix


def adjoint_moments(waves, a, d, k):
    result = {}
    for j in range(1, k+1):
        for i in range(1, k+1):
            phi, ap = zip(*(feature_moments(w, i, j) for w in waves))
            result[i, j] = dot(phi, d), load_moment(i, j) - dot(ap, a), dot(ap, d)
    return result


def candidate(moments, k, start_from_constant):
    coords = {}
    p = PROBLEM
    for j in range(1, k+1):
        if start_from_constant:
            lambda_0 = [iv.pi**2 * lval((p.ax+p.slope/2)*i*i+p.ay*j*j)
                        + lval(p.reaction) for i in range(1, k+1)]
            values = [midpoint(moments[i, j][0] / lam) for i, lam in enumerate(lambda_0, 1)]
        else:
            _, matrix = gram_block(k, j)
            rhs = [midpoint(moments[i, j][2]) for i in range(1, k+1)]
            values = solve(matrix, rhs, assume_a="pos")
        for i, value in enumerate(values, 1):
            coords[i, j] = float(value)
    return coords


def certificate(moments, coords, k, residual, d2, denominator, separate_corr):
    start = perf_counter()
    y = {mode:iv.mpf(c) for mode, c in coords.items()}
    ry = dot((moments[mode][1] for mode in y), y.values())
    ay = dot((moments[mode][2] for mode in y), y.values())
    norm2 = sum((quadratic(gram_block(k, j)[0], tuple(y[i, j] for i in range(1, k+1)))
                 for j in range(1, k+1)), iv.mpf(0))
    defect = iv.sqrt(nonnegative(d2 - 2*ay + norm2))
    p = PROBLEM
    lambda_min = (iv.pi**2 * lval(min(p.ax, p.ax+p.slope)+p.ay) + lval(p.reaction)).a
    delta = (defect.b / lambda_min).b
    candidates = []
    for n in range(denominator+1):
        theta = iv.mpf(n)/denominator
        evaluated = (theta*d2 + ry - theta*ay).a
        bound = iv.sqrt(radius2(*residual, theta)).b * delta
        candidates.append(((evaluated - bound).a, n, evaluated, bound.b))
    correlation, theta_n, nominal, penalty = max(candidates, key=lambda item:item[0])
    combined = max(correlation, separate_corr)
    result = {
        "n_modes":k*k, "adjoint_coefficients_hex":[[i,j,value.hex()] for (i,j),value in coords.items()],
        "adjoint_defect":endpoints(defect), "theta_numerator":theta_n,
        "uncorrected_cross_at_best_theta_lower":lower(nominal),
        "defect_penalty_at_best_theta_upper":upper(penalty),
        "one_cross_floor":lower(candidates[0][0]), "two_residual_cross_floor":lower(correlation),
        "combined_cross_floor":lower(combined), "one_endpoint_floor":lower(2*candidates[0][0]-d2.b),
        "two_residual_endpoint_floor":lower(2*correlation-d2.b),
        "combined_endpoint_floor":lower(2*combined-d2.b),
    }
    for key, bound in (("one",candidates[0][0]),("two_residual",correlation),("combined",combined)):
        result[key] = select_step(bound,d2)
    result["seconds_cert_only"] = perf_counter()-start
    return result


def validate_certificate(result, rho, d2):
    """Use manufactured truth only after the bound and step are selected."""
    full_gain = 2*rho-d2
    for key in ("one","two_residual","combined"):
        assert full_gain.a >= iv.mpf(result[f"{key}_endpoint_floor"])
        step = result[key]
        alpha = iv.mpf(step["alpha"])
        actual = 2*alpha*rho-alpha**2*d2
        assert actual.a >= iv.mpf(step["floor"])
        step["analytic_gain_interval"] = endpoints(actual)
        if step["alpha"] > 0:
            step["effectivity_lower"] = lower(iv.mpf(step["floor"])/actual.b)


def reproduce_trial(task):
    row, tol, denominator, precision = task
    if iv.dps != precision:
        set_precision(precision)
    start = perf_counter()
    base = row["cuts"][str(ORIGINAL_CUTOFF)]
    waves = tuple(Wave(i,j,sine,px=WALL,py=WALL) for i,j,sine in row["dictionary"])
    a, b = [[iv.mpf(float.fromhex(x)) for x in values] for values in row["readouts_hex"][:2]]
    d = [right-left for left,right in zip(a,b)]
    d_terms = {}
    for wave, weight in zip(waves,d):
        interval_waves((wave,), factor=weight, target=d_terms)
    d2 = archived_interval(base["direction_sq"])
    assert (d2-inner(d_terms,d_terms)).a <= 0 <= (d2-inner(d_terms,d_terms)).b
    moments = adjoint_moments(waves,a,d,max(ADJOINT_CUTOFFS))
    retained = tuple(moments[i,j] for i in range(1,ORIGINAL_CUTOFF+1)
                     for j in range(1,ORIGINAL_CUTOFF+1))
    r_v = [row[1] for row in retained]
    shift = [row[2] for row in retained]
    r_b = [x-y for x,y in zip(r_v,shift)]
    residual = tuple(nonnegative(archived_interval(base[name])+square(projected))
                     for name,projected in (("residual_before_tail_sq",r_v),
                                            ("residual_after_tail_sq",r_b),("shift_tail_sq",shift)))
    separate_corr = iv.mpf(base["cross_floors"]["separate"])
    baseline = {
        "adjoint_defect_upper":base["adjoint_defect_upper"],
        "theta_numerator":base["theta_numerator"],
        "one_cross_floor":base["cross_floors"]["one"],
        "two_residual_cross_floor":base["cross_floors"]["lens"],
        "combined_cross_floor":base["cross_floors"]["joint"],
        "one_endpoint_floor":base["endpoint"]["one"],
        "two_residual_endpoint_floor":base["endpoint"]["lens"],
        "combined_endpoint_floor":base["endpoint"]["joint"],
        "one":base["one"], "two_residual":base["lens"], "combined":base["joint"],
    }
    measured = {}
    candidates = (("constant_8_exact_norm",ORIGINAL_CUTOFF,True),) + tuple(
        (f"minimum_residual_{k}",k,False) for k in ADJOINT_CUTOFFS)
    for label,k,constant in candidates:
        now = perf_counter()
        coords = candidate(moments,k,constant)
        solution_elapsed = perf_counter()-now
        measured[label] = certificate(moments,coords,k,residual,d2,denominator,separate_corr)
        measured[label]["seconds_numerical_solve_and_gram"] = solution_elapsed
    bounds = [measured[label]["adjoint_defect"][1] for label,_,_ in candidates]
    assert bounds[0] <= baseline["adjoint_defect_upper"] + 1e-13
    assert all(y <= x + 1e-13 for x,y in zip(bounds,bounds[1:]))
    error_terms = interval_waves(PROBLEM.exact)
    for wave, left in zip(waves,a):
        interval_waves((wave,), factor=-left, target=error_terms)
    rho = inner(error_terms,d_terms)
    for tested in measured.values():
        validate_certificate(tested,rho,d2)
    return {
        "seed":row["seed"],"oracle_eligible":base["oracle_gain"]>tol,
        "analytic_cross":endpoints(rho),"archived_oracle_gain":base["oracle_gain"],
        "total_residual_squares":[endpoints(x) for x in residual],
        "archived_triangle_8":baseline,**measured,"seconds_total":perf_counter()-start,
    }


def summarize(trials):
    labels = ["archived_triangle_8", "constant_8_exact_norm",
              *[f"minimum_residual_{k}" for k in ADJOINT_CUTOFFS]]
    eligible = [row for row in trials if row["oracle_eligible"]]
    originally_rejected = [row for row in eligible if row[labels[0]]["combined"]["alpha"] == 0]
    by_variant = {}
    for label in labels:
        block = [r[label] for r in trials]
        d = {"median_upper_defect":median(
            r["adjoint_defect_upper"] if "adjoint_defect_upper" in r else r["adjoint_defect"][1]
            for r in block)}
        for rule in ("one","two_residual","combined"):
            d[rule] = {
                "accepted":sum(r[rule]["alpha"]>0 for r in block),
                "full_certified":sum(r[f"{rule}_endpoint_floor"]>0 for r in block),
                "oracle_positive_abstentions":[r["seed"] for r in eligible if r[label][rule]["alpha"]==0],
                "new_admissions_among_old_abstentions":[r["seed"] for r in originally_rejected
                                                        if r[label][rule]["alpha"]>0],
            }
        if label != labels[0]:
            d["retained_optimism_in_abstentions"] = sum(
                r["combined"]["alpha"]==0 and r["uncorrected_cross_at_best_theta_lower"]>0 for r in block)
            d["median_seconds_solve_gram"] = median(r["seconds_numerical_solve_and_gram"] for r in block)
            d["median_seconds_cert_only"] = median(r["seconds_cert_only"] for r in block)
        by_variant[label] = d
    checks = len(trials)*(len(labels)-1)*3
    return {"oracle_eligible":len(eligible),"by_variant":by_variant,
            "manufactured_stored_step_checks":checks,"manufactured_full_step_checks":checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--output",type=Path,default=ROOT/"results/variable_adjoint.json")
    args = parser.parse_args()
    start = perf_counter()
    study_path = V2/"results/study.json"
    data = study_path.read_bytes()
    study = json.loads(data)
    config = study["protocol"]
    assert config["primary_cut"] == ORIGINAL_CUTOFF
    precision = config["decimal_digits"]
    set_precision(precision)
    gram_checks = crosscheck_gram()
    pairs = [r for r in study["trials"] if r["case"]=="variable"
             and (args.seed is None or args.seed==r["seed"])]
    assert len(pairs)==(24 if args.seed is None else 1)
    tasks = [(r,config["absolute_check_tolerance"],config["theta_denominator"],precision) for r in pairs]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = []
            for row in pool.map(reproduce_trial,tasks):
                rows.append(row)
                print(f"Rechecked variable seed {row['seed']} ({len(rows)}/{len(tasks)})",flush=True)
    else:
        rows = [reproduce_trial(task) for task in tasks]
    result = {
        "source_study_sha256":sha256(data).hexdigest(),"original_cutoff":ORIGINAL_CUTOFF,
        "adjoint_cutoffs":ADJOINT_CUTOFFS,"theta_denominator":config["theta_denominator"],
        "precision_dps":precision,"gram_crosschecks":gram_checks,"workers":args.workers,
        "trials":rows,"summary":summarize(rows),"total_wall_seconds":perf_counter()-start,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    commit_json(args.output,result)
    for label,diag in result["summary"]["by_variant"].items():
        print(f"{label}: admitted {diag['combined']['accepted']}, "
              f"full {diag['combined']['full_certified']}, median defect {diag['median_upper_defect']:.7g}")


if __name__ == "__main__":
    main()
