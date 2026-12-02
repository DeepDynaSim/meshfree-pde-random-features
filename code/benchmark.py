"""Run the frozen experiment and retain per-seed records and binary coefficients."""

import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import mpmath
import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss
from threadpoolctl import threadpool_info

from enclosure import certify_pair, forcing_modes, midpoint
from independent_reference import solve_poisson
from pde import design, dictionary, mode_values, problems, train_pair


ROOT = Path(__file__).resolve().parents[1]


def quadrature(order):
    nodes, weights = leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel())), np.outer(weights, weights).ravel()


def squared(weights, values):
    return float(weights @ (values**2))


def relative(weights, predicted, truth):
    return np.sqrt(squared(weights, predicted - truth) / squared(weights, truth)).item()


def references(config, cases, points, weights):
    info, fields, direct = [], {}, []
    for case in cases:
        grids = []
        for intervals in config["fd_intervals"]:
            repeats = [solve_poisson(case.forcing, intervals)
                       for _ in range(config["fd_timing_repeats"])]
            grids.append((intervals, repeats, repeats[-1].predict(points)))
        fields[case.name] = grids[-1][1][-1]
        analytic = case.truth(points) if case.exact else None
        for index, (intervals, repeats, field) in enumerate(grids):
            seconds = [item.wall_seconds for item in repeats]
            info.append({
                "case": case.name, "intervals": intervals,
                "interior_points": repeats[-1].interior_points,
                "raw_solve_seconds": seconds,
                "median_solve_seconds": median(seconds),
                "relative_stencil_defect": repeats[-1].relative_stencil_defect,
                "relative_l2_analytic": relative(weights, field, analytic) if case.exact else None,
                "relative_l2_to_next_finer": (
                    relative(weights, field, grids[index + 1][2])
                    if index + 1 < len(grids) else None),
            })
        truth = analytic if case.exact else grids[-1][2]
        for cutoff in (config["primary_cutoff"], max(config["audit_cutoffs"])):
            start = perf_counter()
            moment = forcing_modes(case.source, cutoff)
            coefficient = np.array([midpoint(value) for value in moment.values()])
            seconds = perf_counter() - start
            estimate = mode_values(points, list(moment)) @ coefficient
            direct.append({
                "case": case.name, "cutoff": cutoff, "modes": len(moment),
                "relative_l2": relative(weights, estimate, truth),
                "reference": "analytic" if case.exact else f"FD-{grids[-1][0]}",
                "interval_coefficient_seconds": seconds,
            })
    return info, fields, direct


def run_trial(case, seed, config, points, weights, check_points, check_weights, fd):
    start = perf_counter()
    waves = dictionary(config["features"], config["frequency_cap"], seed)
    ca, cb = train_pair(waves, case, config["train_points_power"],
                        config["point_seed_offset"] + seed, config["training_cutoff"],
                        config["proposal_strong_weight"], config["ridge"])
    train_seconds = perf_counter() - start
    start = perf_counter()
    decisions = certify_pair(waves, case.source, ca, cb, config["audit_cutoffs"])
    audit_seconds = perf_counter() - start
    fd_truth = fd.predict(points)
    truth = case.truth(points) if case.exact else fd_truth
    matrix = design(waves, points)
    a, b = matrix @ ca, matrix @ cb
    d = b - a
    diff_squared = squared(weights, d)
    cross = float(weights @ ((truth - a) * d))
    truth_norm = squared(weights, truth)
    error_a = squared(weights, truth - a)
    error_b = squared(weights, truth - b)
    if case.exact:
        check_matrix = design(waves, check_points)
        check_a, check_b = check_matrix @ ca, check_matrix @ cb
        check_truth = case.truth(check_points)
        check_direction = check_b - check_a
        check_d2 = squared(check_weights, check_direction)
        check_cross = float(check_weights @ ((check_truth - check_a) * check_direction))
    for decision in decisions.values():
        alpha = decision["alpha"]
        projected = decision["alpha_projected"]
        gain = 2 * alpha * cross - alpha**2 * diff_squared
        projected_gain = 2 * projected * cross - projected**2 * diff_squared
        check_gain = 2 * alpha * check_cross - alpha**2 * check_d2 if case.exact else None
        guarded = a + alpha * d
        error_safeguard = squared(weights, truth - guarded)
        error_projected = squared(weights, truth - (a + projected * d))
        decision.update(
            measured_squared_gain=gain,
            projected_measured_squared_gain=projected_gain,
            secondary_analytic_squared_gain=check_gain,
            guarded_relative_l2=np.sqrt(error_safeguard / truth_norm).item(),
            projected_relative_l2=np.sqrt(error_projected / truth_norm).item(),
            guard_relative_l2_to_fd=relative(weights, guarded, fd_truth),
            endpoint_measured_squared_gain=error_a - error_b,
            floor_consistent_with_analytic=(
                bool(min(gain, check_gain) + config["analytic_gain_tolerance"] >= decision["gain_floor"])
                if case.exact else None),
        )
    return {
        "case": case.name, "seed": seed, "point_seed": config["point_seed_offset"] + seed,
        "evaluation_reference": "analytic" if case.exact else f"FD-{fd.intervals}",
        "train_points": 2**config["train_points_power"], "features": len(waves),
        "train_wall_seconds_both": train_seconds, "audit_wall_seconds_all_cutoffs": audit_seconds,
        "incumbent_relative_l2": np.sqrt(error_a / truth_norm).item(),
        "proposal_relative_l2": np.sqrt(error_b / truth_norm).item(),
        "incumbent_l2_to_fd": relative(weights, a, fd_truth),
        "proposal_l2_to_fd": relative(weights, b, fd_truth),
        "incumbent_analytic_quadrature_crosscheck": (
            relative(check_weights, check_a, check_truth) if case.exact else None),
        "waves": [[wave.kx, wave.ky, bool(wave.sine)] for wave in waves],
        "incumbent_hex": [float(c).hex() for c in ca],
        "proposal_hex": [float(c).hex() for c in cb],
        "decisions": decisions,
    }


def controlled_witnesses():
    # Orthogonal unit modes p=phi_11 and q=phi_21.
    mu, d_squared, tail_radius = 0.5, 2.0, 0.75
    optimistic = mu / d_squared
    outcomes = [2 * optimistic * (mu + sign * tail_radius) - optimistic**2 * d_squared
                for sign in (1, -1)]
    return {
        "same_low_information": {"projected_alpha": optimistic, "projected_true_gains": outcomes,
                                 "guarded_alpha": max(0, (mu - tail_radius) / d_squared)},
        "separate_intervals_overlap": {"baseline_squared_interval": [1, 5],
                                       "proposal_squared_interval": [0, 4],
                                       "paired_endpoint_floor": 1, "separate_endpoint_floor": -3},
    }


def summarize(rows, config):
    output = []
    for case in config["cases"]:
        subset = [row for row in rows if row["case"] == case]
        for cutoff in config["audit_cutoffs"]:
            paired = [row["decisions"][cutoff] for row in subset]
            output.append({
                "case": case, "cutoff": cutoff, "seeds": len(subset),
                "accepted": sum(item["alpha"] > 0 for item in paired),
                "analytic_violations": sum(item["floor_consistent_with_analytic"] is False for item in paired),
                "paired_endpoint_positive": sum(item["endpoint_gain_interval"][0] > 0 for item in paired),
                "separate_endpoint_positive": sum(item["separate_endpoint_gain_floor"] > 0 for item in paired),
                "proposal_worse_observed": sum(item["endpoint_measured_squared_gain"] < 0 for item in paired),
                "projected_step_worse_observed": sum(item["projected_measured_squared_gain"] < 0 for item in paired),
                "guarded_median_relative_l2": median([item["guarded_relative_l2"] for item in paired]),
                "projected_median_relative_l2": median([item["projected_relative_l2"] for item in paired]),
                "incumbent_median_relative_l2": median([row["incumbent_relative_l2"] for row in subset]),
                "proposal_median_relative_l2": median([row["proposal_relative_l2"] for row in subset]),
                "median_certified_floor": median([item["gain_floor"] for item in paired]),
                "median_observed_gain": median([item["measured_squared_gain"] for item in paired]),
            })
    return output


def environment():
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    try:
        pools = [{name: value for name, value in entry.items() if name != "filepath"}
                 for entry in threadpool_info()]
    except (AttributeError, OSError) as error:
        pools = {"inspection_unavailable": str(error), "thread_caps_requested": 1}
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": cpu, "logical_cpu_count": os.cpu_count(), "numpy": np.__version__,
        "scipy": scipy.__version__, "mpmath": mpmath.__version__, "interval_decimal_digits": mpmath.iv.dps,
        "threadpools": pools,
    }


def execute(config, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new or empty run directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cases = [case for case in problems() if case.name in config["cases"]]
    points, weights = quadrature(config["evaluation_gauss_order"])
    check_points, check_weights = quadrature(config["verification_gauss_order"])
    metadata = environment()
    fd, fields, direct = references(config, cases, points, weights)
    rows = []
    for case in cases:
        for seed in config["seeds"]:
            trial = run_trial(case, seed, config, points, weights, check_points, check_weights,
                              fields[case.name])
            rows.append(trial)
            decision = trial["decisions"][config["primary_cutoff"]]
            print(f'{case.name:12s} {seed:3d}  alpha={decision["alpha"]:.6f}  '
                  f'floor={decision["gain_floor"]:.4e}  '
                  f'audit={trial["audit_wall_seconds_all_cutoffs"]:.2f} s', flush=True)
    tables = {"reference": fd, "source_aware_spectral": direct, "aggregate": summarize(rows, config),
              "witnesses": controlled_witnesses(), "environment": metadata, "trials": rows,
              "protocol": config}
    (output / "results.json").write_text(json.dumps(tables, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(tables["aggregate"][0]))
        writer.writeheader()
        writer.writerows(tables["aggregate"])
    print(f"Recorded {len(rows)} trials.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "data" / "protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    options = parser.parse_args()
    execute(json.loads(options.config.read_text(encoding="utf-8")), options.output)
