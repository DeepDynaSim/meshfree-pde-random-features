"""Run the frozen one-factor sensitivity grid and an isolated API-level audit profile."""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import tracemalloc

# Import the common runner first to set numerical-thread requests before BLAS loads.
from run_revision import RULES, commit_json, dictionary, fit, quadrature, squared, spread

import mpmath
import numpy as np
import scipy

from joint import Correction, Space, progressive, set_precision
from pde import design
from problems import cases


ROOT = Path(__file__).resolve().parents[1]


def conditions(config):
    grid = config["sensitivity"]
    for width in grid["widths"]:
        yield "width", width, {
            **config, "width": width, "frequency_cap": grid["scaling_frequency_cap"]
        }
    for power in grid["point_powers"]:
        yield "points", 2**power, {**config, "point_power": power}
    for field in ("ridge", "strong_proposal_weight", "frequency_exponent", "training_cutoff",
                  "decimal_digits"):
        for level in grid[field]:
            yield field, level, {**config, field: level}


def dictionary_key(config, seed):
    return config["width"], config["frequency_cap"], config["frequency_exponent"], seed


def fit_key(case_name, wave_key, config):
    return (case_name, wave_key, config["point_power"], config["point_seed_offset"],
            config["training_cutoff"], config["ridge"], config["strong_proposal_weight"])


@lru_cache(maxsize=8)
def held_design(waves, order):
    points, weights = quadrature(order)
    return points, weights, design(waves, points)


def evaluate(case, waves, readouts, verdict, config):
    points, weights, matrix = held_design(waves, config["main_quadrature"])
    truth = case.truth(points)
    before, proposal, spectral = (matrix @ coeff for coeff in readouts)
    direction = proposal - before
    norm = squared(weights, truth)
    relative = lambda field: float(np.sqrt(squared(weights, field - truth) / norm))
    metrics = {"incumbent": relative(before), "proposal": relative(proposal),
               "spectral_loss": relative(spectral), "joint": None, "projected": None,
               "oracle_line": None}
    if verdict is None:
        return metrics
    check_points, check_weights, check_matrix = held_design(waves, config["check_quadrature"])
    vv, bb = (check_matrix @ coeff for coeff in readouts[:2])
    check_direction = bb - vv
    rho = float(weights @ (direction * (truth - before)))
    D = squared(weights, direction)
    rho_check = float(check_weights @ (check_direction * (case.truth(check_points) - vv)))
    D_check = squared(check_weights, check_direction)
    tol = config["absolute_check_tolerance"]
    oracle_alpha = min(1.0, max(0.0, rho / D)) if D > 0 else 0.0
    metrics.update(joint=relative(before + verdict["joint"]["alpha"] * direction),
                   projected=relative(before + verdict["projected_alpha"] * direction),
                   oracle_line=relative(before + oracle_alpha * direction))
    verdict["oracle_gain"] = float(2 * oracle_alpha * rho - oracle_alpha**2 * D)
    verdict["observed_projected_gain"] = float(
        2 * verdict["projected_alpha"] * rho - verdict["projected_alpha"]**2 * D
    )
    for name in RULES:
        step = verdict[name]
        alpha = step["alpha"]
        observed = float(2 * alpha * rho - alpha**2 * D)
        check_gain = 2 * alpha * rho_check - alpha**2 * D_check
        step["observed_gain"] = observed
        step["effectivity"] = (step["floor"] / observed
                               if alpha > 0 and observed > 0 else None)
        step["analytic_pass"] = bool(min(observed, check_gain) + tol >= step["floor"])
    return metrics


def precision_groups(config):
    schedule = defaultdict(list)
    for factor, level, current in conditions(config):
        schedule[current["decimal_digits"]].append((factor, level, current))
    return schedule


def run_grid(config):
    grid = config["sensitivity"]
    tests = [case for case in cases() if case.name in grid["cases"]]
    dictionary_cache, fit_cache = {}, {}
    results = []
    for precision, members in precision_groups(config).items():
        set_precision(precision)
        spaces = {}
        for factor, level, current in members:
            for seed in grid["seeds"]:
                wave_key = dictionary_key(current, seed)
                start = perf_counter()
                dictionary_reused = wave_key in dictionary_cache
                if not dictionary_reused:
                    dictionary_cache[wave_key] = dictionary(current, seed)
                waves = dictionary_cache[wave_key]
                dictionary_seconds = perf_counter() - start
                for index, case in enumerate(tests):
                    key = fit_key(case.name, wave_key, current)
                    reuse_fit = key in fit_cache
                    start = perf_counter()
                    if not reuse_fit:
                        fit_cache[key] = fit(case, waves, current, seed)
                    readouts, cond = fit_cache[key]
                    fit_seconds = perf_counter() - start
                    times = {"dictionary": dictionary_seconds if index == 0 else 0.0,
                             "fit": fit_seconds, "gram": None, "source": None,
                             "correction": None, "cut": None, "held_evaluation": None}
                    cache = {"dictionary": dictionary_reused or index > 0, "fit": reuse_fit,
                             "space": None, "source": None, "modes": None}
                    verdict = None
                    if len(waves) in grid["audit_widths"]:
                        operator_key = case.ax, case.ay, case.slope, case.reaction
                        space_key = wave_key, operator_key
                        start = perf_counter()
                        cache["space"] = space_key in spaces
                        if not cache["space"]:
                            spaces[space_key] = Space(waves, case)
                        space = spaces[space_key]
                        times["gram"] = perf_counter() - start
                        start = perf_counter()
                        cache["source"] = case.source in space.sources
                        space.source(case)
                        times["source"] = perf_counter() - start
                        start = perf_counter()
                        correction = Correction(space, case, *readouts[:2])
                        times["correction"] = perf_counter() - start
                        cutoff = current["primary_cut"]
                        cache["modes"] = len(space.modes) >= cutoff**2
                        readings, _ = progressive(correction, (cutoff,),
                                                  current["theta_denominator"],
                                                  current["relative_target"])
                        verdict = readings[cutoff]
                        times["cut"] = verdict["incremental_seconds"]
                    start = perf_counter()
                    relative = evaluate(case, waves, readouts, verdict, current)
                    times["held_evaluation"] = perf_counter() - start
                    results.append({
                        "factor": factor, "level": level, "case": case.name, "seed": seed,
                        "width": current["width"], "points": 2**current["point_power"],
                        "frequency_cap": current["frequency_cap"],
                        "frequency_exponent": current["frequency_exponent"],
                        "ridge": current["ridge"], "point_seed": current["point_seed_offset"] + seed,
                        "strong_proposal_weight": current["strong_proposal_weight"],
                        "training_cutoff": current["training_cutoff"], "decimal_digits": precision,
                        "condition": cond if isfinite(cond) else None, "relative": relative,
                        "seconds": times, "cached": cache, "audit_cutoff": current["primary_cut"]
                        if verdict is not None else None, "audit": verdict,
                    })
            print(f"Completed {factor}={level}: {len(results)} rows", flush=True)
    return results


def profiled_stages(case, waves, readouts, config, space=None):
    timings = {}
    start = perf_counter()
    if space is None:
        space = Space(waves, case)
    timings["gram"] = perf_counter() - start
    start = perf_counter()
    space.source(case)
    timings["source"] = perf_counter() - start
    start = perf_counter()
    correction = Correction(space, case, *readouts[:2])
    timings["correction"] = perf_counter() - start
    cutoff = config["primary_cut"]
    readings, _ = progressive(correction, (cutoff,), config["theta_denominator"],
                             config["relative_target"])
    verdict = readings[cutoff]
    timings["cut"] = verdict["incremental_seconds"]
    timings["total"] = sum(timings.values())
    return space, timings, verdict["joint"]


def profile(config):
    case = next(c for c in cases() if c.name == config["sensitivity"]["cases"][0])
    seed = config["sensitivity"]["seeds"][0]
    waves = dictionary(config, seed)
    readouts, _ = fit(case, waves, config, seed)
    raw = {"cold": [], "warm": []}
    for _ in range(3):
        set_precision(config["decimal_digits"])
        space, cold, first = profiled_stages(case, waves, readouts, config)
        _, warm, second = profiled_stages(case, waves, readouts, config, space=space)
        if first != second:
            raise ArithmeticError("Reusing a cache changed the profile decision")
        raw["cold"].append(cold)
        raw["warm"].append(warm)
    set_precision(config["decimal_digits"])
    allocations = {}
    space = None
    for state in ("cold", "warm"):
        tracemalloc.start()
        try:
            space, _, _ = profiled_stages(case, waves, readouts, config, space=space)
            current, peak = tracemalloc.get_traced_memory()
            allocations[state] = {"current_tracked_bytes": current, "peak_tracked_bytes": peak}
        finally:
            tracemalloc.stop()
    return {
        "case": case.name, "seed": seed, "width": len(waves), "cutoff": config["primary_cut"],
        "decimal_digits": config["decimal_digits"], "raw_seconds": raw,
        "median_seconds": {state: {stage: median(row[stage] for row in rows)
                                    for stage in rows[0]} for state, rows in raw.items()},
        "allocations": allocations,
        "timing_scope": "API-level single-cut audit on frozen readouts. Cold clears interval "
                        "caches before rebuilding Gram matrices and moments. Warm retains those "
                        "caches but rebuilds Correction. Timings exclude precision reset and "
                        "tracemalloc. Native allocations and retained warm caches are outside "
                        "the reported incremental tracemalloc peaks.",
    }


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["factor"], row["level"], row["case"])].append(row)
    result = []
    for (factor, level, case), group in grouped.items():
        audited = [r["audit"] for r in group if r["audit"] is not None]
        accepted = [v["joint"] for v in audited if v["joint"]["alpha"] > 0]
        result.append({
            "factor": factor, "level": level, "case": case, "n": len(group),
            "audited": len(audited), "accepted": len(accepted),
            "effectivity": spread([a["effectivity"] for a in accepted]),
            "analytic_violations": sum(not v[name]["analytic_pass"] for v in audited for name in RULES),
            "condition": spread([r["condition"] for r in group]),
            "relative": {metric: spread([r["relative"][metric] for r in group])
                         for metric in group[0]["relative"]},
            "seconds": {stage: spread([r["seconds"][stage] for r in group])
                        for stage in group[0]["seconds"]},
        })
    return result


def run(config, output, concurrent_lab):
    # Profile the anchor before the parameter sweep builds many dictionaries.
    anchor = profile(config)
    rows = run_grid(config)
    result = {"protocol": config, "configuration_sha256": sha256(
                  json.dumps(config, sort_keys=True).encode()).hexdigest(),
              "profile": anchor, "trials": rows, "summaries": summarize(rows),
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "mpmath": mpmath.__version__,
                              "platform": platform.platform(), "processor": platform.processor(),
                              "process_workers": 1, "requested_blas_threads": 1,
                              "simultaneous_main_study_requested": concurrent_lab},
              "interpretation": "One-factor descriptive settings on the separately listed seeds. "
                                "Fit, Gram, source and mode caches are explicitly labeled. "
                                "Widths above the declared audit cap have missing audit results."}
    output.parent.mkdir(parents=True, exist_ok=True)
    commit_json(output, result)
    print(f"Recorded {len(rows)} rows. Output is {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "data/protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/sensitivity.json")
    parser.add_argument("--concurrent-lab", action="store_true",
                        help="record that the timed local run shares the host with the main study")
    args = parser.parse_args()
    run(json.loads(args.config.read_text(encoding="utf-8")), args.output, args.concurrent_lab)
