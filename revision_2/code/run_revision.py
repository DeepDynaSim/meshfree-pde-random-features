"""Execute and checkpoint the frozen major-revision study."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

for environment_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[environment_key] = "1"

import mpmath
import numpy as np
import scipy
from scipy import linalg
from scipy.stats import qmc

from joint import Correction, Space, progressive, set_precision
from benchmark import quadrature
from pde import WALL, Wave, design, evaluate, mode_indices, mode_values
from problems import cases, solve_reference


ROOT = Path(__file__).resolve().parents[1]
RULES = ("approx", "one", "lens", "joint", "separate")
METRICS = ("incumbent", "proposal", "spectral_loss", "projected", "oracle_line",
           "same_space", "source_same_space", "direct_sine", "joint", "adaptive")


def dictionary(config, seed):
    k = config["frequency_cap"]
    pool = [(i, j, sine) for i in range(k + 1) for j in range(-k, k + 1)
            if i > 0 or j > 0 for sine in (False, True)]
    masses = np.array([(1 + np.hypot(i, j))**config["frequency_exponent"] for i, j, _ in pool])
    rng = np.random.default_rng(seed)
    draw = rng.choice(len(pool), config["width"] - 1, replace=False, p=masses / masses.sum())
    return (Wave(0, 0, px=WALL, py=WALL),
            *(Wave(*pool[i], px=WALL, py=WALL) for i in draw))


def fit(case, waves, config, seed):
    points = qmc.Sobol(d=2, scramble=True, seed=config["point_seed_offset"] + seed).random_base2(
        config["point_power"])
    images = [case.apply((wave,)) for wave in waves]
    h = np.column_stack([evaluate(group, points) for group in images])
    f = case.forcing(points)
    modes = mode_indices(config["training_cutoff"])
    values = np.array([np.pi**2 * float(case.eigenfactor(i, j)) + float(case.reaction)
                       for i, j in modes])
    tests = mode_values(points, modes) * (values[0] / values)
    moments = tests.T @ h / len(f)
    forcing_moments = tests.T @ f / len(f)
    scales = [1, config["strong_proposal_weight"], 0.0]
    ridge = np.sqrt(config["ridge"]) * np.eye(len(waves))
    zeros = np.zeros(len(waves))
    readouts = []
    for index, strength in enumerate(scales):
        weight = np.sqrt(strength / len(f))
        blocks = [ridge]
        targets = [zeros]
        if strength:
            blocks.append(weight * h)
            targets.append(weight * f)
        if index:
            blocks.append(moments)
            targets.append(forcing_moments)
        coef = linalg.lstsq(np.vstack(blocks), np.concatenate(targets),
                            lapack_driver="gelsd")[0]
        readouts.append(coef)
    singular = linalg.svdvals(h)
    return readouts, float(singular[0] / singular[-1])


def squared(weights, values):
    return float(weights @ (values**2))


def evaluate_trial(case, waves, readouts, space, readings, adaptive, config, target_fd):
    points, weights = quadrature(config["main_quadrature"])
    values = design(waves, points)
    true = case.truth(points) if case.exact else target_fd
    v, b, loss = (values @ coeff for coeff in readouts)
    d = b - v
    norm = squared(weights, true)
    error = squared(weights, true - v)
    D = squared(weights, d)
    rho = float(weights @ ((true - v) * d))
    oracle_alpha = min(1.0, max(0.0, rho / D)) if D else 0.0
    gain = lambda a: float(2 * a * rho - a * a * D)
    relative = lambda field: float(np.sqrt(squared(weights, field - true) / norm))
    weighted = np.sqrt(weights)
    oracle = linalg.lstsq(weighted[:, None] * values, weighted * true,
                           lapack_driver="gelsd")[0] if case.exact else None
    primary = readings[config["primary_cut"]]
    reported = {"incumbent": relative(v), "proposal": relative(b), "spectral_loss": relative(loss),
                "projected": relative(v + primary["projected_alpha"] * d),
                "oracle_line": relative(v + oracle_alpha * d) if case.exact else None,
                "same_space": relative(values @ oracle) if oracle is not None else None,
                "source_same_space": None, "direct_sine": None,
                "joint": relative(v + primary["joint"]["alpha"] * d),
                "adaptive": relative(v + adaptive["alpha"] * d)}
    if case.is_diagonal:
        g, forcing_modes = space.spectral_source(case, config["primary_cut"])
        source_coef = linalg.lstsq(space.mass_matrix(), g, lapack_driver="gelsd")[0]
        reported["source_same_space"] = relative(values @ source_coef)
        reported["direct_sine"] = relative(mode_values(points, mode_indices(config["primary_cut"]))
                                           @ forcing_modes)
    if case.exact:
        extra, extra_w = quadrature(config["check_quadrature"])
        extra_matrix = design(waves, extra)
        vv, bb = (extra_matrix @ coeff for coeff in readouts[:2])
        delta = bb - vv
        alt_rho = float(extra_w @ ((case.truth(extra) - vv) * delta))
        alt_D = squared(extra_w, delta)
    for verdict in readings.values():
        verdict["observed_projected_gain"] = gain(verdict["projected_alpha"])
        verdict["observed_endpoint_gain"] = gain(1.0)
        verdict["oracle_gain"] = gain(oracle_alpha) if case.exact else None
        for name in RULES:
            step = verdict[name]
            alpha = step["alpha"]
            actual = gain(alpha)
            step["observed_gain"] = actual
            step["effectivity"] = (step["floor"] / actual
                                   if case.exact and actual > 0 and step["floor"] > 0 else None)
            step["analytic_pass"] = (min(actual, 2 * alpha * alt_rho - alpha**2 * alt_D)
                                     + config["absolute_check_tolerance"] >= step["floor"]
                                     if case.exact else None)
    adaptive["observed_gain"] = gain(adaptive["alpha"])
    adaptive["seconds_after_base"] = sum(v["incremental_seconds"] for K, v in readings.items()
                                         if K <= adaptive["stop_cutoff"])
    return reported, error, oracle_alpha


def seed_run(config, seed, targets):
    set_precision(config["decimal_digits"])
    waves = dictionary(config, seed)
    setups = {}
    rows = []
    for case in cases():
        if case.name not in config["cases"]:
            continue
        start = perf_counter()
        readouts, cond = fit(case, waves, config, seed)
        fitting = perf_counter() - start
        key = case.ax, case.ay, case.slope, case.reaction
        start = perf_counter()
        if key not in setups:
            setups[key] = Space(waves, case)
        space = setups[key]
        gram_seconds = perf_counter() - start
        start = perf_counter()
        space.source(case)
        source_seconds = perf_counter() - start
        start = perf_counter()
        correction = Correction(space, case, *readouts[:2])
        base = perf_counter() - start
        readings, adaptive = progressive(correction, config["cuts"], config["theta_denominator"],
                                         config["relative_target"], complete=True)
        metric, initial, oracle_alpha = evaluate_trial(case, waves, readouts, space, readings,
                                                       adaptive, config, targets[case.name])
        rows.append({"case": case.name, "seed": seed, "point_seed": seed + config["point_seed_offset"],
                     "analytic": bool(case.exact), "reference": "exact" if case.exact else "FD-512",
                     "dictionary": [[w.kx, w.ky, w.sine] for w in waves],
                     "readouts_hex": [[float(v).hex() for v in vec] for vec in readouts],
                     "condition": cond, "fit_seconds": fitting, "gram_seconds": gram_seconds,
                     "source_preprocess_seconds": source_seconds, "base_seconds": base,
                     "error_before_squared": initial, "oracle_alpha": oracle_alpha,
                     "relative": metric, "adaptive": adaptive, "cuts": readings})
    return rows


def references(config):
    points, weights = quadrature(config["main_quadrature"])
    summary = []
    targets = {}
    for p in cases():
        grid = config["reference_intervals"] if p.is_diagonal else config["variable_reference_intervals"]
        predictions = []
        for n in grid:
            fd = solve_reference(p, n)
            prediction = fd.predict(points)
            record = {"intervals": n, "nodes": fd.interior_points, "seconds": fd.wall_seconds,
                      "defect": fd.relative_stencil_defect, "exact_error": None, "change": None}
            if p.exact:
                truth = p.truth(points)
                record["exact_error"] = float(np.sqrt(squared(weights, prediction - truth)
                                                      / squared(weights, truth)))
            if predictions:
                record["change"] = float(np.sqrt(squared(weights, prediction - predictions[-1])
                                                  / squared(weights, prediction)))
            predictions.append(prediction)
            summary.append({"case": p.name, **record})
        targets[p.name] = predictions[-1] if not p.exact else None
    return summary, targets


def spread(values):
    present = [v for v in values if v is not None]
    if not present:
        return None
    numbers = np.asarray(present)
    return {"n": len(numbers), "min": float(min(numbers)), "max": float(max(numbers)),
            "q1": float(np.quantile(numbers, .25)), "q3": float(np.quantile(numbers, .75)),
            "median": float(np.median(numbers))}


def summarize(rows, config):
    rng = np.random.default_rng(config["bootstrap_seed"])
    result = {}
    tol = config["absolute_check_tolerance"]
    for case in config["cases"]:
        subset = [row for row in rows if row["case"] == case]
        reductions = np.array([r["relative"]["incumbent"] - r["relative"]["joint"] for r in subset])
        samples = rng.choice(reductions, size=(config["bootstrap_draws"], len(subset)), replace=True)
        entry = {"n": len(subset), "relative": {m: spread([r["relative"][m] for r in subset])
                                              for m in METRICS},
                 "paired_reduction": spread(reductions), "paired_bootstrap_95": [
                     float(v) for v in np.quantile(np.median(samples, axis=1), [.025, .975])],
                 "adaptive_stop_histogram": {k: sum(r["adaptive"]["stop_cutoff"] == k for r in subset)
                                             for k in config["cuts"]}, "by_cut": {}}
        for k in config["cuts"]:
            trials = [r["cuts"][k] for r in subset]
            term = {"projected_harm": sum(d["observed_projected_gain"] < -tol for d in trials),
                    "full_harm": sum(d["observed_endpoint_gain"] < -tol for d in trials),
                    "incremental_seconds": spread([d["incremental_seconds"] for d in trials]),
                    "tests": {}}
            for key in RULES:
                accepted = [d[key] for d in trials if d[key]["alpha"] > 0]
                eligible = [d for d in trials if d["oracle_gain"] is not None and d["oracle_gain"] > tol]
                term["tests"][key] = {
                    "accepted": len(accepted), "full_certified": sum(
                        d["endpoint"].get(key, 0) > 0 for d in trials) if key != "approx" else None,
                    "analytic_violations": sum(d[key]["analytic_pass"] is False for d in trials),
                    "oracle_eligible": len(eligible) if subset[0]["analytic"] else None,
                    "oracle_positive_abstentions": sum(d[key]["alpha"] == 0 for d in eligible)
                    if subset[0]["analytic"] else None,
                    "effectivity": spread([a["effectivity"] for a in accepted]),
                    "certified_gain": spread([d[key]["floor"] for d in trials]),
                    "observed_gain": spread([d[key]["observed_gain"] for d in trials])}
            entry["by_cut"][k] = term
        result[case] = entry
    return result


def commit_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def run(config, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    partial = output / "batches"
    partial.mkdir(exist_ok=True)
    identity = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summary, targets = references(config)
    commit_json(output / "reference_grids.json", summary)
    archived = {}
    pending = []
    for seed in config["seeds"]:
        path = partial / f"{seed}.json"
        if path.exists():
            cache = json.loads(path.read_text(encoding="utf-8"))
            if cache["configuration"] != identity:
                raise ValueError(f"Checkpoint configuration mismatch: {path}")
            archived[seed] = cache["rows"]
        else:
            pending.append(seed)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(seed_run, config, seed, targets): seed for seed in pending}
        for task in as_completed(active):
            seed = active[task]
            rows = task.result()
            commit_json(partial / f"{seed}.json", {"configuration": identity, "rows": rows})
            archived[seed] = rows
            print(f"Completed seed {seed}: {len(archived)}/{len(config['seeds'])}", flush=True)
    rows = [row for seed in config["seeds"] for row in archived[seed]]
    for row in rows:
        row["cuts"] = {int(k): v for k, v in row["cuts"].items()}
    output_data = {"protocol": config, "configuration_sha256": identity, "references": summary,
                   "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                   "processor": platform.processor(), "numpy": np.__version__,
                                   "scipy": scipy.__version__, "mpmath": mpmath.__version__,
                                   "process_workers": workers, "requested_blas_threads": 1},
                   "cases": summarize(rows, config), "trials": rows}
    commit_json(output / "study.json", output_data)
    with (output / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["case", "seed", "cut", "rule", "alpha", "alpha_hex", "floor", "observed_gain",
                  "effectivity", "analytic_pass", "endpoint_floor", "projected_gain",
                  "oracle_gain", "conditioning", "adaptive_stop", "relative_incumbent",
                  "relative_joint_primary"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for k, verdict in row["cuts"].items():
                for rule in RULES:
                    writer.writerow({"case": row["case"], "seed": row["seed"], "cut": k,
                                     "rule": rule, **verdict[rule],
                                     "endpoint_floor": verdict["endpoint"].get(rule),
                                     "projected_gain": verdict["observed_projected_gain"],
                                     "oracle_gain": verdict["oracle_gain"],
                                     "conditioning": row["condition"],
                                     "adaptive_stop": row["adaptive"]["stop_cutoff"],
                                     "relative_incumbent": row["relative"]["incumbent"],
                                     "relative_joint_primary": row["relative"]["joint"]})
    print(f"Recorded {len(rows)} seed-case trials.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "data/protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text(encoding="utf-8"))
    run(protocol, args.output, args.workers or protocol["workers"])
