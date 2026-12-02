"""Check archived trial contracts and a closed-form prescribed-load reference tail."""

import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np
from mpmath import iv

from joint import upper, set_precision
from run_revision import ROOT, RULES, commit_json


def prescribed_tail(cutoff=128):
    """Analytic sine coefficient formula, independent of the production wave algebra."""
    set_precision(42)

    def sine_integral(n):
        return iv.mpf(0) if n == 0 or n % 2 == 0 else 2 / (iv.pi * n)

    def moment(n, k):
        return (sine_integral(n + k) + sine_integral(n - k)) / 2

    row = [(moment(i, 0), moment(i, 6), moment(i, 4)) for i in range(1, cutoff + 1)]
    low_forcing = iv.mpf(0)
    low_solution = iv.mpf(0)
    for i, (base_i, cos_i, _) in enumerate(row, 1):
        for j, (base_j, _, cos_j) in enumerate(row, 1):
            coefficient = 2 * (base_i * base_j + (iv.mpf(7) / 10) * cos_i * cos_j)
            low_forcing += coefficient**2
            low_solution += (coefficient / (iv.pi**2 * (i*i + j*j)))**2
    total_forcing = iv.mpf(449) / 400
    tail_squared = total_forcing - low_forcing
    floor = iv.sqrt(low_solution).a
    tail = iv.sqrt(tail_squared).b / (iv.pi**2 * ((cutoff + 1)**2 + 1)).a
    return {"cutoff": cutoff, "continuum_absolute_l2_tail_upper": upper(tail),
            "continuum_relative_l2_tail_upper": upper(tail / floor),
            "method": "Exact trigonometric moments, outward interval pi, Parseval tail."}


def run():
    result = ROOT / "results/study.json"
    archive = json.loads(result.read_text(encoding="utf-8"))
    config = json.loads((ROOT / "data/protocol.json").read_text(encoding="utf-8"))
    assert archive["protocol"] == config
    trials = archive["trials"]
    assert {(trial["case"], trial["seed"]) for trial in trials} == {
        (case, seed) for case in config["cases"] for seed in config["seeds"]}
    checks = violations = path_checks = 0
    for trial in trials:
        coefficients = [[float.fromhex(x) for x in vec] for vec in trial["readouts_hex"]]
        assert all(len(x) == config["width"] and all(isfinite(v) for v in x)
                   for x in coefficients)
        assert len(trial["dictionary"]) == config["width"]
        assert len(trial["cuts"]) == len(config["cuts"])
        chosen = trial["adaptive"]
        best = {"floor": 0.0, "alpha": 0.0}
        for k, d in trial["cuts"].items():
            assert d["endpoint"]["joint"] >= d["endpoint"]["separate"]
            assert d["endpoint"]["joint"] >= d["endpoint"]["one"] - 1e-13
            for method in RULES:
                step = d[method]
                assert 0 <= step["alpha"] <= 1 and step["alpha"] == float.fromhex(step["alpha_hex"])
                assert (step["alpha"] > 0) == (step["floor"] > 0)
                if trial["analytic"]:
                    checks += 1
                    violations += int(not step["analytic_pass"])
                else:
                    assert step["analytic_pass"] is None
            if int(k) <= chosen["stop_cutoff"]:
                if d["joint"]["floor"] > best["floor"]:
                    best = d["joint"]
                target = upper(iv.mpf(config["relative_target"]) * iv.mpf(d["direction_sq"][1]))
                if int(k) < chosen["stop_cutoff"]:
                    assert best["floor"] == 0 or best["floor"] < target
                elif chosen["threshold_reached"]:
                    assert best["floor"] >= target
            path_checks += 1
        assert best["alpha"] == chosen["alpha"] and best["floor"] == chosen["floor"]
    assert violations == 0
    with (ROOT / "results/trials.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = sum(1 for _ in csv.DictReader(stream))
    assert csv_rows == len(trials) * len(config["cuts"]) * len(RULES)
    result = {"study_sha256": sha256(result.read_bytes()).hexdigest(), "trials": len(trials),
              "matched_information_checks": path_checks, "analytic_method_checks": checks,
              "analytic_violations": violations, "csv_rows": csv_rows,
              "prescribed_load_reference": prescribed_tail()}
    commit_json(ROOT / "results/study_validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
