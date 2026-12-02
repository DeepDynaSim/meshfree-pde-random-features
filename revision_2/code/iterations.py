"""Replay repeated certified updates while preserving exact dyadic readout coordinates."""

from hashlib import sha256
import json
from fractions import Fraction
from time import perf_counter

from run_revision import ROOT, dictionary, fit, commit_json, squared
from joint import Space, Correction, progressive
from pde import design
from problems import cases, controlled_tail_pair, controlled_tail_diagnostics
from benchmark import quadrature

import numpy as np
from scipy import linalg


def dyadic(array):
    return tuple(Fraction.from_float(float(x)) for x in array)


def encoded(array):
    return [[str(x.numerator), str(x.denominator)] for x in array]


def validate_interface(dictionary_id, expected_id, coefficient_count, expected_count):
    if dictionary_id != expected_id or coefficient_count != expected_count:
        raise ValueError("A fixed decoder cannot accept different features or coordinate counts.")


def solve_schedule(case, config, seed):
    waves = dictionary(config, seed)
    feature_json = json.dumps([[w.kx, w.ky, w.sine] for w in waves], separators=(",", ":")).encode()
    signature = sha256(feature_json).hexdigest()
    readouts, _ = fit(case, waves, config, seed)
    start = perf_counter()
    space = Space(waves, case)
    space.source(case)
    preparation = perf_counter() - start
    a, b, spectral = readouts
    proposals = [("mixed_objective", b), ("mixed_extrapolation", 2 * b - a),
                 ("spectral_point_loss", spectral)]
    if case.is_diagonal:
        for k in (4, 8, 12):
            g, _ = space.spectral_source(case, k)
            coefficients = linalg.lstsq(space.mass_matrix(), g, lapack_driver="gelsd")[0]
            proposals.append((f"source_same_space_{k}", coefficients))
    else:
        proposals.extend([("average_candidate", (b + spectral) / 2),
                          ("quarter_spectral", (3 * b + spectral) / 4),
                          ("repeat_mixed", b)])

    points, weights = quadrature(config["check_quadrature"])
    matrix = design(waves, points)
    truth = case.truth(points)
    current = dyadic(a)
    error = squared(weights, truth - matrix @ np.array([float(c) for c in current]))
    log = []
    for label, candidate in proposals:
        target = dyadic(candidate)
        validate_interface(signature, signature, len(target), len(waves))
        begin = perf_counter()
        study = Correction(space, case, current, target)
        _, decision = progressive(study, config["cuts"], config["theta_denominator"],
                                  config["relative_target"])
        audit = perf_counter() - begin
        alpha = Fraction.from_float(decision["alpha"])
        new = tuple(v + alpha * (b - v) for v, b in zip(current, target))
        after = squared(weights, truth - matrix @ np.array([float(c) for c in new]))
        assert error + config["absolute_check_tolerance"] >= after + decision["floor"]
        assert new == current if alpha == 0 else decision["floor"] > 0
        log.append({"candidate": label, **decision, "before": error, "after": after,
                    "audit_seconds_after_setup": audit, "target_dyadic": encoded(target),
                    "result_dyadic": encoded(new)})
        current, error = new, after

    alternatives = {"wrong_width_rejected": False, "wrong_dictionary_rejected": False}
    for key, offered, width in (("wrong_width_rejected", signature, len(waves) + 1),
                                ("wrong_dictionary_rejected", "other", len(waves))):
        try:
            validate_interface(offered, signature, width, len(waves))
        except ValueError:
            alternatives[key] = True
    assert all(alternatives.values())
    return {"case": case.name, "seed": seed, "feature_signature": signature,
            "dictionary": json.loads(feature_json), "prepared_seconds": preparation,
            "initial_dyadic": encoded(dyadic(a)), "steps": log, "fixed_decoder": alternatives}


def controlled(config):
    case, waves, a, b = controlled_tail_pair()
    correction = Correction(Space(waves, case), case, a, b)
    results, adaptive = progressive(correction, config["cuts"], config["theta_denominator"],
                                    config["relative_target"], complete=True)
    independent = controlled_tail_diagnostics()
    assert all(r["joint"]["alpha"] == 0 for r in results.values())
    return {"independent_analytic": independent, "interval_cuts": results, "adaptive": adaptive}


if __name__ == "__main__":
    protocol = json.loads((ROOT / "data/protocol.json").read_text(encoding="utf-8"))
    data = [solve_schedule(p, protocol, protocol["seeds"][0])
            for p in cases() if p.name in ("smooth", "localized", "mixed_sign", "variable")]
    report = {"repeated": data, "controlled": controlled(protocol)}
    commit_json(ROOT / "results" / "iterations.json", report)
    print("Verified", sum(len(x["steps"]) for x in data), "repeated decisions and a fixed-feature witness.")
