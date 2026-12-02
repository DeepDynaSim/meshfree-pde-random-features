"""Verify or regenerate a scientific study in a fresh local run directory."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
ARITHMETIC = "revision_3/code/verify_arithmetic.py"
DUCT_REFERENCE = "revision_3/code/lshape_reference.py"
DUCT_CERTIFICATE = "revision_3/results/lshape_certificate.json"


def check_archive():
    entries = []
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Missing or invalid archive path: {name}")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        entries.append(Path(name))
    if len(entries) != len(set(entries)):
        raise ValueError("Duplicate archive path")
    print(f"Verified {len(entries)} archived files.", flush=True)
    return entries


def make_run(entries, mode):
    runs = ROOT / "reproduced"
    runs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{mode}-", dir=runs))
    for path in entries:
        if path.parts[0] in ("code", "data", "revision_2", "revision_3") and "figures" not in path.parts:
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
    (work / "checks").mkdir()
    return work


def run_plan(work, mode, workers):
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    # Scientific scripts use assertions for comparisons with archived evidence.
    env.pop("PYTHONOPTIMIZE", None)

    def run(script, *args, stdout=None):
        command = [sys.executable, "-B", script, *args]
        print("Running", " ".join(command[2:]), flush=True)
        subprocess.run(command, cwd=work, env=env, stdout=stdout, check=True)

    if mode == "quick":
        run("revision_2/code/verify_study.py")
        run(ARITHMETIC, "--max-seeds", "1", "--output", "checks/arithmetic_one_seed.json")
        run(ARITHMETIC, "--probe-only", "--output", "checks/arithmetic_probes.json")
        run(DUCT_REFERENCE, "--check-certificate", DUCT_CERTIFICATE)
    elif mode == "arithmetic":
        run(ARITHMETIC, "--output", "checks/arithmetic_full.json")
        run(ARITHMETIC, "--probe-only", "--output", "checks/arithmetic_probes.json")
    elif mode == "square":
        run("revision_2/code/run_revision.py", "--workers", str(workers), "--output", "square_run")
    elif mode == "extensions":
        with (work / "checks/reference_grids.json").open("wb") as out:
            run("revision_2/code/problems.py", stdout=out)
        run("revision_2/code/sensitivity.py")
        run("revision_2/code/iterations.py")
        run("revision_2/code/channel.py")
        run("revision_3/code/support_diagnostics.py")
        run("revision_3/code/variable_adjoint.py", "--workers", str(workers))
        run(DUCT_REFERENCE)
        run("revision_3/code/lshape_certificate.py")
        run("revision_3/code/lshape_certificate.py", "--extension", "revision_3/data/lshape_extension.json")
        run(DUCT_REFERENCE, "--check-certificate", DUCT_CERTIFICATE)
        run("revision_3/code/lshape_compare.py")
    elif mode == "figures":
        run("revision_2/code/plots.py")
        run("revision_3/code/lshape_compare.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("integrity", "quick", "arithmetic", "square", "extensions", "figures"))
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("--workers must be positive")
    entries = check_archive()
    if options.mode != "integrity":
        work = make_run(entries, options.mode)
        print(f"Working directory: {work}", flush=True)
        run_plan(work, options.mode, options.workers)
        print(f"Completed {options.mode}: {work}", flush=True)


if __name__ == "__main__":
    main()
