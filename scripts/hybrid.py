#!/usr/bin/env python3
"""Keep a validated Rust incumbent while optional CP-SAT search improves/proves it."""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))


def score(schedule, objective):
    if objective == "makespan":
        return (schedule["makespan"],)
    return (schedule["weighted_tardiness"], schedule["makespan"])


def checked(command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result


def hybrid(problem_path, binary, heuristic_seconds=0.25, exact_seconds=5, workers=4, seed=1, objective="makespan", heuristic_evaluations=1_000_000_000):
    from oracle import run as exact_solve
    started = time.perf_counter()
    problem = json.loads(problem_path.read_text())
    if not all(math.isfinite(n) and n > 0 for n in (heuristic_seconds, exact_seconds)):
        raise ValueError("budgets must be positive finite seconds")
    if workers < 1 or heuristic_evaluations < 1:
        raise ValueError("workers and evaluation budget must be positive")
    checked([str(binary), "validate", str(problem_path)])
    with tempfile.TemporaryDirectory(prefix="scheduling-hybrid-") as temporary:
        incumbent_path = Path(temporary) / "incumbent.json"
        cli_objective = "makespan" if objective == "makespan" else "weighted-tardiness"
        incumbent = None
        rust_error = None
        try:
            checked([str(binary), "solve", str(problem_path), "--time-limit-ms", str(max(1, round(heuristic_seconds*1000))), "--evaluations", str(heuristic_evaluations), "--threads", str(workers), "--seed", str(seed), "--objective", cli_objective, "-o", str(incumbent_path)])
            incumbent = json.loads(incumbent_path.read_text())
            checked([str(binary), "check", str(problem_path), str(incumbent_path)])
        except Exception as error:
            rust_error = f"{type(error).__name__}: {error}"
            incumbent = None
        first_complete = time.perf_counter() - started if incumbent else None
        candidate = None
        if incumbent and incumbent["status"] == "OPTIMAL":
            exact = {"status": "SKIPPED", "reason": "incumbent_optimal"}
        else:
            try:
                exact = exact_solve(problem, exact_seconds, workers, seed, objective, incumbent)
                candidate = exact.get("schedule")
                if candidate is not None:
                    candidate_path = Path(temporary) / "exact.json"
                    candidate_path.write_text(json.dumps(exact))
                    checked([str(binary), "check", str(problem_path), str(candidate_path)])
            except Exception as error:
                exact = {"status": "ERROR", "error": f"{type(error).__name__}: {error}"}
                candidate = None
        use_exact = candidate is not None and (incumbent is None or score(candidate, objective) <= score(incumbent["schedule"], objective))
        schedule = candidate if use_exact else incumbent["schedule"] if incumbent else None
        optimal = bool(use_exact and exact["lex_optimal"]) or bool(incumbent and incumbent["status"] == "OPTIMAL")
        if schedule is not None and first_complete is None:
            first_complete = time.perf_counter() - started
        status = "OPTIMAL" if optimal else "FEASIBLE" if schedule else "INFEASIBLE" if exact.get("status") == "INFEASIBLE" else "UNKNOWN"
        return {
            "engine": "rust-cp-sat-hybrid", "objective": objective,
            "status": status, "schedule": schedule,
            "first_complete_seconds": first_complete, "elapsed_seconds": time.perf_counter()-started,
            "selected_stage": "cp-sat" if use_exact else "rust" if incumbent else None, "valid": schedule is not None,
            "budgets": {"heuristic_seconds": heuristic_seconds, "exact_search_seconds": exact_seconds},
            "rust": {key: value for key, value in incumbent.items() if key not in ("schedule", "genome")} if incumbent else {"status": "ERROR", "error": rust_error},
            "cp_sat": {key: value for key, value in exact.items() if key != "schedule"},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/scheduling-solver")
    parser.add_argument("--heuristic-seconds", type=float, default=0.25)
    parser.add_argument("--heuristic-evaluations", type=int, default=1_000_000_000)
    parser.add_argument("--exact-seconds", type=float, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--objective", choices=["makespan", "tardiness"], default="makespan")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = hybrid(args.problem.resolve(), args.binary.resolve(), args.heuristic_seconds, args.exact_seconds, args.workers, args.seed, args.objective, args.heuristic_evaluations)
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
