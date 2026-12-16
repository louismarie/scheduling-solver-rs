#!/usr/bin/env python3
"""Measure seeded neighborhood search quality against the same Rust incumbent."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

from benchmark import synthetic_problem
from solve import check_schedule, load_json, solve


def rust_control(core, problem_path, seed_path, output_path, seed, reference_ns, evaluations):
    requested_ms = max(1, (reference_ns + 999_999) // 1_000_000)
    command = [str(core), "solve", str(problem_path), "--seed", str(seed),
               "--evaluations", str(evaluations), "--time-limit-ms", str(requested_ms),
               "--initial-schedule", str(seed_path), "--output", str(output_path)]
    start = time.perf_counter_ns()
    subprocess.run(command, check=True)
    elapsed = time.perf_counter_ns() - start
    result = load_json(output_path)
    subprocess.run([str(core), "check", str(problem_path), str(output_path)], check=True, capture_output=True)
    return {"requested_time_limit_ms": requested_ms, "reference_search_end_to_end_ns": reference_ns,
            "observed_process_wall_ns": elapsed, "command": command, "result": result,
            "timing_note": "Rust uses a cooperative time limit; observed wall time can exceed the requested budget."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path)
    parser.add_argument("--seed-directory", type=Path,
                        help="Reuse NAME-rust-seed.json files; core is optional when seeds already exist")
    parser.add_argument("--problems", type=Path, nargs="*")
    parser.add_argument("--operations", type=int, nargs="+", default=[100, 400, 1000, 2000])
    parser.add_argument("--backends", nargs="+", default=["cpu-native", "metal"])
    parser.add_argument("--seed-ms", type=int, default=1000)
    parser.add_argument("--seed-evaluations", type=int, default=1000000)
    parser.add_argument("--control-evaluations", type=int, default=1_000_000_000,
                        help="Evaluation safety cap for matched-time Rust continuations")
    parser.add_argument("--skip-rust-controls", action="store_true",
                        help="Measure fixed candidate work only; do not compare against continuing Rust")
    parser.add_argument("--population", type=int, default=1024)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.core is None and args.seed_directory is None:
        parser.error("--core or --seed-directory is required")
    directory = args.output.parent / f"{args.output.stem}-cases"
    directory.mkdir(parents=True, exist_ok=True)
    cases = []
    if args.problems:
        cases = [(path.stem, path, load_json(path)) for path in args.problems]
    else:
        for n in args.operations:
            problem = synthetic_problem(n, seed=args.seed)
            path = directory / f"synthetic-{n}.json"
            path.write_text(json.dumps(problem, indent=2) + "\n")
            cases.append((f"synthetic-{n}", path, problem))
    report = {"platform": platform.platform(), "seed": args.seed,
              "methodology": {
                  "fixed_work_comparison": "Native CPU and GPU use identical saved seed schedules, random seeds, populations and generation counts.",
                  "rust_continuation_control": "Each GPU wall-time budget is also given to Rust with the same initial schedule; compare final makespans.",
                  "seed_reproducibility": "Saved seed bytes fix the candidate comparison. Newly generated time-limited Rust seeds can vary between runs.",
                  "time_limit_reproducibility": "Wall-time-limited Rust controls can vary between runs and may finish early at a proved lower bound."},
              "cases": []}
    for name, path, problem in cases:
        seed_path = (args.seed_directory or directory) / f"{name}-rust-seed.json"
        rust_elapsed = None
        if args.seed_directory is None:
            start = time.perf_counter_ns()
            subprocess.run([str(args.core), "solve", str(path), "--seed", str(args.seed),
                            "--evaluations", str(args.seed_evaluations), "--time-limit-ms", str(args.seed_ms),
                            "--output", str(seed_path)], check=True)
            rust_elapsed = time.perf_counter_ns() - start
        seed = load_json(seed_path)
        seed_bytes = seed_path.read_bytes()
        snapshot_path = directory / f"{name}-input-seed.json"
        snapshot_path.write_bytes(seed_bytes)
        problem_snapshot_path = directory / f"{name}-input-problem.json"
        problem_bytes = (json.dumps(problem, sort_keys=True, separators=(",", ":")) + "\n").encode()
        problem_snapshot_path.write_bytes(problem_bytes)
        check_schedule(problem, seed["schedule"])
        if args.core is not None:
            subprocess.run([str(args.core), "check", str(path), str(seed_path)], check=True, capture_output=True)
        case = {"name": name, "operations": len(problem["operations"]), "problem": str(path),
                "rust_seed": seed, "rust_seed_end_to_end_ns": rust_elapsed,
                "seed_snapshot": {"source_path": str(seed_path), "path": str(snapshot_path),
                                  "sha256": hashlib.sha256(seed_bytes).hexdigest(),
                                  "mode": "saved" if args.seed_directory is not None else "generated_time_limited",
                                  "new_generation_is_deterministic": False if args.seed_directory is None else None,
                                  "fixed_snapshot_candidate_search_is_deterministic": True,
                                  "generation_requested_time_limit_ms": args.seed_ms if args.seed_directory is None else None},
                "problem_snapshot": {"path": str(problem_snapshot_path), "sha256": hashlib.sha256(problem_bytes).hexdigest()},
                "independent_rust_validation": args.core is not None, "searches": [],
                "matched_wall_time_controls": []}
        for backend in args.backends:
            result = solve(problem, backend, args.population, args.generations, args.seed, initial_schedule=seed)
            result_path = directory / f"{name}-{backend}.json"
            result_path.write_text(json.dumps(result, indent=2) + "\n")
            if args.core is not None:
                subprocess.run([str(args.core), "check", str(path), str(result_path)], check=True, capture_output=True)
            before = seed["schedule"]["makespan"]
            after = result["schedule"]["makespan"]
            if after > before:
                raise AssertionError("Hybrid search worsened the Rust seed")
            case["searches"].append(result)
            control = None
            if backend in ("metal", "cuda") and args.core is not None and not args.skip_rust_controls:
                control_path = directory / f"{name}-rust-control-for-{backend}.json"
                control = rust_control(args.core, problem_snapshot_path, snapshot_path, control_path,
                                       args.seed, result["metrics"]["end_to_end_ns"], args.control_evaluations)
                control["reference_backend"] = backend
                control["reference_makespan"] = after
                control["gpu_minus_rust_makespan"] = after - control["result"]["schedule"]["makespan"]
                case["matched_wall_time_controls"].append(control)
            print(json.dumps({"case": name, "backend": backend, "seed_makespan": before,
                              "makespan": after, "improvement": before - after,
                              "relative_improvement": (before - after) / before if before else 0,
                              "search_ns": result["metrics"]["end_to_end_ns"],
                              "evaluated_candidates": result["metrics"]["evaluated_candidates"],
                              "rust_control_makespan": control["result"]["schedule"]["makespan"] if control else None,
                              "rust_control_requested_ms": control["requested_time_limit_ms"] if control else None,
                              "gpu_minus_rust_makespan": control["gpu_minus_rust_makespan"] if control else None}), flush=True)
        reference = case["searches"][0]
        if any(result["schedule"] != reference["schedule"] or result["genome"] != reference["genome"]
               for result in case["searches"]):
            raise AssertionError("Seeded search differs between native CPU and GPU")
        if not case["matched_wall_time_controls"]:
            case["rust_control_unavailable_reason"] = ("explicitly skipped" if args.skip_rust_controls
                                                        else "no Rust executable supplied" if args.core is None
                                                        else "no GPU backend requested")
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
