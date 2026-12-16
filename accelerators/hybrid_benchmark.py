#!/usr/bin/env python3
"""Measure seeded neighborhood search quality against the same Rust incumbent."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import time

from benchmark import synthetic_problem
from solve import check_schedule, load_json, solve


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
    report = {"platform": platform.platform(), "seed": args.seed, "cases": []}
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
        check_schedule(problem, seed["schedule"])
        if args.core is not None:
            subprocess.run([str(args.core), "check", str(path), str(seed_path)], check=True, capture_output=True)
        case = {"name": name, "operations": len(problem["operations"]), "problem": str(path),
                "rust_seed": seed, "rust_seed_end_to_end_ns": rust_elapsed,
                "independent_rust_validation": args.core is not None, "searches": []}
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
            print(json.dumps({"case": name, "backend": backend, "seed_makespan": before,
                              "makespan": after, "improvement": before - after,
                              "relative_improvement": (before - after) / before if before else 0,
                              "search_ns": result["metrics"]["end_to_end_ns"],
                              "evaluated_candidates": result["metrics"]["evaluated_candidates"]}), flush=True)
        reference = case["searches"][0]
        if any(result["schedule"] != reference["schedule"] or result["genome"] != reference["genome"]
               for result in case["searches"]):
            raise AssertionError("Seeded search differs between native CPU and GPU")
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
