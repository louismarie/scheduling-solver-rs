#!/usr/bin/env python3
"""Reproducible warm batch and complete search measurements on generic instances."""

import argparse
import json
import platform
from pathlib import Path
import random
import statistics
import time

from solve import Evaluator, check_schedule, decode, random_genome, solve


def synthetic_problem(operations, machines=20, alternatives=3, seed=1):
    rng = random.Random(seed)
    result = {"machines": [{"id": f"machine-{m}"} for m in range(machines)], "operations": []}
    # Each chain is one job; sparse cross-job edges add merges without cycles.
    for op in range(operations):
        predecessor = op - 1 if op % machines else None
        predecessors = [predecessor] if predecessor is not None else []
        if op > machines and rng.random() < 0.1:
            cross = rng.randrange(op - machines)
            if cross not in predecessors:
                predecessors.append(cross)
        result["operations"].append({
            "id": f"operation-{op}",
            "alternatives": [{"machine": m, "duration": rng.randrange(1, 100)}
                             for m in rng.sample(range(machines), min(alternatives, machines))],
            "predecessors": predecessors, "release": rng.randrange(20),
            "due": (op // machines + 1) * 100, "weight": rng.randrange(1, 5)})
    return result


def measure(problem, backend, genomes, repeats):
    cold_start = time.perf_counter_ns()
    with Evaluator(problem, backend) as evaluator:
        scores, first = evaluator.evaluate(genomes)
        cold = time.perf_counter_ns() - cold_start
        warm = []
        for _ in range(repeats):
            actual, timing = evaluator.evaluate(genomes)
            if actual != scores:
                raise AssertionError("A repeated evaluation changed scores")
            warm.append(timing)
    # Use the independent Python decoder for a sample, not the compiled evaluator.
    for index in sorted({0, len(genomes) // 2, len(genomes) - 1}):
        schedule = decode(problem, genomes[index])
        check_schedule(problem, schedule)
        if scores[index] != (schedule["makespan"], schedule["weighted_tardiness"]):
            raise AssertionError("Native evaluator differs from independent CPU reference")
    median = {key: statistics.median(row[key] for row in warm) for key in warm[0]}
    count = len(genomes)
    return scores, {"backend": backend, "population": count, "repeats": repeats,
                    "cold_start_and_first_batch_ns": cold, "first_batch": first,
                    "warm_batches": warm, "warm_median": median,
                    "warm_roundtrip_candidates_per_second": count * 1e9 / median["roundtrip_ns"],
                    "warm_native_candidates_per_second": count * 1e9 / median["native_ns"],
                    "warm_kernel_candidates_per_second": count * 1e9 / median["kernel_ns"] if median["kernel_ns"] else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", default=["cpu-native", "metal"])
    parser.add_argument("--operations", nargs="+", type=int, default=[100, 400, 1000, 2000])
    parser.add_argument("--machines", type=int, default=20)
    parser.add_argument("--population", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-problems", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = {"platform": platform.platform(), "processor": platform.processor(),
              "seed": args.seed, "cases": []}
    for n in args.operations:
        problem = synthetic_problem(n, args.machines, seed=args.seed)
        if args.save_problems:
            args.save_problems.mkdir(parents=True, exist_ok=True)
            (args.save_problems / f"synthetic-{n}.json").write_text(json.dumps(problem, indent=2) + "\n")
        rng = random.Random(args.seed)
        genomes = [random_genome(rng, n) for _ in range(args.population)]
        reference = None
        case = {"operations": n, "machines": args.machines, "batches": [], "searches": []}
        for backend in args.backends:
            scores, batch = measure(problem, backend, genomes, args.repeats)
            if reference is not None and scores != reference:
                raise AssertionError(f"{backend} batch scores differ from first backend")
            reference = scores
            case["batches"].append(batch)
            result = solve(problem, backend, args.population, args.generations, args.seed)
            case["searches"].append(result)
            print(json.dumps({"operations": n, "backend": backend,
                              "warm_batch_per_second": batch["warm_roundtrip_candidates_per_second"],
                              "search_per_second": result["metrics"]["candidates_per_second_end_to_end"],
                              "best_makespan": result["schedule"]["makespan"]}), flush=True)
        # All backends run the same deterministic genetic search.
        if any(result["schedule"] != case["searches"][0]["schedule"] for result in case["searches"]):
            raise AssertionError("Backends returned different search results")
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
