#!/usr/bin/env python3
"""GPU population search for a public, generic precedence scheduling model.

No third-party Python packages are required. The CPU evaluator is an independent
reference for the append decoder; it is not the Rust gap-insertion decoder.
"""

from __future__ import annotations

import argparse
import array
import heapq
import json
import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
U32_MAX = (1 << 32) - 1
U64_MAX = (1 << 64) - 1
MAX_OPERATIONS = 2048
MAX_MACHINES = 256


def integer(value, name, maximum=U32_MAX):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > maximum:
        raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    return value


def fields(value, allowed, required, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - set(allowed)
    missing = set(required) - set(value)
    if unknown or missing:
        raise ValueError(f"{name} has unknown fields {sorted(unknown)} or missing fields {sorted(missing)}")


def list_field(value, name):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def load_json(path):
    def unique_fields(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate JSON field {key!r}")
            value[key] = item
        return value
    return json.loads(path.read_text(), object_pairs_hook=unique_fields)


def validate_problem(problem):
    fields(problem, ("machines", "operations"), ("machines", "operations"), "Problem")
    machines = list_field(problem["machines"], "machines")
    operations = list_field(problem["operations"], "operations")
    n = len(operations)
    if n > MAX_OPERATIONS or len(machines) > MAX_MACHINES:
        raise ValueError(f"GPU decoder supports at most {MAX_OPERATIONS} operations and {MAX_MACHINES} machines")
    for machine in machines:
        fields(machine, ("id", "unavailable", "setup_times"), ("id",), "Machine")
        if not isinstance(machine["id"], str) or not machine["id"].strip():
            raise ValueError("Machine IDs must be nonempty strings")
        list_field(machine.get("unavailable", []), "unavailable")
        list_field(machine.get("setup_times", []), "setup_times")
        if machine.get("unavailable") or machine.get("setup_times"):
            raise ValueError("GPU append decoder does not support calendars or setup times")
    for operation in operations:
        fields(operation, ("id", "alternatives", "predecessors", "release", "due", "weight", "family"),
               ("id", "alternatives"), "Operation")
        if not isinstance(operation["id"], str) or not operation["id"].strip():
            raise ValueError("Operation IDs must be nonempty strings")
        if operation.get("family") is not None and not isinstance(operation["family"], str):
            raise ValueError("Operation family must be a string or null")
    machine_ids = [machine["id"] for machine in machines]
    operation_ids = [operation["id"] for operation in operations]
    if len(set(machine_ids)) != len(machine_ids) or len(set(operation_ids)) != n:
        raise ValueError("Machine and operation IDs must be unique")
    indegrees = [0] * n
    successors = [[] for _ in operations]
    total_duration = 0
    max_release = 0
    total_weight = 0
    for i, operation in enumerate(operations):
        release = integer(operation.get("release", 0), "release")
        max_release = max(max_release, release)
        if operation.get("due") is not None:
            integer(operation["due"], "due")
        total_weight += integer(operation.get("weight", 1), "weight")
        alternatives = list_field(operation["alternatives"], "alternatives")
        if not alternatives:
            raise ValueError(f"Operation {i} has no machine alternative")
        for alternative in alternatives:
            fields(alternative, ("machine", "duration"), ("machine", "duration"), "Alternative")
            integer(alternative["machine"], "machine", len(machines) - 1)
            if integer(alternative["duration"], "duration") == 0:
                raise ValueError("Operation durations must be positive")
        total_duration += max(alternative["duration"] for alternative in alternatives)
        predecessors = list_field(operation.get("predecessors", []), "predecessors")
        for predecessor in predecessors:
            integer(predecessor, "predecessor", n - 1)
        if len(set(predecessors)) != len(predecessors):
            raise ValueError(f"Operation {i} has duplicate predecessors")
        for predecessor in predecessors:
            integer(predecessor, "predecessor", n - 1)
            successors[predecessor].append(i)
            indegrees[i] += 1
    ready = [i for i, degree in enumerate(indegrees) if degree == 0]
    visited = 0
    while ready:
        operation = ready.pop()
        visited += 1
        for successor in successors[operation]:
            indegrees[successor] -= 1
            if indegrees[successor] == 0:
                ready.append(successor)
    if visited != n:
        raise ValueError("Operation precedences contain a cycle")
    horizon_bound = max_release + total_duration
    if horizon_bound > U32_MAX:
        raise ValueError("GPU time horizon can exceed uint32; use the Rust CPU solver")
    if horizon_bound * total_weight > U64_MAX:
        raise ValueError("GPU weighted tardiness can exceed uint64; use the Rust CPU solver")
    return problem


def packed_problem(problem):
    operations = problem["operations"]
    predecessors = [pred for op in operations for pred in op.get("predecessors", [])]
    alternatives = [alt for op in operations for alt in op["alternatives"]]
    pred_offsets = [0]
    alt_offsets = [0]
    for operation in operations:
        pred_offsets.append(pred_offsets[-1] + len(operation.get("predecessors", [])))
        alt_offsets.append(alt_offsets[-1] + len(operation["alternatives"]))
    successors = [[] for _ in operations]
    for op, operation in enumerate(operations):
        for pred in operation.get("predecessors", []):
            successors[pred].append(op)
    succ_offsets = [0]
    for successor_list in successors:
        succ_offsets.append(succ_offsets[-1] + len(successor_list))
    words = [0x47534348, 2, len(operations), len(problem["machines"]), len(predecessors), len(alternatives)]
    words += [op.get("release", 0) for op in operations]
    words += [op["due"] if op.get("due") is not None else U32_MAX for op in operations]
    words += [op.get("weight", 1) for op in operations]
    words += pred_offsets + predecessors + alt_offsets
    words += [alt["machine"] for alt in alternatives]
    words += [alt["duration"] for alt in alternatives]
    words += succ_offsets + [successor for successor_list in successors for successor in successor_list]
    return struct.pack(f"<{len(words)}I", *words)


def decode(problem, genome):
    """Independent CPU reference: ready-queue selection, append machine placement."""
    operations = problem["operations"]
    n = len(operations)
    if len(genome) != n * 2:
        raise ValueError("Genome length must be twice the operation count")
    ends = [0] * n
    indegrees = [len(op.get("predecessors", [])) for op in operations]
    successors = [[] for _ in operations]
    earliest = [op.get("release", 0) for op in operations]
    for op, operation in enumerate(operations):
        for predecessor in operation.get("predecessors", []):
            successors[predecessor].append(op)
    ready = [(genome[i], i) for i in range(n) if indegrees[i] == 0]
    heapq.heapify(ready)
    machine_ends = [0] * len(problem["machines"])
    entries = []
    tardiness = 0
    for _ in operations:
        _, selected = heapq.heappop(ready)
        op = operations[selected]
        alternative = op["alternatives"][genome[n + selected] % len(op["alternatives"])]
        machine = alternative["machine"]
        start = max(earliest[selected], machine_ends[machine])
        end = start + alternative["duration"]
        entries.append({"operation": selected, "machine": machine,
                        "setup_start": start, "start": start, "end": end})
        ends[selected] = end
        machine_ends[machine] = end
        if op.get("due") is not None:
            tardiness += max(0, end - op["due"]) * op.get("weight", 1)
        for successor in successors[selected]:
            earliest[successor] = max(earliest[successor], end)
            indegrees[successor] -= 1
            if indegrees[successor] == 0:
                heapq.heappush(ready, (genome[successor], successor))
    return {"operations": entries, "makespan": max(ends, default=0),
            "weighted_tardiness": tardiness}


def check_schedule(problem, schedule):
    """Check constraints independently from dispatch priority and score code."""
    fields(schedule, ("operations", "makespan", "weighted_tardiness"),
           ("operations", "makespan", "weighted_tardiness"), "Schedule")
    integer(schedule["makespan"], "makespan", U64_MAX)
    integer(schedule["weighted_tardiness"], "weighted_tardiness", U64_MAX)
    operations = problem["operations"]
    entries = list_field(schedule["operations"], "schedule operations")
    for entry in entries:
        keys = ("operation", "machine", "setup_start", "start", "end")
        fields(entry, keys, keys, "ScheduledOperation")
        integer(entry["operation"], "scheduled operation", len(operations) - 1)
        integer(entry["machine"], "scheduled machine", len(problem["machines"]) - 1)
        for key in ("setup_start", "start", "end"):
            integer(entry[key], key, U64_MAX)
    if len(entries) != len(operations) or {e["operation"] for e in entries} != set(range(len(operations))):
        raise AssertionError("Schedule must contain each operation exactly once")
    by_operation = {e["operation"]: e for e in entries}
    by_machine = [[] for _ in problem["machines"]]
    tardiness = 0
    for entry in entries:
        op = operations[entry["operation"]]
        if entry["setup_start"] != entry["start"] or entry["start"] < op.get("release", 0):
            raise AssertionError("Schedule violates release time or has an unsupported setup")
        if not any(alt["machine"] == entry["machine"] and alt["duration"] == entry["end"] - entry["start"]
                   for alt in op["alternatives"]):
            raise AssertionError("Schedule uses an invalid machine or duration")
        for predecessor in op.get("predecessors", []):
            if by_operation[predecessor]["end"] > entry["start"]:
                raise AssertionError("Schedule violates precedence")
        by_machine[entry["machine"]].append(entry)
        if op.get("due") is not None:
            tardiness += max(0, entry["end"] - op["due"]) * op.get("weight", 1)
    for machine in by_machine:
        # Empty intervals do not occupy a machine.
        occupied = sorted((e for e in machine if e["end"] > e["start"]), key=lambda e: e["start"])
        if not all(left["end"] <= right["start"] for left, right in zip(occupied, occupied[1:])):
            raise AssertionError("Schedule has overlapping machine operations")
    if schedule["makespan"] != max((e["end"] for e in entries), default=0):
        raise AssertionError("Schedule makespan is incorrect")
    if schedule["weighted_tardiness"] != tardiness:
        raise AssertionError("Schedule weighted tardiness is incorrect")


def schedule_to_genome(problem, initial_schedule):
    """Preserve seed machine order; append compaction cannot delay any operation."""
    validate_problem(problem)
    if not isinstance(initial_schedule, dict):
        raise ValueError("Initial schedule must be an object")
    schedule = initial_schedule.get("schedule", initial_schedule)
    check_schedule(problem, schedule)
    entries = schedule["operations"]
    n = len(problem["operations"])
    genome = array.array("I", [0] * (n * 2))
    ordered = sorted(entries, key=lambda entry: (entry["setup_start"], entry["start"], entry["operation"]))
    for rank, entry in enumerate(ordered):
        operation = entry["operation"]
        genome[operation] = rank
        alternatives = problem["operations"][operation]["alternatives"]
        genome[n + operation] = next(i for i, alt in enumerate(alternatives)
                                     if alt["machine"] == entry["machine"] and alt["duration"] == entry["end"] - entry["start"])
    compacted = decode(problem, genome)
    check_schedule(problem, compacted)
    by_operation = {entry["operation"]: entry for entry in entries}
    if any(entry["end"] > by_operation[entry["operation"]]["end"] for entry in compacted["operations"]):
        raise AssertionError("Seed compaction delayed an operation")
    return schedule, genome, compacted


def neighborhood(problem, genome):
    """Build nearby global and machine-order pairs once per parent candidate."""
    n = len(problem["operations"])
    order = sorted(range(n), key=lambda op: (genome[op], op))
    global_pairs = list(zip(order, order[1:]))
    machine_orders = [[] for _ in problem["machines"]]
    for op in order:
        alternatives = problem["operations"][op]["alternatives"]
        machine = alternatives[genome[n + op] % len(alternatives)]["machine"]
        machine_orders[machine].append(op)
    machine_pairs = [pair for machine in machine_orders for pair in zip(machine, machine[1:])]
    routing = [op for op, operation in enumerate(problem["operations"]) if len(operation["alternatives"]) > 1]
    return global_pairs, machine_pairs, routing


def mutate_local(problem, genome, context, rng):
    child = genome[:]
    n = len(problem["operations"])
    global_pairs, machine_pairs, routing = context
    for _ in range(1 if rng.random() < 0.8 else rng.randrange(2, 5)):
        choice = rng.random()
        if routing and choice < 0.25:
            operation = rng.choice(routing)
            count = len(problem["operations"][operation]["alternatives"])
            child[n + operation] = (child[n + operation] + rng.randrange(1, count)) % count
        else:
            pairs = machine_pairs if machine_pairs and choice < 0.9 else global_pairs
            if pairs:
                left, right = rng.choice(pairs)
                child[left], child[right] = child[right], child[left]
    return child


def population_from_parents(problem, parents, population, rng):
    n = len(problem["operations"])
    contexts = [neighborhood(problem, parent) for parent in parents]
    genomes = [parent[:] for parent in parents[:population]]
    while len(genomes) < population:
        mode = rng.random()
        if mode < 0.1:
            genomes.append(random_genome(rng, n))
            continue
        index = rng.randrange(len(parents))
        if mode < 0.85:
            genomes.append(mutate_local(problem, parents[index], contexts[index], rng))
            continue
        child = parents[index][:]
        for _ in range(max(1, n // 12)):
            if n:
                child[rng.randrange(n * 2)] = rng.getrandbits(32)
        genomes.append(child)
    return genomes


def build(backend):
    build_dir = HERE / ".build"
    build_dir.mkdir(exist_ok=True)
    executable = build_dir / f"{backend}-runner"
    source = HERE / {"metal": "metal.swift", "cuda": "cuda.cu", "cpu-native": "cpu.cpp"}[backend]
    dependencies = [source, HERE / "evaluate.h", HERE / "protocol.h"]
    if executable.exists() and executable.stat().st_mtime >= max(path.stat().st_mtime for path in dependencies):
        return executable
    if backend == "metal":
        command = ["xcrun", "swiftc", "-O", "-framework", "Metal", str(source), "-o", str(executable)]
    elif backend == "cuda":
        if not shutil.which("nvcc"):
            raise ValueError("CUDA backend needs nvcc on PATH")
        command = ["nvcc", "-O3", "-std=c++17", str(source), "-o", str(executable)]
    else:
        command = ["c++", "-O3", "-std=c++17", "-pthread", str(source), "-o", str(executable)]
    subprocess.run(command, check=True)
    return executable


def read_exact(stream, count):
    result = bytearray()
    while len(result) < count:
        part = stream.read(count - len(result))
        if not part:
            raise RuntimeError("GPU runner exited before returning its result")
        result.extend(part)
    return result


class Evaluator:
    def __init__(self, problem, backend):
        self.problem = validate_problem(problem)
        self.backend = backend
        self.process = None
        self.directory = None
        if backend != "cpu":
            executable = build(backend)
            self.directory = tempfile.TemporaryDirectory(prefix="scheduling-gpu-")
            path = Path(self.directory.name) / "problem.bin"
            path.write_bytes(packed_problem(problem))
            command = [str(executable), str(path)]
            if backend == "metal":
                command.append(str(HERE / "evaluate.h"))
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def evaluate(self, genomes):
        start = time.perf_counter_ns()
        n = len(self.problem["operations"])
        if not genomes or len(genomes) > 1_000_000:
            raise ValueError("Batch size must be in [1, 1000000]")
        for genome in genomes:
            if len(genome) != n * 2:
                raise ValueError("Genome length must be twice the operation count")
            if not isinstance(genome, array.array) or genome.typecode != "I" or genome.itemsize != 4:
                for gene in genome:
                    integer(gene, "genome value")
        if self.backend == "cpu":
            schedules = [decode(self.problem, genome) for genome in genomes]
            scores = [(s["makespan"], s["weighted_tardiness"]) for s in schedules]
            wall = time.perf_counter_ns() - start
            return scores, {"native_ns": wall, "kernel_ns": 0, "transfer_ns": 0,
                            "roundtrip_ns": wall, "pack_ns": 0, "pipe_write_ns": 0, "pipe_read_ns": 0}
        packing_start = time.perf_counter_ns()
        parts = []
        for genome in genomes:
            words = genome if isinstance(genome, array.array) and genome.typecode == "I" else array.array("I", genome)
            if sys.byteorder != "little":
                words = words[:]
                words.byteswap()
            parts.append(words.tobytes())
        payload = b"".join(parts)
        write_start = time.perf_counter_ns()
        self.process.stdin.write(struct.pack("<I", len(genomes)))
        self.process.stdin.write(payload)
        self.process.stdin.flush()
        read_start = time.perf_counter_ns()
        header = read_exact(self.process.stdout, 32)
        native, kernel, transfer, count = struct.unpack("<QQQQ", header)
        if count != len(genomes):
            raise RuntimeError("GPU returned an invalid result count")
        result = read_exact(self.process.stdout, count * 16)
        scores = list(struct.iter_unpack("<QQ", result))
        finished = time.perf_counter_ns()
        return scores, {"native_ns": native, "kernel_ns": kernel, "transfer_ns": transfer,
                        "roundtrip_ns": finished - start, "pack_ns": write_start - packing_start,
                        "pipe_write_ns": read_start - write_start, "pipe_read_ns": finished - read_start}

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait(timeout=10)
            self.process.stdout.close()
            if self.process.returncode != 0:
                raise RuntimeError(f"GPU runner exited with status {self.process.returncode}")
            self.process = None
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def random_genome(rng, n):
    return array.array("I", (rng.getrandbits(32) for _ in range(n * 2)))


def solve(problem, backend="metal", population=4096, generations=20, seed=1,
          objective="makespan", seconds=None, initial_schedule=None):
    if population < 1 or population > 1_000_000 or generations < 1:
        raise ValueError("Population must be in [1, 1000000]; generations must be positive")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Seconds must be finite and positive")
    if objective not in ("makespan", "tardiness"):
        raise ValueError("Objective must be makespan or tardiness")
    validate_problem(problem)
    rng = random.Random(seed)
    n = len(problem["operations"])
    key = (lambda score: score) if objective == "makespan" else (lambda score: (score[1], score[0]))
    start = time.perf_counter_ns()
    seed_schedule = None
    seed_compacted = None
    if initial_schedule is not None:
        seed_schedule, seed_genome, seed_compacted = schedule_to_genome(problem, initial_schedule)
        genomes = population_from_parents(problem, [seed_genome], population, rng)
    else:
        genomes = [random_genome(rng, n) for _ in range(population)]
        # Include deterministic topological ordering and shortest alternatives.
        genomes[0] = array.array("I", list(range(n)) + [min(range(len(op["alternatives"])), key=lambda a: op["alternatives"][a]["duration"])
                                                         for op in problem["operations"]])
    totals = {"native_ns": 0, "kernel_ns": 0, "transfer_ns": 0, "roundtrip_ns": 0,
              "pack_ns": 0, "pipe_write_ns": 0, "pipe_read_ns": 0}
    history = []
    evaluated = 0
    best_genome = seed_genome[:] if seed_schedule is not None else None
    best_score = ((seed_compacted["makespan"], seed_compacted["weighted_tardiness"])
                  if seed_compacted is not None else (U64_MAX, U64_MAX))
    with Evaluator(problem, backend) as evaluator:
        for generation in range(generations):
            scores, timing = evaluator.evaluate(genomes)
            evaluated += len(genomes)
            for name in totals:
                totals[name] += timing[name]
            ranking = sorted(range(len(genomes)), key=lambda index: (key(scores[index]), index))
            winner = ranking[0]
            if best_genome is None or key(scores[winner]) < key(best_score):
                best_score = scores[winner]
                best_genome = genomes[winner][:]
            history.append({"generation": generation, "makespan": best_score[0],
                            "weighted_tardiness": best_score[1],
                            "elapsed_ns": time.perf_counter_ns() - start})
            if generation + 1 == generations or (seconds is not None and (time.perf_counter_ns() - start) / 1e9 >= seconds):
                break
            elite_count = min(population, max(1, population // 16))
            elites = [best_genome] + [genomes[index] for index in ranking[:max(0, elite_count - 1)]]
            genomes = population_from_parents(problem, elites, population, rng)
    schedule = decode(problem, best_genome)
    if (schedule["makespan"], schedule["weighted_tardiness"]) != best_score:
        raise AssertionError("GPU result differs from the CPU reconstruction")
    check_schedule(problem, schedule)
    if seed_schedule is not None and key((schedule["makespan"], schedule["weighted_tardiness"])) > key((seed_schedule["makespan"], seed_schedule["weighted_tardiness"])):
        schedule = seed_schedule
    elapsed = time.perf_counter_ns() - start
    return {"schedule": schedule, "genome": {"priorities": list(best_genome[:n]), "machine_choices": list(best_genome[n:])},
            "metrics": {"backend": backend, "decoder": "append", "objective": objective,
                        "seed": seed, "population": population, "generations": len(history),
                        "evaluated_candidates": evaluated, "end_to_end_ns": elapsed,
                        "candidates_per_second_end_to_end": evaluated * 1e9 / elapsed,
                        "candidates_per_second_kernel": evaluated * 1e9 / totals["kernel_ns"] if totals["kernel_ns"] else None,
                        "timing": totals, "initial_schedule": {
                            "makespan": seed_schedule["makespan"],
                            "weighted_tardiness": seed_schedule["weighted_tardiness"],
                            "compacted_makespan": seed_compacted["makespan"],
                            "compacted_weighted_tardiness": seed_compacted["weighted_tardiness"]
                        } if seed_schedule is not None else None,
                        "neighborhood": {"local_fraction": 0.75, "random_fraction": 0.1, "broad_fraction": 0.15}},
            "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("metal", "cuda", "cpu-native", "cpu"), default="metal")
    parser.add_argument("--problem", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--population", type=int, default=4096)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--objective", choices=("makespan", "tardiness"), default="makespan")
    parser.add_argument("--initial-schedule", type=Path)
    args = parser.parse_args()
    generations = args.generations if args.generations is not None else (2_147_483_647 if args.seconds is not None else 20)
    result = solve(load_json(args.problem), args.backend, args.population,
                   generations, args.seed, args.objective, args.seconds,
                   load_json(args.initial_schedule) if args.initial_schedule else None)
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
