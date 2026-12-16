#!/usr/bin/env python3
"""Independent CP-SAT oracle for the public scheduling model (optional dependency)."""

import argparse
import json
import math
import time
from pathlib import Path


def run(problem, seconds=5.0, workers=4, seed=1, objective="makespan", initial=None):
    from ortools.sat.python import cp_model

    started = time.perf_counter()
    validate_fields(problem)
    if not math.isfinite(seconds) or seconds <= 0 or workers < 1:
        raise ValueError("positive finite seconds and worker count required")
    machines, operations = problem["machines"], problem["operations"]
    has_setups = any(machine.get("setup_times") for machine in machines)
    horizon = max([0, *(op.get("release", 0) for op in operations), *(window["end"] for machine in machines for window in machine.get("unavailable", []))])
    horizon += sum(max(alt["duration"] for alt in op["alternatives"]) for op in operations)
    horizon += len(operations) * max([0, *(item["duration"] for machine in machines for item in machine.get("setup_times", []))])
    if horizon >= 2**60:
        raise ValueError("comparison horizon exceeds supported integer range")
    model = cp_model.CpModel()
    starts, ends, selected, setup_starts = [], [], [], []
    intervals = [[] for _ in machines]
    machine_choices = [[] for _ in machines]
    for i, op in enumerate(operations):
        start = model.new_int_var(op.get("release", 0), horizon, f"s{i}")
        setup_start = model.new_int_var(op.get("release", 0), horizon, f"ss{i}") if has_setups else start
        end = model.new_int_var(0, horizon, f"e{i}")
        choices = []
        for a, alternative in enumerate(op["alternatives"]):
            m, duration = alternative["machine"], alternative["duration"]
            if not 0 <= m < len(machines) or duration <= 0:
                raise ValueError("invalid alternative")
            present = model.new_bool_var(f"x{i}_{a}")
            if has_setups:
                largest = max([0, *(item["duration"] for item in machines[m].get("setup_times", []))])
                size = model.new_int_var(duration, duration + largest, f"size{i}_{a}")
                interval = model.new_optional_interval_var(setup_start, size, end, present, f"i{i}_{a}")
                model.add(end == start + duration).only_enforce_if(present)
            else:
                interval = model.new_optional_interval_var(start, duration, end, present, f"i{i}_{a}")
            intervals[m].append(interval)
            machine_choices[m].append((i, present))
            choices.append(present)
        model.add_exactly_one(choices)
        starts.append(start)
        ends.append(end)
        selected.append(choices)
        setup_starts.append(setup_start)
    for i, op in enumerate(operations):
        for p in op.get("predecessors", []):
            if not 0 <= p < len(operations):
                raise ValueError("invalid predecessor")
            model.add(setup_starts[i] >= ends[p])
    if has_setups:
        add_setup_circuits(model, machines, operations, machine_choices, starts, ends, setup_starts)
    for m, machine in enumerate(machines):
        windows = sorted((w["start"], w["end"]) for w in machine.get("unavailable", []))
        merged = []
        for begin, end in windows:
            if begin < 0 or end <= begin:
                raise ValueError("invalid unavailable window")
            if merged and begin <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((begin, end))
        for begin, end in merged:
            intervals[m].append(model.new_fixed_size_interval_var(begin, end - begin, f"closed{m}_{begin}"))
        model.add_no_overlap(intervals[m])
    makespan = model.new_int_var(0, horizon, "makespan")
    model.add_max_equality(makespan, ends or [0])
    late_terms = []
    for i, op in enumerate(operations):
        due = op.get("due")
        if due is not None:
            late = model.new_int_var(0, horizon, f"late{i}")
            model.add_max_equality(late, [ends[i] - due, 0])
            late_terms.append(op.get("weight", 1) * late)
    tardiness = sum(late_terms)
    if initial is not None:
        schedule = initial.get("schedule", initial)
        for entry in schedule["operations"]:
            i = entry["operation"]
            model.add_hint(starts[i], entry["start"])
            if has_setups:
                model.add_hint(setup_starts[i], entry["setup_start"])
            model.add_hint(ends[i], entry["end"])
            for a, alt in enumerate(operations[i]["alternatives"]):
                model.add_hint(selected[i][a], int(alt["machine"] == entry["machine"] and alt["duration"] == entry["end"] - entry["start"]))
    if objective == "makespan":
        model.minimize(makespan)
    else:
        model.minimize(tardiness)
    built = time.perf_counter()
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    history = []

    class Progress(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            history.append({"seconds": time.perf_counter() - built, "objective": self.objective_value})

    status = solver.solve(model, Progress())
    if status == cp_model.MODEL_INVALID:
        raise ValueError(f"CP-SAT model invalid: {solver.solution_info()}")
    primary_bound = solver.best_objective_bound
    primary_optimal = status == cp_model.OPTIMAL
    lex_optimal = primary_optimal and objective == "makespan"
    # A lexicographic second stage is valid only after proving the primary optimum.
    if objective == "tardiness" and primary_optimal:
        remaining = seconds - (time.perf_counter() - built)
        if remaining > 0.001:
            model.add(tardiness == (solver.value(tardiness) if late_terms else 0))
            model.minimize(makespan)
            refinement = cp_model.CpSolver()
            refinement.parameters.max_time_in_seconds = remaining
            refinement.parameters.num_workers = workers
            refinement.parameters.random_seed = seed
            refined_status = refinement.solve(model)
            if refined_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                solver, status = refinement, refined_status
                lex_optimal = refined_status == cp_model.OPTIMAL
        if not lex_optimal:
            status = cp_model.FEASIBLE
    finished = time.perf_counter()
    schedule = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        entries = []
        for i, op in enumerate(operations):
            machine_index = next(alt["machine"] for a, alt in enumerate(op["alternatives"]) if solver.boolean_value(selected[i][a]))
            start, end = solver.value(starts[i]), solver.value(ends[i])
            entries.append({"operation": i, "machine": machine_index, "setup_start": solver.value(setup_starts[i]), "start": start, "end": end})
        schedule = {"operations": entries, "makespan": solver.value(makespan), "weighted_tardiness": sum(op.get("weight", 1) * max(0, entries[i]["end"] - op["due"]) for i, op in enumerate(operations) if op.get("due") is not None)}
    return {
        "engine": "ortools-cp-sat", "version": __import__("ortools").__version__,
        "status": solver.status_name(status), "objective": objective,
        "seconds": seconds, "workers": workers, "seed": seed,
        "build_seconds": built - started, "search_seconds": finished - built,
        "elapsed_seconds": finished - started, "primary_lower_bound": primary_bound,
        "primary_optimal": primary_optimal, "lex_optimal": lex_optimal,
        "variables": len(model.proto.variables),
        "constraints": len(model.proto.constraints), "history": history, "schedule": schedule,
    }


def validate_fields(problem):
    """Unknown constraint fields must not silently disappear in a comparison."""
    def fields(value, allowed, required):
        if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
            raise ValueError("unsupported or missing scheduling model fields")
    fields(problem, ["machines", "operations"], ["machines", "operations"])
    for machine in problem["machines"]:
        fields(machine, ["id", "unavailable", "setup_times"], ["id"])
        for window in machine.get("unavailable", []):
            fields(window, ["start", "end"], ["start", "end"])
        for setup in machine.get("setup_times", []):
            fields(setup, ["from", "to", "duration"], ["to", "duration"])
    for operation in problem["operations"]:
        fields(operation, ["id", "alternatives", "predecessors", "release", "due", "weight", "family"], ["id", "alternatives"])
        for alternative in operation["alternatives"]:
            fields(alternative, ["machine", "duration"], ["machine", "duration"])


def add_setup_circuits(model, machines, operations, machine_choices, starts, ends, setup_starts):
    """One depot-rooted sequence per machine; setup occupies the preceding interval."""
    for m, machine in enumerate(machines):
        choices = machine_choices[m]
        if not choices:
            continue
        transitions = {(item.get("from"), item["to"]): item["duration"] for item in machine.get("setup_times", [])}
        def duration(before, after):
            return transitions.get((before, after), 0) if after is not None else 0
        empty = model.new_bool_var(f"empty{m}")
        arcs = [(0, 0, empty)]
        model.add_bool_and([~present for _, present in choices]).only_enforce_if(empty)
        model.add_bool_or([present for _, present in choices]).only_enforce_if(~empty)
        for node, (i, present) in enumerate(choices, 1):
            first = model.new_bool_var(f"first{m}_{i}")
            last = model.new_bool_var(f"last{m}_{i}")
            arcs.extend([(node, node, ~present), (0, node, first), (node, 0, last)])
            model.add(starts[i] == setup_starts[i] + duration(None, operations[i].get("family"))).only_enforce_if(first)
            for next_node, (j, _) in enumerate(choices, 1):
                if i == j:
                    continue
                follows = model.new_bool_var(f"arc{m}_{i}_{j}")
                arcs.append((node, next_node, follows))
                model.add(setup_starts[j] >= ends[i]).only_enforce_if(follows)
                model.add(starts[j] == setup_starts[j] + duration(operations[i].get("family"), operations[j].get("family"))).only_enforce_if(follows)
        model.add_circuit(arcs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--objective", choices=["makespan", "tardiness"], default="makespan")
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(json.loads(args.problem.read_text()), args.seconds, args.workers, args.seed, args.objective, json.loads(args.initial.read_text()) if args.initial else None)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
