#!/usr/bin/env python3
"""Parity, boundary, rejection and search tests for the actual native backend."""

import argparse
import copy
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import time
import unittest

from solve import HERE, Evaluator, MAX_OPERATIONS, U32_MAX, build, check_schedule, decode, load_json, packed_problem, random_genome, schedule_to_genome, solve, validate_problem

BACKEND = "metal"


def problem_for(seed, operations=24, machines=5):
    rng = random.Random(seed)
    order = list(range(operations))
    rng.shuffle(order)
    rank = {operation: index for index, operation in enumerate(order)}
    return {
        "machines": [{"id": f"m{i}", "unavailable": [], "setup_times": []} for i in range(machines)],
        "operations": [
            {"id": f"o{i}",
             "alternatives": [{"machine": machine, "duration": rng.randrange(1, 40)}
                              for machine in rng.sample(range(machines), rng.randrange(1, machines + 1))],
             "predecessors": [pred for pred in range(operations) if rank[pred] < rank[i] and rng.random() < 0.1],
             "release": rng.randrange(50), "due": rng.randrange(150) if rng.random() < 0.8 else None,
             "weight": rng.randrange(6), "family": None}
            for i in range(operations)]}


class BackendTests(unittest.TestCase):
    candidates = 0
    native_ns = 0
    kernel_ns = 0
    transfer_ns = 0
    roundtrip_ns = 0

    def parity(self, problem, count=137, seed=13):
        rng = random.Random(seed)
        n = len(problem["operations"])
        genomes = [random_genome(rng, n) for _ in range(count)]
        genomes[:3] = [[0] * (n * 2), [U32_MAX] * (n * 2), list(range(n * 2))]
        with Evaluator(problem, BACKEND) as evaluator:
            # Multiple batches prove the process and binary framing stay in sync.
            for batch in (genomes[:31], genomes[31:]):
                if not batch:
                    continue
                actual, timing = evaluator.evaluate(batch)
                for genome, score in zip(batch, actual):
                    expected = decode(problem, genome)
                    check_schedule(problem, expected)
                    self.assertEqual(score, (expected["makespan"], expected["weighted_tardiness"]))
                BackendTests.candidates += len(batch)
                for name in ("native_ns", "kernel_ns", "transfer_ns", "roundtrip_ns"):
                    setattr(BackendTests, name, getattr(BackendTests, name) + timing[name])

    def test_empty(self):
        self.parity({"machines": [], "operations": []}, 32)

    def test_single_operation(self):
        self.parity(problem_for(4, 1, 1), 32)

    def test_arbitrary_dags(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                self.parity(problem_for(seed, 8 + seed * 3, 1 + seed % 7), seed=seed)

    def test_maximum_dimensions(self):
        self.parity(problem_for(61, 256, 256), 64)

    def test_large_dag(self):
        problem = problem_for(61, 1100, 4)
        self.parity(problem, 8)

    def test_maximum_operation_count(self):
        problem = {"machines": [{"id": "m"}], "operations": [
            {"id": f"o{i}", "alternatives": [{"machine": 0, "duration": 1}],
             "predecessors": [i - 1] if i else []} for i in range(MAX_OPERATIONS)]}
        self.parity(problem, 3)

    def test_native_rejects_malformed_binary(self):
        if BACKEND == "cpu":
            self.skipTest("Pure Python reference has no native binary input")
        problem = {"machines": [{"id": "m"}], "operations": [
            {"id": "a", "alternatives": [{"machine": 0, "duration": 1}]},
            {"id": "b", "alternatives": [{"machine": 0, "duration": 2}], "predecessors": [0]}]}
        valid = packed_problem(problem)
        words = list(struct.unpack(f"<{len(valid) // 4}I", valid))
        # Header, counts, predecessor offsets/indices, alternatives, successors.
        invalid = [b"", b"bad", valid[:-4]]
        for offset, value in ((0, 0), (1, 1), (2, MAX_OPERATIONS + 1), (4, 99),
                              (12, 1), (15, 2), (19, 1), (21, 0), (24, 2), (26, 99)):
            changed = words[:]
            changed[offset] = value
            invalid.append(struct.pack(f"<{len(changed)}I", *changed))
        executable = build(BACKEND)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.bin"
            command = [str(executable), str(path)]
            if BACKEND == "metal":
                command.append(str(HERE / "evaluate.h"))
            for payload in invalid:
                with self.subTest(payload=payload.hex()[:40]):
                    path.write_bytes(payload)
                    result = subprocess.run(command, input=b"", capture_output=True, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, b"")
            path.write_bytes(valid)
            for payload in (b"\x01", struct.pack("<I", 1), struct.pack("<I", 1000001)):
                with self.subTest(batch=payload.hex()):
                    result = subprocess.run(command, input=payload, capture_output=True, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, b"")

    def test_u32_time_and_u64_score(self):
        problem = {"machines": [{"id": "m"}], "operations": [
            {"id": "o", "alternatives": [{"machine": 0, "duration": U32_MAX}],
             "predecessors": [], "release": 0, "due": 0, "weight": U32_MAX}]}
        self.parity(problem, 32)

    def test_due_maximum_is_real_due(self):
        problem = problem_for(42, 4, 2)
        for operation in problem["operations"]:
            operation["due"] = U32_MAX
        self.parity(problem, 32)

    def test_rejects_cycles(self):
        problem = problem_for(1, 2, 1)
        problem["operations"][0]["predecessors"] = [1]
        problem["operations"][1]["predecessors"] = [0]
        with self.assertRaisesRegex(ValueError, "cycle"):
            Evaluator(problem, BACKEND)

    def test_rejects_unsupported_and_overflow(self):
        problem = problem_for(2, 2, 1)
        for field in ("unavailable", "setup_times"):
            problem["machines"][0][field] = [{"start": 1, "end": 2}]
            with self.assertRaisesRegex(ValueError, "calendars or setup"):
                validate_problem(problem)
            problem["machines"][0][field] = []
        problem["operations"][0]["release"] = U32_MAX
        with self.assertRaisesRegex(ValueError, "horizon"):
            validate_problem(problem)
        with self.assertRaisesRegex(ValueError, "at most"):
            validate_problem(problem_for(1, MAX_OPERATIONS + 1, 1))

    def test_rejects_invalid_fields(self):
        for field, value in (("release", -1), ("due", U32_MAX + 1), ("weight", True), ("predecessors", [99])):
            problem = problem_for(2, 3, 1)
            problem["operations"][0][field] = value
            with self.assertRaises(ValueError):
                validate_problem(problem)

    def test_search_determinism_and_monotonic_best(self):
        problem = problem_for(129, 25, 4)
        for objective in ("makespan", "tardiness"):
            first = solve(problem, BACKEND, 257, 6, 82, objective)
            second = solve(problem, BACKEND, 257, 6, 82, objective)
            self.assertEqual(first["schedule"], second["schedule"])
            self.assertEqual(first["genome"], second["genome"])
            self.assertEqual(first["metrics"]["evaluated_candidates"], 257 * 6)
            history = first["history"]
            key = ((lambda row: (row["makespan"], row["weighted_tardiness"])) if objective == "makespan"
                   else (lambda row: (row["weighted_tardiness"], row["makespan"])))
            self.assertTrue(all(key(right) <= key(left) for left, right in zip(history, history[1:])))
            check_schedule(problem, first["schedule"])

    def test_seconds_budget_stops_between_batches(self):
        result = solve(problem_for(7, 9, 3), BACKEND, 128, 100000, 1, seconds=0.001)
        self.assertLess(result["metrics"]["generations"], 100000)
        self.assertGreaterEqual(result["metrics"]["generations"], 1)

    def test_seed_projection_never_delays_an_operation(self):
        rng = random.Random(73)
        for seed in range(10):
            problem = problem_for(seed, 19, 4)
            original = decode(problem, random_genome(rng, 19))
            # A feasible seed can contain idle time that append compaction removes.
            for entry in original["operations"]:
                for field in ("setup_start", "start", "end"):
                    entry[field] += 17
            original["makespan"] += 17
            original["weighted_tardiness"] = sum(
                max(0, entry["end"] - problem["operations"][entry["operation"]]["due"])
                * problem["operations"][entry["operation"]].get("weight", 1)
                for entry in original["operations"]
                if problem["operations"][entry["operation"]].get("due") is not None)
            rng.shuffle(original["operations"])
            _, genome, compacted = schedule_to_genome(problem, {"schedule": original, "objective": "makespan"})
            self.assertLessEqual(compacted["makespan"], original["makespan"])
            self.assertLessEqual(compacted["weighted_tardiness"], original["weighted_tardiness"])
            with Evaluator(problem, BACKEND) as evaluator:
                scores, _ = evaluator.evaluate([genome])
            self.assertEqual(scores[0], (compacted["makespan"], compacted["weighted_tardiness"]))

    def test_seed_preservation_determinism_and_native_parity(self):
        problem = problem_for(812, 35, 5)
        initial = decode(problem, random_genome(random.Random(91), 35))
        for objective in ("makespan", "tardiness"):
            expected = solve(problem, "cpu-native", 193, 5, 71, objective, initial_schedule=initial)
            actual = solve(problem, BACKEND, 193, 5, 71, objective, initial_schedule={"schedule": initial})
            repeated = solve(problem, BACKEND, 193, 5, 71, objective, initial_schedule=initial)
            self.assertEqual(actual["schedule"], expected["schedule"])
            self.assertEqual(actual["genome"], expected["genome"])
            self.assertEqual(actual["schedule"], repeated["schedule"])
            score = lambda row: ((row["makespan"], row["weighted_tardiness"]) if objective == "makespan"
                                 else (row["weighted_tardiness"], row["makespan"]))
            self.assertLessEqual(score(actual["schedule"]), score(initial))
            self.assertTrue(all(score(row) <= score(initial) for row in actual["history"]))

    def test_rejects_unknown_constraint_fields(self):
        original = problem_for(7, 3, 2)
        for path, field in (([], "constraints"), (["machines", 0], "capacity"),
                            (["operations", 0], "deadline"), (["operations", 0, "alternatives", 0], "speed")):
            problem = copy.deepcopy(original)
            value = problem
            for part in path:
                value = value[part]
            value[field] = 1
            with self.assertRaisesRegex(ValueError, "unknown fields"):
                validate_problem(problem)
        initial = decode(original, random_genome(random.Random(3), 3))
        for path in ([], ["operations", 0]):
            schedule = copy.deepcopy(initial)
            value = schedule
            for part in path:
                value = value[part]
            value["constraint"] = 1
            with self.assertRaisesRegex(ValueError, "unknown fields"):
                schedule_to_genome(original, schedule)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            path.write_text('{"machines": [], "operations": [], "operations": []}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON field"):
                load_json(path)

    def test_rejects_invalid_seed(self):
        problem = problem_for(7, 3, 2)
        initial = decode(problem, random_genome(random.Random(3), 3))
        for field, value in (("machine", 99), ("start", -1), ("end", 99), ("setup_start", 99)):
            schedule = copy.deepcopy(initial)
            schedule["operations"][0][field] = value
            with self.assertRaises((ValueError, AssertionError)):
                schedule_to_genome(problem, schedule)
        schedule = copy.deepcopy(initial)
        schedule["operations"].pop()
        with self.assertRaises(AssertionError):
            schedule_to_genome(problem, schedule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("metal", "cuda", "cpu-native", "cpu"), default="metal")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    BACKEND = args.backend
    start = time.perf_counter_ns()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BackendTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"backend": BACKEND, "tests_run": result.testsRun, "failures": len(result.failures),
              "errors": len(result.errors), "parity_candidates": BackendTests.candidates,
              "timing": {name: getattr(BackendTests, name) for name in
                         ("native_ns", "kernel_ns", "transfer_ns", "roundtrip_ns")},
              "test_elapsed_ns": time.perf_counter_ns() - start}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    sys.exit(0 if result.wasSuccessful() else 1)
