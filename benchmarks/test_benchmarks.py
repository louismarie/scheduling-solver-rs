import unittest
from pathlib import Path
from unittest.mock import patch
import importlib.util

from instances import parse_public, synthetic

try:
    import ortools
except ImportError:
    ortools = None


class InstanceTests(unittest.TestCase):
    def test_synthetic_is_reproducible_and_connected(self):
        problem = synthetic(3, 4, seed=7, alternatives=2, releases=True, due_dates=True)
        self.assertEqual(problem, synthetic(3, 4, seed=7, alternatives=2, releases=True, due_dates=True))
        self.assertEqual(len(problem["operations"]), 12)
        for i, operation in enumerate(problem["operations"]):
            self.assertEqual(len(operation["alternatives"]), 2)
            self.assertEqual(operation["predecessors"], [] if i % 4 == 0 else [i - 1])
            self.assertTrue(all(a["duration"] > 0 for a in operation["alternatives"]))
        self.assertTrue(all(problem["operations"][i]["due"] is not None for i in [3, 7, 11]))

    def test_public_parser_preserves_routes(self):
        problem = parse_public("description\n2 2\n0 4 1 2\n1 3 0 1\n")
        self.assertEqual(problem["operations"][3]["predecessors"], [2])
        self.assertEqual(problem["operations"][1]["alternatives"], [{"machine": 1, "duration": 2}])

    def test_invalid_public_machine_rejected(self):
        with self.assertRaises(ValueError):
            parse_public("1 1\n2 3\n")


@unittest.skipIf(ortools is None, "optional OR-Tools dependency absent")
class OracleTests(unittest.TestCase):
    def test_inventory_input_types_and_duplicates_are_rejected(self):
        from oracle import run
        for initial in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                run({"machines": [], "operations": [], "inventories": [{"id": "stock", "initial": initial}]})
        with self.assertRaises(ValueError):
            run({"machines": [], "operations": [], "inventories": [{"id": "stock", "initial": 0}, {"id": "stock", "initial": 0}]})

    def test_inventory_requires_production_before_consumption(self):
        from oracle import run
        import json
        root = Path(__file__).resolve().parents[1]
        problem = json.loads((root / "examples/inventory-bootstrap.json").read_text())
        result = run(problem, seconds=1, workers=1)
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["schedule"]["makespan"], 3)
        self.assertLessEqual(result["schedule"]["operations"][1]["end"], result["schedule"]["operations"][0]["start"])

    def test_shared_resources_limit_distinct_machines(self):
        from oracle import run
        root = Path(__file__).resolve().parents[1]
        import json
        problem = json.loads((root / "examples/resource-pool.json").read_text())
        result = run(problem, seconds=1, workers=1)
        self.assertEqual(result["schedule"]["makespan"], 12)
        self.assertEqual(result["status"], "OPTIMAL")

    def test_lexicographic_stage_preserves_integer_above_float_precision(self):
        from oracle import run
        completion = 2**53 + 1
        op = {"id": "large", "alternatives": [{"machine": 0, "duration": 1}], "release": completion - 1, "due": 0}
        result = run({"machines": [{"id": "m"}], "operations": [op]}, seconds=1, workers=1, objective="tardiness")
        self.assertEqual(result["schedule"]["weighted_tardiness"], completion)
        self.assertEqual(result["status"], "OPTIMAL")

    def test_setup_calendar_and_nonanticipatory_release(self):
        from oracle import run
        machine = {"id": "m", "unavailable": [{"start": 6, "end": 10}], "setup_times": [{"from": None, "to": "a", "duration": 2}, {"from": "a", "to": "b", "duration": 1}]}
        first = {"id": "a", "alternatives": [{"machine": 0, "duration": 3}], "family": "a"}
        second = {"id": "b", "alternatives": [{"machine": 0, "duration": 4}], "release": 8, "predecessors": [0], "family": "b"}
        result = run({"machines": [machine], "operations": [first, second]}, seconds=1, workers=1)
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["schedule"]["makespan"], 15)

    def test_flexible_machine_can_remain_empty_with_setups(self):
        from oracle import run
        machines = [{"id": "m0", "setup_times": [{"from": None, "to": "a", "duration": 20}]}, {"id": "m1"}]
        op = {"id": "a", "alternatives": [{"machine": 0, "duration": 1}, {"machine": 1, "duration": 3}], "family": "a"}
        result = run({"machines": machines, "operations": [op]}, seconds=1, workers=1)
        self.assertEqual(result["schedule"]["makespan"], 3)


@unittest.skipUnless((Path(__file__).resolve().parents[1] / "target/release/scheduling-solver").exists(), "release binary absent")
class HybridTests(unittest.TestCase):
    def module(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("hybrid", root / "scripts/hybrid.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return root, module

    def run_hybrid(self, exact):
        root, module = self.module()
        with patch("oracle.run", side_effect=exact):
            return module.hybrid(root / "benchmarks/instances/ft06.json", root / "target/release/scheduling-solver", heuristic_seconds=.01, exact_seconds=.01, workers=1)

    @unittest.skipIf(ortools is None, "optional OR-Tools dependency absent")
    def test_exact_fallback_solves_without_a_heuristic_seed(self):
        root, module = self.module()
        result = module.hybrid(root / "examples/inventory-bootstrap.json", root / "target/release/scheduling-solver", heuristic_seconds=.01, exact_seconds=1, workers=1, heuristic_evaluations=1)
        self.assertEqual(result["rust"]["status"], "ERROR")
        self.assertEqual(result["selected_stage"], "cp-sat")
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["schedule"]["makespan"], 3)

    @unittest.skipIf(ortools is None, "optional OR-Tools dependency absent")
    def test_exact_infeasibility_is_distinct_from_heuristic_failure(self):
        import json
        import tempfile
        root, module = self.module()
        problem = {"machines": [{"id": "m"}], "inventories": [{"id": "stock", "initial": 0}], "operations": [{"id": "needs-stock", "alternatives": [{"machine": 0, "duration": 1}], "inputs": [{"inventory": 0, "quantity": 1}], "outputs": [{"inventory": 0, "quantity": 1}]}]}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "problem.json"
            path.write_text(json.dumps(problem))
            result = module.hybrid(path, root / "target/release/scheduling-solver", heuristic_seconds=.01, exact_seconds=1, workers=1, heuristic_evaluations=1)
        self.assertEqual(result["status"], "INFEASIBLE")
        self.assertIsNone(result["schedule"])

    def test_exact_failure_preserves_complete_incumbent(self):
        result = self.run_hybrid(ImportError("optional solver unavailable"))
        self.assertTrue(result["valid"])
        self.assertEqual(len(result["schedule"]["operations"]), 36)
        self.assertEqual(result["cp_sat"]["status"], "ERROR")

    def test_invalid_exact_schedule_preserves_complete_incumbent(self):
        def invalid(*args):
            return {"schedule": {"operations": [], "makespan": 0, "weighted_tardiness": 0}, "lex_optimal": True}
        result = self.run_hybrid(invalid)
        self.assertEqual(len(result["schedule"]["operations"]), 36)
        self.assertEqual(result["selected_stage"], "rust")
        self.assertEqual(result["cp_sat"]["status"], "ERROR")


if __name__ == "__main__":
    unittest.main()
