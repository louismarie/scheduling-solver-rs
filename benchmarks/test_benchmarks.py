import unittest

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


if __name__ == "__main__":
    unittest.main()
