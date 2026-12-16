#!/usr/bin/env python3
"""Check small synthetic mixed-constraint problems against an independent oracle."""
import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path
from oracle import run

ROOT = Path(__file__).resolve().parents[1]
GENERATOR_VERSION = 2


def problem(seed):
    rng = random.Random(seed)
    machines = []
    families = [None, "a", "b", "c"]
    for m in range(rng.randint(1, 3)):
        closures = [{"start": 3, "end": 6}] if rng.randrange(3) == 0 else []
        setups = [{"from": a, "to": b, "duration": rng.randrange(4)} for a in families for b in families[1:]] if rng.randrange(2) else []
        machines.append({"id": f"m{m}", "unavailable": closures, "setup_times": setups})
    resources = [{"id": f"r{r}", "capacity": rng.randint(1, 3)} for r in range(rng.randrange(3))]
    operations = []
    for i in range(rng.randint(2, 8)):
        alternatives = [{"machine": m, "duration": rng.randint(1, 6)} for m in rng.sample(range(len(machines)), rng.randint(1, len(machines)))]
        requirements = [{"resource": r, "amount": rng.randint(1, resources[r]["capacity"])} for r in range(len(resources)) if rng.randrange(2)]
        operations.append({"id": f"o{i}", "alternatives": alternatives, "predecessors": rng.sample(range(i), rng.randint(0, min(i, 2))), "release": rng.randrange(5), "due": rng.randint(4, 20) if rng.randrange(2) else None, "weight": rng.randrange(5), "family": rng.choice(families), "resources": requirements})
    inventories = []
    for k in range(rng.randrange(3)):
        initial = rng.randrange(4)
        supplies = [{"at": 2, "quantity": rng.randint(1, 3)}] if rng.randrange(2) else []
        inventories.append({"id": f"i{k}", "initial": initial, "supplies": supplies})
    available = [i["initial"] + sum(s["quantity"] for s in i["supplies"]) for i in inventories]
    for operation in operations:
        inputs, outputs = [], []
        for i in range(len(inventories)):
            if available[i] and rng.randrange(2):
                quantity = rng.randint(1, min(available[i], 3))
                inputs.append({"inventory": i, "quantity": quantity})
                available[i] -= quantity
            quantity = rng.randrange(4)
            if quantity:
                outputs.append({"inventory": i, "quantity": quantity})
                available[i] += quantity
        operation["inputs"], operation["outputs"] = inputs, outputs
    return {"machines": machines, "operations": operations, "resources": resources, "inventories": inventories}


def execute(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=.5)
    parser.add_argument("--no-resources", action="store_true")
    parser.add_argument("--no-inventories", action="store_true")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/scheduling-solver")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory(prefix="scheduler-crosscheck-") as temporary:
        directory = Path(temporary)
        for index in range(args.cases):
            seed = args.seed + index
            data = problem(seed)
            if args.no_resources:
                data.pop("resources")
                for operation in data["operations"]:
                    operation.pop("resources")
            if args.no_inventories:
                data.pop("inventories")
                for operation in data["operations"]:
                    operation.pop("inputs")
                    operation.pop("outputs")
            instance = directory / "problem.json"
            rust_path = directory / "rust.json"
            exact_path = directory / "exact.json"
            instance.write_text(json.dumps(data))
            for objective in ("makespan", "tardiness"):
                cli_objective = "makespan" if objective == "makespan" else "weighted-tardiness"
                execute([str(args.binary), "solve", str(instance), "--evaluations", "2000", "--threads", "1", "--objective", cli_objective, "-o", str(rust_path)])
                execute([str(args.binary), "check", str(instance), str(rust_path)])
                rust = json.loads(rust_path.read_text())
                exact = run(data, seconds=args.seconds, workers=1, seed=seed, objective=objective)
                if exact["status"] == "INFEASIBLE":
                    raise AssertionError(f"seed {seed}: exact infeasibility contradicts a validated Rust schedule")
                if exact["schedule"] is not None:
                    exact_path.write_text(json.dumps(exact))
                    execute([str(args.binary), "check", str(instance), str(exact_path)])
                def score(schedule):
                    return (schedule["makespan"],) if objective == "makespan" else (schedule["weighted_tardiness"], schedule["makespan"])
                if exact["lex_optimal"] and score(rust["schedule"]) < score(exact["schedule"]):
                    raise AssertionError(f"seed {seed}: Rust beats a claimed exact optimum")
                if rust["status"] == "OPTIMAL" and exact["schedule"] is not None and score(exact["schedule"]) < score(rust["schedule"]):
                    raise AssertionError(f"seed {seed}: Rust optimality claim contradicted")
                rows.append({"seed": seed, "objective": objective, "rust_score": score(rust["schedule"]), "exact_score": score(exact["schedule"]) if exact["schedule"] else None, "exact_status": exact["status"], "valid": True})
            if (index + 1) % 10 == 0:
                print(json.dumps({"cases_completed": index + 1, "validated_searches": len(rows)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cases": rows, "generator_version": GENERATOR_VERSION, "generator_seed": args.seed, "cases_count": args.cases, "resources_enabled": not args.no_resources, "inventories_enabled": not args.no_inventories}, indent=2) + "\n")


if __name__ == "__main__":
    main()
