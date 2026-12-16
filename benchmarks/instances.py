#!/usr/bin/env python3
"""Reproducible public and synthetic scheduling inputs; no service-specific data."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlopen

DATA_REVISION = "7f6805739fcf99737ada0e026e15be6e5a965b0f"
DATA_ROOT = f"https://raw.githubusercontent.com/or-tools/data/{DATA_REVISION}/jobshop"
PUBLIC_CASES = {
    "ft06": 55,
    "ft10": 930,
    "ft20": 1165,
    "la01": 666,
    "la16": 945,
    "la21": 1046,
    "la40": 1222,
    "20_10_01_ta011.txt": None,
    "50_10_01_ta041.txt": None,
    "100_10_01_ta071.txt": None,
}


def machine(index):
    return {"id": f"m{index}", "unavailable": [], "setup_times": []}


def operation(index, alternatives, predecessors, release=0, due=None, weight=1):
    return {
        "id": f"o{index}",
        "alternatives": alternatives,
        "predecessors": predecessors,
        "release": release,
        "due": due,
        "weight": weight,
        "family": None,
    }


def synthetic(jobs, machines, seed=1, alternatives=1, steps=None, releases=False, due_dates=False):
    if jobs < 1 or machines < 1 or not 1 <= alternatives <= machines:
        raise ValueError("positive job/machine counts and 1 <= alternatives <= machines required")
    rng = random.Random(seed)
    operations = []
    steps = machines if steps is None else steps
    if steps < 1:
        raise ValueError("steps must be positive")
    for job in range(jobs):
        route = rng.sample(range(machines), machines)
        release = rng.randrange(0, 100) if releases else 0
        lengths = [rng.randrange(1, 100) for _ in range(steps)]
        due = release + sum(lengths) * 2 if due_dates else None
        previous = None
        for step, length in enumerate(lengths):
            preferred = route[step % machines]
            choices = [preferred] + rng.sample([m for m in range(machines) if m != preferred], alternatives - 1)
            index = len(operations)
            durations = [{"machine": m, "duration": length + (rng.randrange(0, max(2, length // 2)) if a else 0)} for a, m in enumerate(choices)]
            operations.append(operation(index, durations, [] if previous is None else [previous], release, due if step == steps - 1 else None))
            previous = index
    return {"machines": [machine(m) for m in range(machines)], "operations": operations}


def parse_public(text):
    """Parse OR-Tools' integer pair format; Taillard data use a distinct format."""
    lines = text.splitlines()
    for offset, line in enumerate(lines):
        words = line.split()
        if len(words) != 2 or not all(word.isdecimal() for word in words):
            continue
        jobs, machines = map(int, words)
        if jobs < 1 or machines < 1:
            continue
        rows = []
        for row in lines[offset + 1:]:
            values = row.split()
            if not values:
                continue
            if len(values) != 2 * machines or not all(value.isdecimal() for value in values):
                break
            rows.append(list(map(int, values)))
            if len(rows) == jobs:
                break
        if len(rows) != jobs:
            continue
        operations = []
        for row in rows:
            previous = None
            for step in range(machines):
                m, duration = row[2 * step:2 * step + 2]
                if m >= machines or duration < 1:
                    raise ValueError("invalid public instance")
                index = len(operations)
                operations.append(operation(index, [{"machine": m, "duration": duration}], [] if previous is None else [previous]))
                previous = index
        return {"machines": [machine(m) for m in range(machines)], "operations": operations}
    raise ValueError("unsupported public format: expected job/machine counts followed by machine-duration pairs")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--jobs", type=int, required=True)
    generate.add_argument("--machines", type=int, required=True)
    generate.add_argument("--steps", type=int)
    generate.add_argument("--alternatives", type=int, default=1)
    generate.add_argument("--seed", type=int, default=1)
    generate.add_argument("--releases", action="store_true")
    generate.add_argument("--due-dates", action="store_true")
    generate.add_argument("--output", type=Path, required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("names", nargs="+", choices=sorted(PUBLIC_CASES))
    fetch.add_argument("--directory", type=Path, default=Path("benchmarks/instances"))
    args = parser.parse_args()
    if args.command == "generate":
        value = synthetic(args.jobs, args.machines, args.seed, args.alternatives, args.steps, args.releases, args.due_dates)
        write_json(args.output, value)
        print(json.dumps({"path": str(args.output), "operations": len(value["operations"]), "seed": args.seed}))
    else:
        for name in args.names:
            url = f"{DATA_ROOT}/{name}"
            with urlopen(url, timeout=30) as response:
                raw = response.read()
            value = parse_public(raw.decode())
            path = args.directory / f"{name.removesuffix('.txt')}.json"
            write_json(path, value)
            write_json(path.with_suffix(".source.json"), {
                "name": name, "url": url, "revision": DATA_REVISION,
                "sha256": hashlib.sha256(raw).hexdigest(), "license": "Apache-2.0",
                "published_optimum": PUBLIC_CASES[name],
                "note": "Literature optimum is metadata, not a proof emitted by this solver.",
            })
            print(json.dumps({"path": str(path), "operations": len(value["operations"])}))


if __name__ == "__main__":
    main()
