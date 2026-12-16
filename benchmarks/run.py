#!/usr/bin/env python3
"""Sequential, independently validated comparisons on public scheduling inputs."""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(args, timeout):
    start = time.perf_counter()
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    return time.perf_counter() - start


def compare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    environment = dict(platform=platform.system(), architecture=platform.machine(), python=platform.python_version(), logical_cpus=os.cpu_count(), threads=args.threads, seconds=args.seconds, seeds=args.seeds, engines=args.engines)
    environment['revision'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    (args.output / 'environment.json').write_text(json.dumps(environment, indent=2)+'\n')
    rows = []
    for path in args.instances:
        problem = path.resolve()
        for seed in args.seeds:
            for engine in args.engines:
                output = (args.output / f'{path.stem}-{engine}-{seed}.json').resolve()
                row = dict(case=path.stem, sha256=hashlib.sha256(problem.read_bytes()).hexdigest(), engine=engine, seed=seed, budget_seconds=args.seconds)
                try:
                    if engine == 'rust':
                        cmd = [str(args.binary.resolve()), 'solve', str(problem), '--seed', str(seed), '--evaluations', str(args.evaluations), '--threads', str(args.threads), '--time-limit-ms', str(round(args.seconds*1000)), '-o', str(output)]
                    elif engine == 'cp-sat':
                        cmd = [sys.executable, 'benchmarks/oracle.py', str(problem), '--seed', str(seed), '--seconds', str(args.seconds), '--workers', str(args.threads), '--output', str(output)]
                    else:
                        cmd = [sys.executable, 'accelerators/solve.py', '--backend', engine, '--problem', str(problem), '--seed', str(seed), '--seconds', str(args.seconds), '--generations', str(args.generations), '--population', str(args.population), '--output', str(output)]
                    row['process_seconds'] = command(cmd, max(120, args.seconds*5+60))
                    result = json.loads(output.read_text())
                    schedule = result.get('schedule')
                    row['valid'] = False
                    if schedule is not None:
                        command([str(args.binary.resolve()), 'check', str(problem), str(output)], 30)
                        row.update(valid=True, makespan=schedule['makespan'], weighted_tardiness=schedule['weighted_tardiness'], operations=len(schedule['operations']))
                    row['status'] = result.get('status', 'FEASIBLE' if row['valid'] else 'UNKNOWN')
                    row['lower_bound'] = result.get('primary_lower_bound', result.get('lower_bounds', {}).get('makespan'))
                    row['evaluations'] = result.get('evaluations', result.get('metrics', {}).get('evaluated_candidates'))
                except (RuntimeError, subprocess.TimeoutExpired, ValueError, OSError) as error:
                    row.update(valid=False, error=str(error))
                rows.append(row)
                (args.output / 'summary.json').write_text(json.dumps(rows, indent=2)+'\n')
                print(json.dumps(row), flush=True)
    columns = sorted(set().union(*(row.keys() for row in rows)))
    with (args.output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if any(row.get('error') for row in rows):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instances', nargs='+', type=Path)
    parser.add_argument('--binary', type=Path, default=ROOT/'target/release/scheduling-solver')
    parser.add_argument('--engines', nargs='+', choices=['rust', 'cp-sat', 'metal', 'cuda', 'cpu-native'], default=['rust', 'cp-sat'])
    parser.add_argument('--seconds', type=float, default=5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--evaluations', type=int, default=10_000_000)
    parser.add_argument('--generations', type=int, default=100_000)
    parser.add_argument('--population', type=int, default=1024)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0 or args.threads < 1:
        parser.error('seconds and threads must be positive')
    os.environ['SCHEDULING_CPU_THREADS'] = str(args.threads)
    compare(args)


if __name__ == '__main__':
    main()
