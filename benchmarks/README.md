# Reproducible comparisons

Use the same input, objective, time budget and worker count for each comparison.
Report complete schedule validity and objective quality with elapsed time. An
evaluation-throughput number is not an end-to-end solve speedup.

## Instances

```sh
python3 benchmarks/instances.py fetch ft06 ft10 la01 la16
python3 benchmarks/instances.py generate --jobs 100 --machines 10 --seed 1 --output /tmp/j100m10.json
python3 benchmarks/instances.py generate --jobs 50 --machines 10 --alternatives 3 --seed 1 --output /tmp/flexible.json
```

Public instances are fetched from the Apache-2.0 `or-tools/data` repository at a
pinned commit. Each generated JSON instance has a `.source.json` file containing
the exact URL, revision and original SHA-256. Literature optimum values are
reference metadata; they are not solver proofs. The original source is:
<https://github.com/or-tools/data/tree/7f6805739fcf99737ada0e026e15be6e5a965b0f/jobshop>.

## Independent exact comparison

`oracle.py` builds a separate OR-Tools CP-SAT model from the public input. It does
not import the Rust decoder. Install OR-Tools in a separate Python environment,
then run:

```sh
python benchmarks/oracle.py benchmarks/instances/ft06.json --seconds 5 --workers 4 --output /tmp/oracle.json
```

It supports precedence DAGs, alternatives, releases, static shared resource pools, inventory balances, machine unavailability and
sequence-dependent setups. Setups use one depot-rooted circuit per machine and
occupy the machine contiguously with processing. Setup is non-anticipatory: it
starts after the operation release and predecessor completion. The default
objective is makespan.

Fixed inventory quantities use independent reservoir constraints with initial
stock, dated supplies, start consumption and completion production. See the
[OR-Tools reservoir API](https://or-tools.github.io/docs/python/classortools_1_1sat_1_1python_1_1cp__model_1_1CpModel.html).
For `--objective tardiness`, it first minimizes weighted tardiness and only
optimizes makespan after proving the primary optimum. A timed-out primary stage
does not claim lexicographic optimality.

All operations in these comparisons are mandatory. Do not compare their makespan
against a schedule that silently omits difficult operations.

Record the Python and OR-Tools versions, Rust revision, compiler profile, CPU,
GPU, thread count, instance hash, seed, time budget, total process wall time,
construction time, search time, lower bounds and every validity failure.

GPU evaluator comparisons must use the same decoder on CPU and GPU. A GPU append
decoder and a CPU insertion decoder explore different schedules; report their
solution quality separately.
