# scheduling-solver-rs

A standalone scheduling library and CLI in Rust, with optional Metal and CUDA
population search and an independent CP-SAT comparison/hybrid path.

All inputs and results in this repository are public benchmark data or synthetic.

```sh
cargo build --release --locked
target/release/scheduling-solver solve examples/flexible.json --evaluations 10000 --threads 4 -o /tmp/plan.json
target/release/scheduling-solver check examples/flexible.json /tmp/plan.json
```

## Model and methods

The Rust engine schedules mandatory, nonpreemptive operations on unit-capacity
machines. It accepts a precedence DAG, alternative machines with different
durations, releases, machine unavailability, and sequence-dependent setups.
It minimizes makespan or weighted tardiness with makespan as a tie-breaker.

The CPU decoder inserts operations into machine gaps. Parallel restarts combine
dispatch rules, critical-path mutations, routing changes and perturbations.
An imported valid schedule remains an incumbent even if subsequent search fails
to improve it. Evaluation-limited runs are reproducible across thread counts;
wall-clock limits can change the number of evaluations.

Setup and processing occupy one contiguous machine interval. Setup starts after
release and predecessor completion. Unavailability windows are half-open and must
not overlap. Missing setup transitions cost zero. See [the JSON example](examples/flexible.json).

`check` recomputes feasibility and objective totals independently of the search.
`OPTIMAL` is emitted only when a valid lower bound is attained. Otherwise results
are `FEASIBLE`. Search failure does not prove infeasibility.

## Apple and NVIDIA GPUs

```sh
python3 accelerators/test_gpu.py --backend metal
python3 accelerators/solve.py --backend metal --problem benchmarks/instances/ft10.json --seconds 2 --output /tmp/gpu.json
target/release/scheduling-solver check benchmarks/instances/ft10.json /tmp/gpu.json

# On a CUDA host with nvcc installed:
python3 accelerators/test_gpu.py --backend cuda
python3 accelerators/solve.py --backend cuda --problem benchmarks/instances/ft10.json --seconds 2 --output /tmp/gpu.json
```

The accelerator decoder schedules candidates by appending to machine timelines.
It uses the same heap-based evaluator on Metal, CUDA and native C++ CPU, enabling
comparisons of identical candidate scores. It supports up to 2,048 operations and
256 machines, with DAGs, alternatives, releases and tardiness. It explicitly
rejects machine calendars and setup constraints. Time/score bounds are checked
before execution. These accelerator restrictions do not apply to the Rust CPU
engine. Shader/native compilation is performed on first use.

Run the same workload on a compiled CPU baseline:

```sh
SCHEDULING_CPU_THREADS=4 python3 accelerators/benchmark.py --backends cpu-native metal --operations 100 400 1000 2000 --output /tmp/gpu-bench.json
```

Warm batch throughput, complete-search throughput and solution quality are
different measurements. The append GPU decoder and insertion Rust decoder can
produce different schedules; evaluator throughput is not a solver speedup.

## Optional exact search

Install `ortools==9.15.6755` in a separate Python environment. The independent
model uses intervals, alternative assignments and per-machine circuits for
sequence-dependent setups. The hybrid keeps the Rust incumbent while CP-SAT
searches for an improvement or an optimality proof:

```sh
python scripts/hybrid.py benchmarks/instances/synthetic_setup_10x10.json --heuristic-seconds .25 --exact-seconds 5 --output /tmp/hybrid.json
```

The two stage budgets exclude process startup and exact-model construction;
the result reports actual elapsed time. Every candidate passes the Rust checker.

## Reproduce and verify

[Benchmark commands and provenance](benchmarks/README.md) include public FT/LA
instances, seeded synthetic inputs and a sequential comparison runner.

```sh
./scripts/verify.sh
SCHEDULING_TEST_METAL=1 ./scripts/verify.sh
python benchmarks/run.py benchmarks/instances/ft10.json --seconds 5 --threads 4 --seeds 1 2 3 --output /tmp/comparison
```

The verification script needs a C++17 compiler. Metal needs macOS and the Swift
toolchain; CUDA needs an NVIDIA GPU and nvcc. CI checks Rust and the native CPU
evaluator on Linux and macOS. GPU checks require actual GPU hardware.

## Limits

This is a generic scheduling engine, not a port of an entire constraint solver.
It does not model optional production quantities, material stock balances,
staff qualifications, arbitrary resource capacities or application-specific
constraints. Unsupported fields are errors; translate and validate a model
before using it in an application.

## License

Apache-2.0.
