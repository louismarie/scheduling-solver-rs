# Measurements on December 16, 2026

The accelerator experiments did not demonstrate better solution quality than
continued Rust search. CUDA accelerated the same append-search workload on the
larger T4 cases. Metal was slower than the compiled CPU baseline in these runs.

## Fixed candidate searches

Each backend starts from the same saved Rust schedule and evaluates 30,720
candidates. Native CPU, Metal and CUDA produce identical schedules for each
case. The independent Rust validator checks every result.

| Hardware | Operations | Native C++ CPU, seconds | GPU, seconds | Makespan, both |
|---|---:|---:|---:|---:|
| M1 Max | 100 | 0.318 | 0.548 | 721 |
| M1 Max | 400 | 0.841 | 1.218 | 1,088 |
| M1 Max | 1,000 | 2.272 | 3.341 | 2,143 |
| M1 Max | 2,000 | 6.634 | 7.547 | 3,933 |
| Tesla T4 host | 100 | 0.838 | 0.913 | 721 |
| Tesla T4 host | 400 | 2.013 | 1.969 | 1,088 |
| Tesla T4 host | 1,000 | 6.954 | 4.883 | 2,143 |
| Tesla T4 host | 2,000 | 13.214 | 10.652 | 3,933 |

The M1 Max has 10 CPU cores, 32 GPU cores and 64 GB RAM. Its native baseline
uses 10 CPU threads. The Colab T4 has 15 GiB VRAM and a two-thread CPU host.
CUDA 13.0 and Rust 1.97.1 were used. These are different hosts; do not compare
their absolute times as if only the GPU changed.

Earlier experiments used a slow C++ iostream pipe path. Those apparent Metal
speedups were withdrawn. These results use bulk `fread`/`fwrite`, and report
packing, pipe, native and kernel times separately.

## Continued Rust search control

The Rust continuation search limit is set from GPU elapsed time. Actual process
wall time includes startup and can exceed that limit. The reports retain both;
these controls are approximate time comparisons, not hard deadline guarantees.

For 2,000 operations:

| Host | GPU makespan | GPU seconds | Continued Rust makespan | Rust process seconds |
|---|---:|---:|---:|---:|
| M1 Max / Metal | 3,933 | 7.547 | 3,868 | 8.384 |
| Colab / T4 | 3,933 | 10.652 | 3,928 | 10.710 |

The GPU append decoder and Rust insertion decoder explore different schedules.
Faster candidate evaluation alone does not establish a better scheduling solver.
The Rust CPU path remains the default. GPU paths reject unsupported constraints.

## Initial Rust / CP-SAT sweep

An [earlier CPU sweep](results/2026-12-16-cpu-initial-1s.json) used revision
`28df936`, four workers, three seeds and a one-second search budget. Median
makespans were:

| Case | Rust | Independent CP-SAT model |
|---|---:|---:|
| FT06 | 55 | 55 |
| FT10 | 947 | 940 |
| LA01 | 666 | 666 |
| LA40 | 1,272 | 1,230 |
| Synthetic setup 10×10 | 519 | 559 |

All 30 returned schedules passed the independent Rust checker. Process time
includes startup and is recorded separately from search time. Workstation load
was not controlled. This sweep predates the cached-neighbor implementation and
the additional resource/inventory constraints; it is retained as an initial
observation, not a performance claim about every later revision.

## Mixed-constraint correctness check

The [mixed-constraint report](results/2026-12-16-mixed-crosscheck.json) contains
100 seeded small problems with alternatives, DAGs, releases, setups, calendars,
resource pools and inventory flows. Both objectives were checked. CP-SAT proved
all 200 reference optima; Rust matched 194 with a 2,000-evaluation budget. Every
returned schedule passed the independent checker, and no Rust optimality claim
contradicted the exact reference.

These are small, known-feasible generated instances. This result is not a
large-instance optimality or performance claim.

```sh
python benchmarks/crosscheck.py --cases 100 --seconds .5 --output /tmp/crosscheck.json
```

## Reproduce the GPU search

Sources for these observations: revision `f33131ceb3e3692e833f04817415aeef5f543771`.
The [M1 Max report](results/2026-12-16-m1-max.json) and
[T4 report](results/2026-12-16-t4.json) contain all four cases, hashes, histories,
thread counts and observed control times.

The [saved seed archive](seeds/gpu-v4-seeds.tar.gz) contains only synthetic public
problems and Rust schedules. Generating new time-limited Rust seeds is not
deterministic. Reusing these snapshots makes the candidate search reproducible.

```sh
mkdir -p /tmp/scheduler-seeds
tar -xzf benchmarks/seeds/gpu-v4-seeds.tar.gz -C /tmp/scheduler-seeds
cargo build --release --locked
python3 accelerators/hybrid_benchmark.py --core target/release/scheduling-solver --seed-directory /tmp/scheduler-seeds --backends cpu-native metal --population 1024 --generations 30 --output /tmp/metal-report.json
```

On a CUDA host, use `--backends cpu-native cuda`. Set
`SCHEDULING_CPU_THREADS=2` to reproduce the T4 baseline thread count.

The measured GPU subset excludes calendars, setups, shared resource pools and
inventory balances. See the Rust CPU model for those constraints. No benchmark
here establishes universal speedups, full constraint-solver parity or optimality
of a schedule without an explicit proof.
