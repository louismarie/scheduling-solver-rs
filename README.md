# scheduling-solver-rs

A standalone Rust scheduling solver. Development and measurements are in progress.

This repository contains only generic scheduling code and public or synthetic test instances.
Benchmark results will report hardware, time limits, solution validity, and objective values.

## Scope

The initial target is job-shop and flexible job-shop scheduling with precedence constraints,
machine availability, and independently checked schedules. Accelerators are optional.
No claim of optimality is made unless an exact method proves it.

## License

Apache-2.0.
