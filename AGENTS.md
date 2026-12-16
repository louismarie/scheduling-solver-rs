# Contributor instructions

This is a standalone, public scheduling project. Do not copy proprietary source,
private service contracts, credentials, tenant data, private benchmark inputs or
private investigation notes into this repository or its history.

Use only public benchmark instances with provenance or synthetic inputs.
Keep optional accelerator restrictions explicit. Never silently drop a constraint.
Validate every returned schedule independently of the search decoder.
Report FEASIBLE unless a valid lower bound proves the objective optimal.
Keep elapsed time, objective quality, validity and hardware separate in benchmarks.
Do not compare algorithms with different objectives as if they were equivalent.
Do not invent or select favorable speedup numbers.

Run cargo fmt, cargo clippy --all-targets -- -D warnings, cargo test, and the
relevant Python/accelerator checks. No unsafe Rust in the core library.
