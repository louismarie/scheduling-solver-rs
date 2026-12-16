#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
python3 -m unittest discover -s benchmarks -p 'test_*.py' -v
python3 accelerators/test_gpu.py --backend cpu-native
if [[ "${SCHEDULING_TEST_METAL:-0}" == "1" ]]; then
  python3 accelerators/test_gpu.py --backend metal
fi
