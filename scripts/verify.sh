#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scheduler_python="${SCHEDULING_PYTHON:-python3}"
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
"$scheduler_python" -m unittest discover -s benchmarks -p 'test_*.py' -v
"$scheduler_python" accelerators/test_gpu.py --backend cpu-native
if [[ "${SCHEDULING_TEST_METAL:-0}" == "1" ]]; then
  "$scheduler_python" accelerators/test_gpu.py --backend metal
fi
