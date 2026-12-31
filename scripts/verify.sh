#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
if compgen -G '.github/workflows/*.yml' >/dev/null || compgen -G '.github/workflows/*.yaml' >/dev/null; then
  echo 'Hosted workflows forbidden' >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|target/.*|__pycache__/.*|.*\.(log|dta))$'; then
  echo 'Tracked runner or build artifact' >&2
  exit 1
fi
python=/tmp/sota-venv/bin/python
[[ -x "$python" ]] || python=python3
export RUSTFLAGS="-C target-cpu=native"
export CFLAGS="-O3 -mcpu=native"
if [[ $(uname -m) == x86_64 ]]; then export CFLAGS="-O3 -march=native"; fi
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release --bins
clang $CFLAGS -std=c11 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
"$python" benchmarks/check.py
"$python" benchmarks/run.py "$@"
