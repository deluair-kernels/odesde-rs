#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )) || [[ -n $(git ls-files -- '.github/workflows/*.yml' '.github/workflows/*.yaml') ]]; then
    echo "Hosted workflows are forbidden" >&2
    exit 1
fi
if [[ -n $(git ls-files -- '.status' '.prompt.txt' '.runner.sh' '.run.log' '.events.jsonl' '.last.md' '*.DONE' 'target/*' '*/__pycache__/*') ]]; then
    echo "Tracked runner or build output" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --workspace --release --locked
cargo test --workspace --release --locked
for method in bdf radau esdirk ros2; do
    target/release/odesde-cli "$method" 4 1e-7
done
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv}"
uv run --no-project --python '>=3.11' --with numpy --with scipy python benchmarks/check.py
git diff --check
git diff --cached --check
