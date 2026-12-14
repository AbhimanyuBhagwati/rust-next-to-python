#!/bin/bash
# Environments and data for the comparison. Needs uv (https://docs.astral.sh/uv). Safe to run again.
set -eo pipefail
cd "$(dirname "$0")"
get() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; echo "get $2"; curl -fL --retry 5 --progress-bar -o "$2.part" "$1"; mv "$2.part" "$2"; }; }
mkdir -p bench/tmp/versus
uv python install 3.12 3.14 3.14t
[ -d envs/vs ] || { uv venv --python 3.12 envs/vs; uv pip install --python envs/vs/bin/python numpy numba hnswlib lxml beautifulsoup4 maturin pyarrow; }
[ -d envs/free ] || uv venv --python 3.14t envs/free
[ -d envs/p314 ] || uv venv --python 3.14 envs/p314
[ -d envs/py ] || { uv venv --python 3.12 envs/py; uv pip install --python envs/py/bin/python beautifulsoup4 langchain-text-splitters sentence-transformers; }   # only for the start-up times
[ -s data/sec/manifest.json ] || envs/vs/bin/python experiments/fetch_filings.py   # 55 annual reports, 271 MB
B=https://huggingface.co/datasets/maloyan/wikipedia-22-12-en-embeddings-all-MiniLM-L6-v2/resolve/main/data
for f in 00000-of-00145-437d77a320cee9e2 00001-of-00145-beb4b763edbf2d15 00002-of-00145-d5bc0bc683db90c9 00003-of-00145-fa4500dd3923cd20 00004-of-00145-cce7d17c819c388a; do get $B/train-$f.parquet data/wiki/train-$f.parquet; done   # 3.0 GB
[ -s data/wiki/queries.vec ] || envs/vs/bin/python experiments/prepare.py   # writes another 1.7 GB
cargo build --release -p versus -p aclsearch
target/release/versus export
(cd bench/versus/pyfast && CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback VIRTUAL_ENV="$PWD/../../../envs/vs" ../../../envs/vs/bin/maturin develop --release)
echo "ready: bench/versus/run.sh"
