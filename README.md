# Rust next to Python

**The same programs written in both languages, checked to give the same answers, then measured.** It shows where Rust really helps an AI search system, and where Python wins.

[![The border between Python and compiled code](docs/poster.jpg)](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/33-the-walk-numpy-cant-help.mp4)

## Results

One core unless noted, Apple M3 Max.

| Job | Python | Rust | |
|---|---|---|---|
| Visible text of 55 reports (284 MB) | 3.7 s tuned, 6.0 s plain | **0.43 s** | identical output, 26 million characters |
| Same, 14 cores | 0.40 s with processes | **0.05 s** | 14 Python threads: 3.76 s |
| One search with permissions, 1M documents | 18.9 ms plain, 1.4 ms Numba | **1.1 ms** | same ten results |
| Compare two vectors in a loop | 8.9 µs | **0.22 µs** | 0.022 µs with SIMD |
| Scan 1M byte vectors | NumPy: 142 ms | **6 ms** | |
| Scan 1M float vectors | **NumPy: 15 ms** | 23 ms | Python wins |
| Groups of 1M documents in memory | lists: 95 MB, **NumPy: 8 MB** | **8 MB** | a tie |
| Python calling the Rust parser | | **0.44 s** | 0.04 s with 14 Python threads |

**In one sentence:** Rust wins when it is your own loop, with your own rules, over many small things. If a fast library call exists, use Python.

## What is inside

| Folder | Contents |
|---|---|
| [`crates/versus`](crates/versus/src) | The Rust side: text, vectors, graph walk, memory |
| [`bench/versus`](bench/versus) | The Python side, and `run.sh`, which measures everything |
| [`bench/versus/pyfast`](bench/versus/pyfast/src/lib.rs) | Rust functions that Python can import, in 56 lines |
| [`bench/versus/mistakes`](bench/versus/mistakes) | Small bugs that run silently in Python and do not compile in Rust |
| [`results.jsonl`](bench/versus/results.jsonl) | Every measured number |

## Try it without any download

Remove secret documents from a list while reading it. Python leaks one of them:

```bash
python3 bench/versus/mistakes/leak.py
```

Rust refuses to compile the same mistake:

```bash
rustc --edition 2021 -o /tmp/leak bench/versus/mistakes/leak.rs
```

## Run the measurements

You need an Apple Silicon Mac, [Rust](https://rustup.rs) 1.88 or newer, [uv](https://docs.astral.sh/uv), and about 10 GB of disk space. `setup.sh` downloads 3.3 GB of data and creates four Python environments, including one without the global lock.

```bash
./setup.sh
```
```bash
bench/versus/run.sh
```

Close other programs first. Results are written to `bench/versus/results.jsonl`.

## Learn more

Seven lessons, about 55 minutes: [29. One loop, two languages](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/29-one-loop-two-languages.mp4) · [30. The parser, written twice](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/30-the-parser-written-twice.mp4) · [31. A million small lists](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/31-a-million-small-lists.mp4) · [32. Fourteen cores, one program](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/32-fourteen-cores-one-program.mp4) · [33. The walk that NumPy can't help](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/33-the-walk-numpy-cant-help.mp4) · [34. Mistakes that don't compile](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/34-mistakes-that-dont-compile.mp4) · [35. Rust inside Python](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/35-rust-inside-python.mp4)
## The whole series

| Repository | What it is |
|---|---|
| [table-aware-chunker](https://github.com/AbhimanyuBhagwati/table-aware-chunker) | Cut documents without separating a number from its meaning |
| [insurance-clause-search](https://github.com/AbhimanyuBhagwati/insurance-clause-search) | Find the right clause from everyday words |
| [permission-aware-vector-search](https://github.com/AbhimanyuBhagwati/permission-aware-vector-search) | Search a million documents, return only what the user may read |
| [resume-ranker-audit](https://github.com/AbhimanyuBhagwati/resume-ranker-audit) | Does a ranker judge fit, or only recognize resumes? |
| [rag-release-gate](https://github.com/AbhimanyuBhagwati/rag-release-gate) | Stop chatbot updates that make answers worse |
| [rust-next-to-python](https://github.com/AbhimanyuBhagwati/rust-next-to-python) | The same programs in both languages, measured |
| [rag-in-rust-course](https://github.com/AbhimanyuBhagwati/rag-in-rust-course) | 46 videos and a handbook that explain all of it |

## About this project

Built by Abhimanyu Bhagwati with an AI coding agent (Claude Code). All timings are from one laptop, an Apple M3 Max with 36 GB; yours will differ.

Code: [MIT](LICENSE). The test data is downloaded from public sources: [SEC filings](https://huggingface.co/datasets/juand-r/ai-sec-10k-filings-since-2020) and [Wikipedia vectors](https://huggingface.co/datasets/maloyan/wikipedia-22-12-en-embeddings-all-MiniLM-L6-v2).
