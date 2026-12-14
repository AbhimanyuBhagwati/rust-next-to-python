#!/bin/bash
# Every Rust-and-Python number in lessons 29-35, one program at a time. Needs: target/release/versus export, and the three Python environments.
cd "$(dirname "$0")/../.." || exit 1
set -eo pipefail
V=envs/vs/bin/python; F=envs/free/bin/python; P=envs/p314/bin/python; B=target/release/versus; O=bench/versus/results.jsonl; : > $O
r() { "$@" 2>/dev/null | grep '^{' >> $O; sleep 1; }
r $B dot; r $V bench/versus/dot.py; for i in 1 14; do r $B scan $i; done; r $V bench/versus/dot.py scan
for h in borrow copy full; do r $B text $h 1; done
r $V bench/versus/text.py plain one 1 3; r $V bench/versus/text.py fast one 1 3; r $P bench/versus/text.py fast one 1 3; r $V bench/versus/text.py lxml one 1 3; r $V bench/versus/text.py bs4 one 1 1
for k in 2 4 8 14; do r $B text borrow $k; r $V bench/versus/text.py fast procs $k 3; r $V bench/versus/text.py fast threads $k 3; r $F bench/versus/text.py fast threads $k 3; done
r $F bench/versus/text.py fast threads 1 3; r $F bench/versus/shared.py
for l in lists tuples numpy titles base; do r $V bench/versus/memory.py $l; done; r $B acl nested; r $B acl flat; r $B titles own; r $B titles borrow
for h in plain batched numba; do r $V bench/versus/walk.py $h; done; r $B walk 1; $B walk 14 | tail -1 >> $O; r $V bench/versus/border.py
$V bench/versus/bridge.py | tr -d '\n' >> $O; echo >> $O; r $V bench/versus/start.py
# without optimisation, to show the difference
cargo build -q -p versus 2>/dev/null; for x in dot 'text borrow 1'; do target/debug/versus $x | sed 's/"lang":"rust"/"lang":"rust debug"/' >> $O; done
echo done
