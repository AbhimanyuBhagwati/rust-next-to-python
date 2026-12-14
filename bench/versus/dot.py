"""One comparison of 384 numbers, and one question against a million vectors."""
import json, sys, time, math, dis, operator
import numpy as np
def dot(a, b):
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s
def clock(f, k): 
    T = []
    for _ in range(k): t = time.perf_counter(); f(); T.append(time.perf_counter() - t)
    return sorted(T)[k // 2]
X = np.memmap("data/wiki/base.vec", "f4", "r", 16, (1_000_000, 384)); q = np.array(np.memmap("data/wiki/queries.vec", "f4", "r", 16, (1000, 384))[0])
if len(sys.argv) > 1 and sys.argv[1] == "scan":
    F = np.array(X); B = np.fromfile("bench/tmp/versus/vec.i8", "i1").reshape(-1, 384); q8 = np.clip(np.round(q * 363), -127, 127).astype("i1"); q32 = q8.astype("i4")
    print(json.dumps(dict(lang="python", what="scan", f32_ms=clock(lambda: F @ q, 21) * 1e3, i8_ms=clock(lambda: B @ q32, 3) * 1e3))); sys.exit()
V = np.array(X[:1000]); P = V.tolist(); p = q.tolist(); rows = list(V); ns = lambda f, k=21: clock(f, k) * 1e9 / 1000
B = np.clip(np.round(V * 363), -127, 127).astype("i1"); q8 = np.clip(np.round(q * 363), -127, 127).astype("i1"); Bi = B.astype("i4"); qi = q8.astype("i4"); bits = np.packbits(V > 0, axis=1).view("u8"); qb = np.packbits(q > 0).view("u8")
r = dict(lang="python", version=sys.version.split()[0], plain=ns(lambda: [dot(p, v) for v in P]), sumprod=ns(lambda: [math.sumprod(p, v) for v in P]), numpy_one=ns(lambda: [q @ v for v in rows]), numpy_batch=ns(lambda: V @ q, 201), i8_batch=ns(lambda: B @ qi), bits_batch=ns(lambda: np.bitwise_count(bits ^ qb).sum(1), 201), check=dot(p, P[0]))
import numba as nb
@nb.njit
def jd(a, b):
    s = np.float32(0)
    for i in range(len(a)): s += a[i] * b[i]
    return s
@nb.njit(fastmath=True)
def jf(a, b):
    s = np.float32(0)
    for i in range(len(a)): s += a[i] * b[i]
    return s
@nb.njit
def many(M, q): return sum([jd(M[i], q) for i in range(len(M))])
@nb.njit
def manyf(M, q): return sum([jf(M[i], q) for i in range(len(M))])
t = time.perf_counter(); many(V, q); r["numba_compile_s"] = time.perf_counter() - t; manyf(V, q); r["numba"] = ns(lambda: many(V, q), 201); r["numba_fastmath"] = ns(lambda: manyf(V, q), 201)
r["empty_numpy_call"] = None; print(json.dumps(r)); dis.dis(dot, adaptive=True, show_caches=False)
