"""hnswlib is C++. What happens when its inner loop must ask a Python function?"""
import hnswlib, json, time, os, numpy as np
D = "bench/tmp/versus/"; X = np.memmap("data/wiki/base.vec", "f4", "r", 16, (1_000_000, 384)); Q = np.memmap("data/wiki/queries.vec", "f4", "r", 16, (1000, 384))
ix = hnswlib.Index("ip", 384); p = D + "hnswlib.bin"
if os.path.exists(p): ix.load_index(p)
else: ix.init_index(1_000_000, ef_construction=120, M=16); t = time.time(); ix.add_items(X, num_threads=14); print("build", time.time() - t); ix.save_index(p)
ix.set_ef(100); off, allow = np.fromfile(D + "off.u32", "u4").tolist(), np.fromfile(D + "allow.u16", "u2").tolist(); A = [tuple(allow[off[i]:off[i + 1]]) for i in range(1_000_000)]; W = json.load(open(D + "work.json"))
for s in (1.0, .1):
    T = {"none": [], "python": []}; calls = []
    for x in [x for x in W if x["share"] == s]:
        G = set(x["groups"]); c = [0]; q = Q[x["query"]:x["query"] + 1]
        def f(d): return any(g in G for g in A[d])
        def cnt(d): c[0] += 1; return f(d)
        ix.knn_query(q, 10, num_threads=1, filter=cnt); calls.append(c[0])
        for k, kw in (("none", {}), ("python", dict(filter=f))): t = time.perf_counter(); ix.knn_query(q, 10, num_threads=1, **kw); T[k].append((time.perf_counter() - t) * 1e3)
    print(json.dumps(dict(share=s, no_filter_ms=float(np.median(T["none"])), python_filter_ms=float(np.median(T["python"])), calls=float(np.median(calls)))), flush=True)
