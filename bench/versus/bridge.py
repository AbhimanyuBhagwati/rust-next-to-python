"""Our Rust functions, called from Python. What does one call cost, and how much speed survives?"""
import sys, time, json, threading, numpy as np, pyfast
sys.path.insert(0, "bench/versus"); import text as T
med = lambda f, k=5: sorted(f() for _ in range(k))[k // 2]
def clock(f): t = time.perf_counter(); f(); return time.perf_counter() - t
def py_nothing(x): return x
N = range(1_000_000); v = np.ones(384, "f4")
def loop(f):
    for i in N: f(i)
def base():
    for i in N: pass
b = med(lambda: clock(base)); r = dict(call_rust_ns=(med(lambda: clock(lambda: loop(pyfast.nothing))) - b) * 1e3, call_python_ns=(med(lambda: clock(lambda: loop(py_nothing))) - b) * 1e3)
def npd():
    for i in range(100000): np.dot(v, v)
r["np_dot_ns"] = med(lambda: clock(npd)) * 1e4
D = T._load(); want = [T.visible_fast(d)[0] for d in D[:5]]; assert want == [pyfast.visible(d)[0] for d in D[:5]]
r["pages_one_thread_s"] = med(lambda: clock(lambda: [pyfast.visible(d) for d in D]))
def threads(k):
    todo = sorted(D, key=len)
    def w():
        while True:
            try: d = todo.pop()
            except IndexError: return
            pyfast.visible(d)
    th = [threading.Thread(target=w) for _ in range(k)]; [x.start() for x in th]; [x.join() for x in th]
r["pages_14_python_threads_s"] = med(lambda: clock(lambda: threads(14))); r["pages_many_s"] = med(lambda: clock(lambda: pyfast.visible_many(D)))
d = "bench/tmp/versus/"; A = [np.fromfile(d + f, t) for f, t in [("vec.i8", "i1"), ("graph.u32", "u4"), ("off.u32", "u4"), ("allow.u16", "u2"), ("deny_off.u32", "u4"), ("deny.u16", "u2")]]; S = pyfast.Searcher(*A); W = json.load(open(d + "work.json"))
for s in (1.0, .1):
    T_, ok = [], 0
    for x in [x for x in W if x["share"] == s]: q = np.array(x["q"], "i1"); t = time.perf_counter(); o = S.search(q, x["entry"], x["groups"], 10); T_.append(time.perf_counter() - t); ok += [y for _, y in o] == x["top"]
    r[f"search_{s}_ms"] = float(np.median(T_)) * 1e3; r[f"search_{s}_same"] = ok
try: S.search(np.ones(3, "i1"), 0, [1], 10)
except ValueError as e: r["error"] = str(e)
print(json.dumps(r, indent=1))
