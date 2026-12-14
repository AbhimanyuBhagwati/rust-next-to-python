"""A million permission lists, and a million titles, in several layouts. One layout per process, so the memory numbers are clean."""
import sys, time, json, resource, gc, numpy as np
D = "bench/tmp/versus/"; how = sys.argv[1]; rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
off, allow = np.fromfile(D + "off.u32", "u4"), np.fromfile(D + "allow.u16", "u2"); n = len(off) - 1; G = set(range(50)); med = lambda f, k=5: sorted(f() for _ in range(k))[k // 2]
def clock(f): t = time.perf_counter(); r = f(); return time.perf_counter() - t, r
if how in ("lists", "tuples"):
    o, a = off.tolist(), allow.tolist(); base = rss(); mk = list if how == "lists" else tuple
    b, A = clock(lambda: [mk(a[o[i]:o[i + 1]]) for i in range(n)]); m = rss() - base
    c = med(lambda: clock(lambda: sum(not G.isdisjoint(x) for x in A))[0]); hits = sum(not G.isdisjoint(x) for x in A); g, _ = clock(gc.collect)
    def kill():
        global A
        A = None
    d, _ = clock(kill)
    one = sys.getsizeof(mk([1, 2]))
    print(json.dumps(dict(lang="python", layout=how, mb=m, build_ms=b * 1e3, check_ms=c * 1e3, gc_ms=g * 1e3, drop_ms=d * 1e3, hits=hits, one_list=one)))
elif how == "numpy":
    u = np.zeros(1024, bool); u[:50] = True
    f = lambda: np.logical_or.reduceat(u[allow], off[:-1]).sum()
    print(json.dumps(dict(lang="python", layout="numpy flat", mb=(off.nbytes + allow.nbytes) / 1e6, check_ms=med(lambda: clock(f)[0], 21) * 1e3, hits=int(f()))))
elif how == "titles":
    t = time.perf_counter(); v = [json.loads(l) for l in open("data/wiki/titles.jsonl", encoding="utf8")]
    print(json.dumps(dict(lang="python", how="json", seconds=time.perf_counter() - t, rss_mb=rss(), n=len(v))))
elif how == "base": print(json.dumps(dict(lang="python", how="empty", rss_mb=rss())))
