"""Python without the global lock: what slows 14 threads down? Give every thread its own copy of one shared thing at a time."""
import sys, time, threading, types, re, json
sys.path.insert(0, "bench/versus"); import text as T
T._D = T._load(); n = len(T._D)
def own(*what):
    """A private copy of the parser, with private copies of `what`."""
    if not what: return T.visible_fast
    g = dict(T.__dict__)
    if "sets" in what: g["BLOCK"], g["VOID"] = set(list(T.BLOCK)), set(list(T.VOID))
    if "regex" in what: re.purge(); g["TAG"] = re.compile(r"[^ \n/]*")
    for f in ("style", "unescape", "entity", "visible_fast"): g[f] = types.FunctionType(T.__dict__[f].__code__.replace() if "code" in what else T.__dict__[f].__code__, g, f, T.__dict__[f].__defaults__)
    return g["visible_fast"]
def run(k, *what):
    todo = sorted(range(n), key=lambda i: len(T._D[i])); fs = [own(*what) for _ in range(k)]
    def w(f):
        while True:
            try: i = todo.pop()
            except IndexError: return
            f(T._D[i])
    th = [threading.Thread(target=w, args=(f,)) for f in fs]; t = time.perf_counter(); [x.start() for x in th]; [x.join() for x in th]; return time.perf_counter() - t
for what in [(), ("functions",), ("sets",), ("regex",), ("sets", "regex"), ("sets", "regex", "code")]:
    print(json.dumps(dict(own=what, one=round(run(1, *what), 2), four=round(run(4, *what), 2), fourteen=round(min(run(14, *what) for _ in range(2)), 2))), flush=True)
