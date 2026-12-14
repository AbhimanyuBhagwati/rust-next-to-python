"""The permission-aware graph walk in Python: plain, batched with NumPy, compiled with Numba. Same files, same answers as Rust."""
import heapq, json, sys, time, numpy as np
D = "bench/tmp/versus/"; NONE = 2**32 - 1
V = np.fromfile(D + "vec.i8", "i1").reshape(-1, 384); NB = np.fromfile(D + "graph.u32", "u4").reshape(-1, 32)
off, allow, doff, deny = (np.fromfile(D + f, t) for f, t in [("off.u32", "u4"), ("allow.u16", "u2"), ("deny_off.u32", "u4"), ("deny.u16", "u2")])
W = json.load(open(D + "work.json"))

def plain(q, entry, ef, can_read):
    """One document at a time, like the Rust version."""
    q = np.array(q, "i4"); seen = {entry}; n = 1
    s = int(V[entry] @ q); best = [(s, entry)] if can_read(entry) else []; todo = [(-s, -entry)]
    while todo:
        s, x = heapq.heappop(todo); s, x = -s, -x
        if len(best) >= ef and s < best[0][0]:
            break
        for y in NB[x].tolist():
            if y == NONE:
                break
            if y in seen:
                continue
            seen.add(y)
            t = int(V[y] @ q); n += 1
            if len(best) < ef or t > best[0][0]:
                heapq.heappush(todo, (-t, -y))
                if can_read(y):
                    heapq.heappush(best, (t, y))
                    if len(best) > ef:
                        heapq.heappop(best)
    return sorted(best, reverse=True), n

def batched(q, entry, ef, can_read):
    """All new neighbours of one document in a single NumPy call. Floats up to 2^24 are exact, so the scores are the same."""
    q = np.array(q, "f4"); seen = {entry}; n = 1
    s = int(V[entry] @ q); best = [(s, entry)] if can_read(entry) else []; todo = [(-s, -entry)]
    while todo:
        s, x = heapq.heappop(todo); s, x = -s, -x
        if len(best) >= ef and s < best[0][0]:
            break
        new = [y for y in NB[x].tolist() if y != NONE and y not in seen]
        if not new:
            continue
        seen.update(new); n += len(new)
        for y, t in zip(new, (V[new].astype("f4") @ q).tolist()):
            t = int(t)
            if len(best) < ef or t > best[0][0]:
                heapq.heappush(todo, (-t, -y))
                if can_read(y):
                    heapq.heappush(best, (t, y))
                    if len(best) > ef:
                        heapq.heappop(best)
    return sorted(best, reverse=True), n

def make_numba():
    import numba as nb
    @nb.njit(nogil=True)
    def dot(a, b):
        s = np.int32(0)
        for i in range(384):
            s += np.int32(a[i]) * np.int32(b[i])
        return s
    @nb.njit(nogil=True)
    def can(u, d, off, allow, doff, deny):
        ok = False
        for i in range(off[d], off[d + 1]):
            ok |= u[allow[i]]
        if ok:
            for i in range(doff[d], doff[d + 1]):
                if u[deny[i]]: return False
        return ok
    @nb.njit(nogil=True)
    def walk(V, NB, off, allow, doff, deny, u, q, entry, ef, seen):
        seen[:] = False; seen[entry] = True; n = 1
        s = dot(V[entry], q); best = [(np.int64(s), np.int64(entry))]
        if not can(u, entry, off, allow, doff, deny): best.pop()
        todo = [(-np.int64(s), -np.int64(entry))]
        while todo:
            s, x = heapq.heappop(todo); s, x = -s, -x
            if len(best) >= ef and s < best[0][0]: break
            for j in range(32):
                y = NB[x, j]
                if y == NONE: break
                if seen[y]: continue
                seen[y] = True
                t = np.int64(dot(V[y], q)); n += 1
                if len(best) < ef or t > best[0][0]:
                    heapq.heappush(todo, (-t, -np.int64(y)))
                    if can(u, y, off, allow, doff, deny):
                        heapq.heappush(best, (t, np.int64(y)))
                        if len(best) > ef: heapq.heappop(best)
        best.sort(reverse=True)
        return best, n
    return walk

if __name__ == "__main__":
    how = sys.argv[1]; few = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    # the natural Python form of the permissions: a tuple of group numbers per document, a set per user
    if how != "numba":
        o, a, do, de = off.tolist(), allow.tolist(), doff.tolist(), deny.tolist()
        A = [tuple(a[o[i]:o[i + 1]]) for i in range(len(o) - 1)]; N = {i: tuple(de[do[i]:do[i + 1]]) for i in range(len(o) - 1) if do[i + 1] > do[i]}
    else:
        w = make_numba(); seen = np.zeros(len(V), bool); t = time.perf_counter(); u0 = np.zeros(1024, bool); w(V, NB, off, allow, doff, deny, u0, np.array(W[0]["q"], "i1"), W[0]["entry"], 10, seen); print(json.dumps(dict(compile_s=time.perf_counter() - t)))
    for s in (1.0, .3, .1, .03):
        ms, cs, same = [], [], 0
        for x in [x for x in W if x["share"] == s][:few]:
            G = set(x["groups"])
            def can_read(d):
                return any(g in G for g in A[d]) and not any(g in G for g in N.get(d, ()))
            def can_fast(d):
                return not G.isdisjoint(A[d]) and (d not in N or G.isdisjoint(N[d]))
            if how == "numba":
                u = np.zeros(1024, bool); u[x["groups"]] = True; q = np.array(x["q"], "i1"); f = lambda: w(V, NB, off, allow, doff, deny, u, q, x["entry"], 100, seen)
            else: f = lambda: dict(plain=plain, batched=batched)[how](x["q"], x["entry"], 100, can_read if how == "plain" else can_fast)
            t = time.perf_counter(); r, n = f(); ms.append((time.perf_counter() - t) * 1e3); cs.append(n); same += [int(z[1]) for z in r[:10]] == x["top"]
        print(json.dumps(dict(lang="python", how=how, share=s, ms=float(np.median(ms)), compared=float(np.median(cs)), same=same, of=len(ms))), flush=True)
