"""Visible text of a web page, in Python. `visible` is the Rust program line by line; `visible_fast` is tuned by hand."""
import glob, json, re, sys, time, threading, html as H
BLOCK = {"p", "div", "li", "tr", "table", "h1", "h2", "h3"}
VOID = {"br", "hr", "img", "meta", "link", "input", "col"}
NAMED = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "nbsp": " "}

def style(tag, cur):
    bold, hide = cur
    i = tag.find("font-weight:")
    if i >= 0:
        bold = tag[i + 12:].lstrip().startswith(("bold", "6", "7", "8", "9"))
    return bold, hide or "display:none" in tag

def entity(n):
    if n.startswith("#"):
        return chr(int(n[1:])) if n[1:].isascii() and n[1:].isdigit() else None
    return NAMED.get(n)

def unescape(t):
    if "&" not in t:
        return t
    out, i = [], 0
    while (j := t.find("&", i)) >= 0:
        out.append(t[i:j])
        e = t.find(";", j)
        c = entity(t[j + 1:e]) if e >= 0 else None
        out.append("&" if c is None else c)
        i = j + 1 if c is None else e + 1
    out.append(t[i:])
    return "".join(out)

def visible(html):
    out, last = [], ""
    stack, cur = [], (False, False)
    chars = bolds = tags = 0
    pos, n = max(html.find("<body"), 0), len(html)
    while pos < n:
        lt = html.find("<", pos)
        if lt < 0:
            lt = n
        if lt > pos and not cur[1]:
            for c in unescape(html[pos:lt]):
                if c.isspace() or c == "​":
                    if last not in ("", " ", "\n"):
                        out.append(" ")
                        last = " "
                else:
                    out.append(c)
                    last = c
                    chars += 1
                    bolds += cur[0]
        if lt == n:
            break
        gt = html.find(">", lt)
        if gt < 0:
            gt = n - 1
        tag = html[lt + 1:gt]
        pos = gt + 1
        tags += 1
        close = tag.startswith("/")
        body = tag[1:] if close else tag
        k = 0
        while k < len(body) and body[k] not in " \n/":
            k += 1
        name = body[:k]
        if not tag.endswith("/") and name not in VOID:
            if not close:
                stack.append((name, cur))
                cur = style(tag, cur)
            else:
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i][0] == name:
                        cur = stack[i][1]
                        del stack[i:]
                        break
        if not cur[1] and name in BLOCK and last not in ("", "\n"):
            out.append("\n")
            last = "\n"
    return "".join(out), chars, bolds, tags

TAG = re.compile(r"[^ \n/]*")
def visible_fast(html):
    """No loop over characters: split, join and regular expressions run in C."""
    out, last = [], ""
    stack, cur, cache = [], (False, False), {}
    chars = bolds = tags = 0
    pos, n, find = max(html.find("<body"), 0), len(html), html.find
    while pos < n:
        lt = find("<", pos)
        if lt < 0:
            lt = n
        if lt > pos and not cur[1]:
            t = html[pos:lt]
            if "&" in t:
                t = unescape(t)
            if "​" in t:
                t = t.replace("​", " ")
            w = t.split()
            if w:
                s = " ".join(w)
                if t[0].isspace() and last not in ("", " ", "\n"):
                    s = " " + s
                k = len(s) - s.count(" ")
                chars += k
                if cur[0]:
                    bolds += k
                if t[-1].isspace():
                    s += " "
                out.append(s)
                last = s[-1]
            elif last not in ("", " ", "\n"):
                out.append(" ")
                last = " "
        if lt == n:
            break
        gt = find(">", lt)
        if gt < 0:
            gt = n - 1
        tag = html[lt + 1:gt]
        pos = gt + 1
        tags += 1
        close = tag[:1] == "/"
        name = TAG.match(tag, 1 if close else 0)[0]
        if tag[-1:] != "/" and name not in VOID:
            if not close:
                stack.append((name, cur))
                key = (tag, cur)
                new = cache.get(key)
                if new is None:
                    new = cache[key] = style(tag, cur)
                cur = new
            else:
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i][0] == name:
                        cur = stack[i][1]
                        del stack[i:]
                        break
        if not cur[1] and name in BLOCK and last not in ("", "\n"):
            out.append("\n")
            last = "\n"
    return "".join(out), chars, bolds, tags

def visible_bs4(html):
    from bs4 import BeautifulSoup
    t = BeautifulSoup(html, "lxml").get_text(" ")
    return t, len(t), 0, 0
def visible_lxml(html):
    from lxml import html as L
    t = L.fromstring(html.encode()).text_content()
    return t, len(t), 0, 0
F = dict(plain=visible, fast=visible_fast, bs4=visible_bs4, lxml=visible_lxml)
_D = None
def _load():
    return [open(p, encoding="utf8", newline="").read() for p in sorted(glob.glob("data/sec/*.htm"))]
def _one(a):
    how, i = a
    return F[how](_D[i])
def _path(a):
    """A worker process reads the file itself, and sends the result back."""
    how, p = a
    return F[how](open(p, encoding="utf8", newline="").read())
def _work(how, todo, res):
    while True:
        try: i = todo.pop()
        except IndexError: return
        res[i] = F[how](_D[i])

if __name__ == "__main__":
    how, mode, k, reps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    _D = _load(); mb = sum(len(d.encode()) for d in _D) / 1e6; T = []
    for _ in range(reps):
        order = sorted(range(len(_D)), key=lambda i: len(_D[i]))
        if mode == "one":
            t = time.perf_counter(); r = [F[how](d) for d in _D]; T.append(time.perf_counter() - t)
        elif mode == "threads":
            res = [None] * len(_D); th = [threading.Thread(target=_work, args=(how, order, res)) for _ in range(k)]
            t = time.perf_counter(); [x.start() for x in th]; [x.join() for x in th]; T.append(time.perf_counter() - t); r = res
        else:
            import multiprocessing as mp
            ps = sorted(glob.glob("data/sec/*.htm"), key=lambda p: -__import__("os").path.getsize(p))
            with mp.get_context("spawn").Pool(k) as pool:
                pool.map(int, range(k * 4))  # workers are up before the clock starts
                t = time.perf_counter(); r = pool.map(_path, [(how, p) for p in ps], chunksize=1); T.append(time.perf_counter() - t)
    s = sorted(T)[len(T) // 2]
    if len(sys.argv) > 5: open(f"bench/tmp/versus/py_{how}.txt", "w", newline="").write("\n=====\n".join(x[0] for x in r))
    print(json.dumps(dict(lang="python", version=sys.version.split()[0] + ("t" if not getattr(sys, "_is_gil_enabled", lambda: True)() else ""), how=how, mode=mode, workers=k, mb=mb, seconds=s, mb_per_s=mb / s, chars=sum(x[1] for x in r), bold=sum(x[2] for x in r), tags=sum(x[3] for x in r), text_len=sum(len(x[0]) for x in r))))
