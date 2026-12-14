"""1,000,000 Wikipedia paragraphs (all-MiniLM-L6-v2, 384-d) as the corpus; 1,000 other paragraphs as queries."""
import glob, json, struct, numpy as np, pyarrow.parquet as pq
N, Q, D = 1_000_000, 1000, 384
out = open("data/wiki/base.vec", "wb"); out.write(struct.pack("<IIII", 0x56454331, 4, N, D)); n = 0; rest = []; text = open("data/wiki/titles.jsonl", "w")
for f in sorted(glob.glob("data/wiki/*.parquet")):
    for b in pq.ParquetFile(f).iter_batches(50000, columns=["title", "text", "emb"]):
        e = b["emb"].flatten().to_numpy().astype("f4").reshape(-1, D); e /= np.linalg.norm(e, axis=1, keepdims=True); k = min(len(e), N - n)
        if k > 0:
            out.write(e[:k].tobytes()); n += k
            for t, x in zip(b["title"].to_pylist()[:k], b["text"].to_pylist()[:k]): text.write(json.dumps([t, x[:160]]) + "\n")
        if k < len(e): rest.append(e[k:])
r = np.concatenate(rest); q = r[np.random.default_rng(0).choice(len(r), Q, replace=False)]
open("data/wiki/queries.vec", "wb").write(struct.pack("<IIII", 0x56454331, 4, Q, D) + q.tobytes()); print(n, len(r), q.shape, "max |component|", np.abs(q).max(), "99.99th pct", np.quantile(np.abs(q), .9999))
