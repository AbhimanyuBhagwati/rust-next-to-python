import subprocess, time, json
def t(*c, k=15):
    subprocess.run(c, capture_output=True); T = []
    for _ in range(k): a = time.perf_counter(); subprocess.run(c, capture_output=True); T.append(time.perf_counter() - a)
    return sorted(T)[k // 2] * 1e3
P = "envs/vs/bin/python"; Q = "envs/py/bin/python"
print(json.dumps(dict(rust=t("target/release/aclsearch", "--help"), python=t(P, "-c", "pass"), numpy=t(P, "-c", "import numpy"), bs4_langchain=t(Q, "-c", "import bs4, langchain_text_splitters"), sentence_transformers=t(Q, "-c", "import sentence_transformers", k=3))))
