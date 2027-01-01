"""Which Vietnamese syllables belong to one word: compounds.json.gz holds 2-3 syllable compounds scored by how strongly they stick together in Wikipedia."""
import gzip, json, re
from pathlib import Path

W = {tuple(k.split()): v for k, v in json.loads(gzip.decompress((Path(__file__).parent / "compounds.json.gz").read_bytes())).items()}


def cut(w):
    """syllables -> for each, True when it is joined to the next one. The split with the highest total score wins."""
    n = len(w)
    best, take = [0] * (n + 1), [1] * n
    for i in range(n - 1, -1, -1):
        best[i] = best[i + 1]
        for k in (2, 3):
            s = W.get(tuple(w[i : i + k])) if i + k <= n else None
            if s is not None and s + best[i + k] >= best[i]:
                best[i], take[i] = s + best[i + k], k
    out, i = [False] * n, 0
    while i < n:
        for q in range(i, i + take[i] - 1):
            out[q] = True
        i += take[i]
    return out


def joints(ids, text, space, punct):
    """Per phoneme: which joint closes its syllable and which one opened it. 0 unknown, 1 inside a compound, 2 between words, 3 punctuation or edge."""
    import numpy as np

    sp = [j for j, x in enumerate(ids) if x == space]
    w, n = text.lower().split(), len(sp) + 1
    if len(w) == n:
        c, k = [], 0
        bare, end = [re.sub(r"[^\w]", "", x) for x in w], [bool(re.search(r"[,.?!]$", x)) for x in w]
        while k < n:
            e = k
            while e < n - 1 and not end[e]:
                e += 1
            c += [1 if x else 2 for x in cut(bare[k : e + 1])[:-1]] + [3]
            k = e + 1
    else:
        c = [3 if ids[j - 1] in punct else 0 for j in sp] + [3]
    out, a = np.zeros((len(ids), 2), np.int64), 0
    for q, e in enumerate(sp + [len(ids) - 1]):
        out[a : e + 1, 0], out[a : e + 1, 1] = c[q], c[q - 1] if q else 3
        a = e + 1
    return out
