"""Which Vietnamese syllables belong together ("học sinh"): a unigram table for g2p.py, counted over text split by pyvi (MIT).

python data/vi/build_words.py subtitles.txt.gz words.tsv 20000 [more.txt ...]   # -> "học sinh<TAB>cost" and "học<TAB>cost"
"""
import collections, gzip, itertools, math, os, re, sys, unicodedata
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_text import SYL  # noqa: E402

TOK = re.compile(r"[^\W\d_]+(?:_[^\W\d_]+)*|[^\w\s]")


def split(line):
    from pyvi import ViTokenizer

    line = unicodedata.normalize("NFC", line.strip())
    return [w.lower() for w in TOK.findall(ViTokenizer.tokenize(line)) if w[0].isalpha()] if line else []


def best(syl, cost, unknown=40):
    """Cheapest split of a list of syllables into known words: list of word lengths."""
    n = len(syl)
    b = [(0, 0)] + [None] * n
    for j in range(1, n + 1):
        for k in range(1, min(4, j) + 1):
            c = cost.get(" ".join(syl[j - k : j]), unknown if k == 1 else None)
            if c is not None and (b[j] is None or b[j - k][0] + c < b[j][0]):
                b[j] = (b[j - k][0] + c, k)
    out = []
    while n:
        out.append(b[n][1])
        n -= b[n][1]
    return out[::-1]


def main():
    src, out, top, *more = sys.argv[1:]
    lines = list(itertools.islice(gzip.open(src, "rt", encoding="utf-8"), 0, 1_200_000, 2))
    for f in more:
        lines += open(f, encoding="utf-8").read().split("\n")
    count, test = collections.Counter(), []
    with Pool(6) as p:
        for i, w in enumerate(p.imap(split, lines, chunksize=2000)):
            if i % 200 == 0:
                test.append(w)
            else:
                count.update(w)
    total = sum(count.values())
    joined = [(w, c) for w, c in count.most_common() if "_" in w and w.count("_") < 4 and c >= 5 and all(map(SYL.fullmatch, w.split("_")))][: int(top)]
    single = [(w, c) for w, c in count.most_common() if c >= 5 and SYL.fullmatch(w)]
    cost = {w.replace("_", " "): round(2 * math.log2(total / c)) for w, c in joined + single}
    ends = lambda ls: set(itertools.accumulate(ls))
    hit = got = want = 0
    for w in test:
        syl = " ".join(w).replace("_", " ").split()
        if len(syl) < 2:
            continue
        a = set(range(1, len(syl))) - ends([x.count("_") + 1 for x in w])
        b = set(range(1, len(syl))) - ends(best(syl, cost))
        hit, got, want = hit + len(a & b), got + len(b), want + len(a)
    print(f"{len(lines)} lines, {len(joined)} joined words, {len(single)} syllables | joins against pyvi: precision {hit / got:.1%}, recall {hit / want:.1%}")
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(f"{w}\t{c}\n" for w, c in sorted(cost.items()))


if __name__ == "__main__":
    main()
