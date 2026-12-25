"""English words spelled alike but read in two ways ("I read it yesterday"): a small linear model over the neighbouring words, for g2p.py.

python data/vi/build_homographs.py WikipediaHomographData/data homographs.tsv      # Google, Gorman et al. 2018, Apache 2.0 / CC BY-SA text

Lines: "word<TAB>sounds as a noun or adjective (read: present)<TAB>sounds as a verb (read: past)<TAB>bias", then "feature<TAB>weight".
"""
import collections, csv, glob, re, sys

import numpy as np

EIT = "advocate affiliate aggregate alternate animate appropriate approximate articulate associate coordinate correlate degenerate delegate deliberate duplicate elaborate estimate graduate initiate intimate isolate moderate precipitate predicate separate subordinate syndicate".split()
PAIR = {
    "read": "ɹˈiːd ɹˈɛd", "live": "lˈaɪv lˈɪv", "lives": "lˈaɪvz lˈɪvz", "close": "klˈoʊs klˈoʊz", "use": "jˈuːs jˈuːz", "uses": "jˈuːsᵻz jˈuːzᵻz",
    "record": "ɹˈɛkɚd ɹᵻkˈɔːɹd", "present": "pɹˈɛzənt pɹɪzˈɛnt", "object": "ˈɑːbdʒɛkt əbdʒˈɛkt", "project": "pɹˈɑːdʒɛkt pɹədʒˈɛkt", "contract": "kˈɑːntɹækt kəntɹˈækt",
    "conduct": "kˈɑːndʌkt kəndˈʌkt", "conflict": "kˈɑːnflɪkt kənflˈɪkt", "contest": "kˈɑːntɛst kəntˈɛst", "contrast": "kˈɑːntɹæst kəntɹˈæst", "convert": "kˈɑːnvɜːt kənvˈɜːt",
    "convict": "kˈɑːnvɪkt kənvˈɪkt", "increase": "ˈɪnkɹiːs ɪnkɹˈiːs", "decrease": "dˈiːkɹiːs dᵻkɹˈiːs", "import": "ˈɪmpoːɹt ɪmpˈoːɹt", "export": "ˈɛkspoːɹt ɛkspˈoːɹt",
    "insult": "ˈɪnsʌlt ɪnsˈʌlt", "permit": "pˈɜːmɪt pɚmˈɪt", "produce": "pɹˈoʊduːs pɹədˈuːs", "progress": "pɹˈɑːɡɹɛs pɹəɡɹˈɛs", "protest": "pɹˈoʊtɛst pɹətˈɛst",
    "rebel": "ɹˈɛbəl ɹᵻbˈɛl", "refund": "ɹˈiːfʌnd ɹᵻfˈʌnd", "refuse": "ɹˈɛfjuːs ɹᵻfjˈuːz", "reject": "ɹˈiːdʒɛkt ɹᵻdʒˈɛkt", "subject": "sˈʌbdʒɛkt səbdʒˈɛkt",
    "suspect": "sˈʌspɛkt səspˈɛkt", "transport": "tɹˈænspoːɹt tɹænspˈoːɹt", "upset": "ˈʌpsɛt ʌpsˈɛt", "perfect": "pˈɜːfɛkt pɚfˈɛkt", "house": "hˈaʊs hˈaʊz",
    "excuse": "ɛkskjˈuːs ɛkskjˈuːz", "abuse": "ɐbjˈuːs ɐbjˈuːz", "misuse": "mɪsjˈuːs mɪsjˈuːz", "tear": "tˈɪɹ tˈɛɹ", "wind": "wˈɪnd wˈaɪnd", "extract": "ˈɛkstɹækt ɛkstɹˈækt",
    "insert": "ˈɪnsɜːt ɪnsˈɜːt", "discount": "dˈɪskaʊnt dɪskˈaʊnt", "attribute": "ˈætɹɪbjˌuːt ɐtɹˈɪbjuːt", "addict": "ˈædɪkt ɐdˈɪkt", "content": "kˈɑːntɛnt kəntˈɛnt", "mouth": "mˈaʊθ mˈaʊð",
    "desert": "dˈɛzɚt dᵻzˈɜːt", "console": "kˈɑːnsoʊl kənsˈoʊl",
}
SECOND = {"read": {"read_past"}, "content": {"content_adj-nou-vrb"}}  # which label is the second reading, where it is not simply "verb"


# Too few examples of "read" to learn these: "I've read", "read it yesterday" (* = anywhere in the sentence).
BY_HAND = {f"read:{k}": 40 for k in "ai've awe've ayou've athey've ahave ahas ahad awas awere abeen abe aalready ajust anever ahe ashe *yesterday *ago".split()}
BY_HAND.update({f"content:{k}": 45 for k in "aam ais aare awas awere abe afeel afelt aquite avery anot aseems xwith xto".split()})


def features(before, after):
    """Neighbours: exact words and endings. Same function in g2p.py and web/g2p.js."""
    f = []
    for name, w in (("a", before[-1:]), ("b", before[-2:-1]), ("c", before[-3:-2]), ("x", after[:1]), ("y", after[1:2]), ("z", after[2:3])):
        w = w[0] if w else "^"
        f.append(name + w)
        if len(w) > 4 and name in "abxy":
            f.append(name + "~" + w[-2:])
    return f


def load(part):
    out = []
    for f in glob.glob(f"{sys.argv[1]}/{part}/*.tsv"):
        for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"):
            raw = r["sentence"].encode()
            cut = lambda b: re.findall(r"[a-z]+(?:'[a-z]+)*|[,.?!;:]", b.decode("utf-8", "ignore").lower())
            w = r["homograph"].lower()
            out.append((w, r["wordid"], cut(raw[: int(r["start"])]), cut(raw[int(r["end"]) :])))
    return out


def main():
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression

    train, test = load("train"), load("eval")
    second = lambda w, i: i in SECOND[w] if w in SECOND else i.endswith("_vrb")
    verbs = {w for w, i, *_ in train if i.endswith("_vrb")}
    known = set(PAIR) | set(EIT)
    keys = lambda w, a, b: ["=" + w] + (features(a, b) if w not in SECOND else []) + ([w + ":" + x for x in features(a, b)] if w in known else [])
    train = [r for r in train if r[0] in verbs | known]
    test = [r for r in test if r[0] in known]
    count = collections.Counter(k for w, _, a, b in train for k in keys(w, a, b))
    names = {k: n for n, k in enumerate(k for k, c in count.items() if c >= 2)}

    def matrix(rows):
        i, j, v = [], [], []
        for n, (w, _, a, b) in enumerate(rows):
            for k in keys(w, a, b):
                if k in names:
                    i.append(n), j.append(names[k]), v.append(1.0 if ":" not in k else 0.7)
        return csr_matrix((v, (i, j)), (len(rows), len(names)))

    C = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    y = np.array([second(w, i) for w, i, *_ in train])
    m = LogisticRegression(C=C, l1_ratio=1, solver="liblinear", max_iter=500).fit(matrix(train), y)
    weight = {k: round(10 * m.coef_[0][n] * (1.0 if ":" not in k else 0.7)) for k, n in names.items()}
    base = round(10 * m.intercept_[0])
    weight = {k: v for k, v in weight.items() if v and not (k[0] == "=" and k[1:] not in known)}
    weight = {**weight, **BY_HAND}
    say = lambda w, a, b: base + sum(weight.get(k, 0) for k in [*keys(w, a, b), *(f"{w}:*{x}" for x in {*a, *b})]) > 0
    by = collections.defaultdict(list)
    for w, i, a, b in test:
        by[w].append((say(w, a, b) == second(w, i), second(w, i)))
    n = sum(map(len, by.values()))
    print(f"{len(known)} words, {len(weight)} weights | right on {n} unseen sentences: {sum(o for v in by.values() for o, _ in v) / n:.1%}, "
          f"always the first reading {sum(not s for v in by.values() for _, s in v) / n:.1%}")
    print("weakest", sorted((round(np.mean([o for o, _ in v]), 2), w, len(v)) for w, v in by.items())[:8])
    from sea_g2p import G2P

    g = G2P()
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        for w in sorted(known):
            a, b = PAIR[w].split() if w in PAIR else (None, None)
            if not a:
                p = g.convert(f"with {w} street").split(" ")[1]
                stem = re.sub("(eɪ|ə)t$", "", p)  # "...ət" as a noun, "...eɪt" as a verb
                a, b = stem.rstrip("ˌ") + "ət", stem + "eɪt"
            f.write(f"{w}\t{a}\t{b}\t{base + weight.get('=' + w, 0)}\n")
        f.writelines(f"{k}\t{v}\n" for k, v in sorted(weight.items()) if k[0] != "=")


if __name__ == "__main__":
    main()
