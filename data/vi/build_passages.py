"""Passages of 2-5 sentences from old Vietnamese stories, so that the voices learn to read on, not sentence by sentence.

python data/vi/build_passages.py viwikisource-latest-pages-articles.xml.bz2 wiki.parquet     # -> datasets/vi_st/<voice>/text.jsonl
Sources: Vietnamese Wikisource (texts out of copyright) and Wikipedia (CC BY-SA), used only as prompts for the teacher, not redistributed.
"""
import bz2, collections, json, os, random, re, sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_spoken import BAD  # noqa: E402
from build_text import OK, VI, all_vietnamese  # noqa: E402
from voices import VOICES  # noqa: E402

PER_VOICE = 300

STORY = re.compile(r"tiểu thuyết|truyện|cổ tích|trạng|hồi ký|phóng sự|ngụ ngôn|sống mãi|văn học việt nam|tùy bút|bút ký", re.I)
NOT = re.compile(r"thơ|lục bát|bát cú|tứ tuyệt|luật|nghị quyết|lệnh|kinh|song thất|kịch", re.I)
_T = None


def clean(t):
    t = re.sub(r"<!--.*?-->|<ref[^>/]*/>|<ref.*?</ref>|<(poem|math|gallery|table).*?</\1>", "", t, flags=re.S)
    for _ in range(4):
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]|]*)\]\]", r"\1", t)
    return re.sub(r"'{2,}|</?[a-z][^>]*>|&nbsp;|\[https?[^\]]*\]", " ", t)


def pages(path):
    ns = title = text = None
    for _, e in ET.iterparse(bz2.open(path)):
        k = e.tag.rsplit("}", 1)[-1]
        if k == "title":
            title = e.text
        elif k == "ns":
            ns = e.text
        elif k == "text":
            text = e.text or ""
        elif k == "page":
            if ns in ("0", "104"):
                yield title, text
            e.clear()


def passages(paras, rnd):
    """Runs of consecutive sentences, 110-250 characters; dialogue lines join their neighbours."""
    out, cur = [], []
    want = rnd.randint(130, 240)
    for p in paras:
        for s in re.findall(r"[^.!?…]+[.!?…]+[\"”»]?", p):
            s = re.sub(r"\s+", " ", s).strip(" \"“”«»–—-*:")
            if len(s) < 6 or not re.search(r"[.!?…]", s):
                cur = []
                continue
            cur.append(s)
            n = sum(map(len, cur)) + len(cur)
            if n > 250:
                cur = [s] if len(s) < 200 else []
            elif n >= want:
                if 2 <= len(cur) <= 5:
                    out.append(" ".join(cur))
                cur, want = [], rnd.randint(130, 240)
    return out


def prep(s):
    global _T
    if _T is None:
        from sea_g2p import G2P, Normalizer

        _T = Normalizer(), G2P()
    s = re.sub(r"\s*[…]+|\.{2,}", ".", s.replace(";", ",").replace(" – ", ", ").replace(" - ", ", ").replace(":", ","))
    t = re.sub(r"([.!?]),|,([.!?])", r"\1\2", _T[0].normalize(s))
    n = len(re.findall(rf"[{VI}]+", t))
    if not OK.fullmatch(t) or not 22 <= n <= 62 or not all_vietnamese(t) or len(re.findall(r"[.!?]", t)) < 2:
        return None
    return t, _T[1].convert(t)


def main():
    rnd, seen, rows, per = random.Random(0), set(), [], collections.Counter()
    story, texts = set(), []
    for title, x in pages(sys.argv[1]):
        cats = " ".join(re.findall(r"\[\[(?:Thể loại|Category):([^\]|]*)", x))
        root = title.split("/")[0]
        if STORY.search(cats) and not NOT.search(cats):
            story.add(root)
        if not (cats and NOT.search(cats)):
            texts.append((root, x))
    for root, x in texts:
        if root in story:
            paras = [p for p in clean(x).split("\n") if p.strip() and p.strip()[0] not in "=|!{}#:"]
            for p in passages(paras, rnd):
                if not BAD.search(p) and p not in seen:
                    seen.add(p)
                    rows.append((root, p))
    import pyarrow.parquet as pq

    docs = pq.read_table(sys.argv[2], columns=["text"])["text"].to_pylist()
    rnd.shuffle(docs)
    for d in docs[:6000]:  # one passage from an article, for modern words
        p = [x for x in passages(d.split("\n"), rnd) if not BAD.search(x) and not re.search(r"[()\[\]/]|\d{3}", x)]
        rows += [("wiki", rnd.choice(p))] if p else []
    print(len(story), "works", len(rows), "raw passages")
    with Pool(6) as pool:
        done = pool.map(prep, [p for _, p in rows], chunksize=64)
    good = [(r, d) for (r, _), d in zip(rows, done) if d]
    rnd.shuffle(good)
    out = []
    for r, (t, ph) in good:
        if per[r] < (1500 if r == "wiki" else 700):
            per[r] += 1
            out.append({"id": f"st{len(out):05d}", "text": t, "phonemes": ph, "work": r})
    tales, wiki = ([r for r in out if (r["work"] == "wiki") == w] for w in (False, True))
    for k, slug, *_ in VOICES[1:]:
        r = random.Random(k)
        rows = r.sample(tales, PER_VOICE * 3 // 4) + r.sample(wiki, PER_VOICE // 4)
        r.shuffle(rows)
        os.makedirs(f"datasets/vi_st/{slug}", exist_ok=True)
        with open(f"datasets/vi_st/{slug}/text.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    print(len(out), "passages from", len(per), "works |", per.most_common(12))
    print("\n".join(r["text"] for r in tales[:3] + wiki[:3]))


if __name__ == "__main__":
    main()
