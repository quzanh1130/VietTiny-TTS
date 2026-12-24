"""Select Vietnamese sentences covering as many tonal syllables as possible.

python data/vi/build_text.py --parquet wiki.parquet --out datasets/vi/text.jsonl --n 3000
"""
import argparse, collections, itertools, json, random, re
from multiprocessing import Pool

VI = "a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
OK = re.compile(rf"[{VI} ,.?!]+")
# Vietnamese syllable: optional onset + vowel nucleus + optional coda.
SYL = re.compile(
    r"(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?"
    r"[aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ]{1,3}"
    r"(ng|nh|ch|[cmnpt])?"
)


def all_vietnamese(t):
    return all(SYL.fullmatch(x) for x in re.findall(rf"[{VI}]+", t))


def spoken():
    """Short conversational lines and questions, which Wikipedia lacks."""
    who = ["anh", "chị", "em", "bạn", "cô", "chú", "bác", "mẹ", "ông"]
    q = ["{} đã ăn cơm chưa?", "{} đang làm gì đấy?", "Khi nào {} mới về nhà?", "{} có khỏe không ạ?",
         "Sao {} lại nghĩ như vậy?", "{} muốn uống trà hay cà phê?", "Cuối tuần này {} có rảnh không?",
         "{} để chìa khóa ở đâu thế?", "Tại sao {} không gọi điện cho tôi?", "{} cần tôi giúp gì không?"]
    s = ["Cảm ơn {} rất nhiều nhé!", "Xin lỗi {}, tôi đến hơi muộn.", "Chúc {} một ngày tốt lành!",
         "Vâng, để tôi hỏi lại {} đã.", "Trời ơi, {} giỏi quá!", "Thôi, {} nghỉ sớm đi.",
         "Đơn hàng của {} đã được giao rồi ạ.", "{} vui lòng chờ máy một chút nhé.",
         "Ừ, tôi cũng nghĩ giống {}.", "Hẹn gặp lại {} vào sáng thứ hai!"]
    return [t.format(w) for t, w in itertools.product(q + s, who)]


_NORM = None


def candidates(doc):
    global _NORM
    from sea_g2p import Normalizer

    _NORM = _NORM or Normalizer()
    got = []
    for s in re.split(r"(?<=[.?!])\s+|\n", doc):
        s = s.strip()
        if not (20 <= len(s) <= 160) or s[-1] not in ".?!" or not s[0].isupper():
            continue
        t = _NORM.normalize(s)
        w = re.findall(rf"[{VI}]+", t)
        if not OK.fullmatch(t) or not 5 <= len(w) <= 28:
            continue
        if not all_vietnamese(t) or "loài này" in t:  # Latin names are read unreliably
            continue
        got.append((t, w))
        if len(got) == 3:  # avoid many near-identical lines from one article
            break
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--append", action="store_true", help="Add n new sentences to an existing --out")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from sea_g2p import G2P, Normalizer

    rng = random.Random(a.seed)
    norm, g2p = Normalizer(), G2P()

    old = [json.loads(x) for x in open(a.out, encoding="utf-8")] if a.append else []
    pool, seen = [], {r["text"] for r in old}
    col = pq.read_table(a.parquet, columns=["text"])["text"]
    # At most ~3 lines per article, so this many articles is plenty for the pool.
    docs = [col[i].as_py()[:4000] for i in rng.sample(range(len(col)), min(len(col), a.pool * 2))]
    with Pool(a.workers) as p:
        for got in p.imap(candidates, docs, chunksize=64):
            for t, w in got:
                if t not in seen:
                    seen.add(t)
                    pool.append((t, w))
            if len(pool) >= a.pool:
                p.terminate()
                break
    print("pool", len(pool))

    conv = [t for t in map(norm.normalize, spoken()) if t not in seen]
    rng.shuffle(conv)
    conv = conv[: a.n // 20]
    count = collections.Counter()
    out = [(t, "spoken") for t in conv]
    for t in conv:
        count.update(re.findall(rf"[{VI}]+", t))
    # Greedy in random blocks: prefer sentences whose syllables are still rare.
    while len(out) < a.n and pool:
        idx = rng.sample(range(len(pool)), min(40, len(pool)))
        k = max(idx, key=lambda j: sum(1 / (1 + count[x]) for x in set(pool[j][1])) / len(pool[j][1]) ** 0.5)
        pool[k], pool[-1] = pool[-1], pool[k]
        t, w = pool.pop()
        out.append((t, "wiki"))
        count.update(w)
    rng.shuffle(out)
    tones = collections.Counter()
    with open(a.out, "a" if a.append else "w", encoding="utf-8") as f:
        for i, (t, src) in enumerate(out, len(old)):
            ph = g2p.convert(t)
            tones.update(c for c in ph if c in "2456ɜ")
            f.write(json.dumps({"id": f"vi{i:06d}", "text": t, "phonemes": ph, "src": src}, ensure_ascii=False) + "\n")
    print("sentences", len(out), "distinct syllables", len(count), "tone marks", dict(tones))


if __name__ == "__main__":
    main()
