"""Conversational sentences for every voice, from OpenSubtitles (used only as prompts for the teacher, not redistributed).

python data/vi/build_spoken.py vi.txt.gz 650      # -> datasets/vi_sp/<voice>/text.jsonl
"""
import collections, gzip, itertools, json, os, random, re, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_text import OK, VI, all_vietnamese  # noqa: E402
from voices import VOICES  # noqa: E402

# Coarse, sexual or violent lines are left out.
BAD = re.compile(r"\b(mày|tao|đéo|địt|đụ|lồn|cặc|buồi|đĩ|điếm|cứt|đái|khốn|chó|đồ ngu|giết|chết|hiếp|dâm|tình dục|ma túy|súng|bắn|máu|khỉ gió|mẹ kiếp|chết tiệt|đít|vú|mông)\b", re.I)
_T = None


def prep(s):
    """Raw subtitle line(s) -> (text, phonemes, kind) or None."""
    global _T
    if _T is None:
        from sea_g2p import G2P, Normalizer

        _T = Normalizer(), G2P()
    t = _T[0].normalize(s)
    n = len(re.findall(rf"[{VI}]+", t))
    if not OK.fullmatch(t) or not 4 <= n <= 24 or not all_vietnamese(t):
        return None
    return t, _T[1].convert(t), "ask" if s.endswith("?") else "exclaim" if s.endswith("!") else "say"


def main():
    src, per_voice = sys.argv[1], int(sys.argv[2])
    rng = random.Random(0)
    lines = [re.sub(r"^[-–\s]+", "", x.strip()) for x in itertools.islice(gzip.open(src, "rt", encoding="utf-8"), 0, None, 1)]
    good = lambda s: 8 <= len(s) <= 110 and s[0].isupper() and s[-1] in ".?!" and not s.endswith("..") and s.count(".") <= 2 \
        and "..." not in s and "ñ" not in s and not re.search(r"\d|[\"“”\[\]():;/#*♪@]", s) and not BAD.search(s) \
        and not re.search(r"(?<=[a-zà-ỹ,] )[A-ZĐ]", s)  # a capital mid-sentence is almost always a foreign name
    pool = set()
    for a, b in zip(lines, lines[1:]):
        if a and good(a):
            pool.add(a)
            # Two short lines in a row give pauses and a change of tune inside one clip.
            if b and len(a) < 40 and len(b) < 60 and good(b) and rng.random() < 0.3:
                pool.add(f"{a} {b}")
    pool = sorted(pool)
    rng.shuffle(pool)
    need = per_voice * len(VOICES)
    quota = {"ask": int(need * 0.42), "exclaim": int(need * 0.18), "say": need - int(need * 0.42) - int(need * 0.18)}
    got, seen = collections.defaultdict(list), set()
    with Pool(6) as p:
        for r in p.imap(prep, pool[: need * 25], chunksize=200):
            if r and r[0] not in seen and len(got[r[2]]) < quota[r[2]]:
                seen.add(r[0])
                got[r[2]].append(r)
    rows = [{"id": f"sp{i:05d}", "text": t, "phonemes": p, "kind": k} for i, (t, p, k) in enumerate(x for v in got.values() for x in v)]
    rng.shuffle(rows)
    print({k: len(v) for k, v in got.items()}, "pool", len(pool))
    for k, slug, *_ in VOICES:
        os.makedirs(f"datasets/vi_sp/{slug}", exist_ok=True)
        with open(f"datasets/vi_sp/{slug}/text.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[k :: len(VOICES)])


if __name__ == "__main__":
    main()
