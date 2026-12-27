"""Stories and talk with a reading style each, for a teacher that can act (VoxCPM2).

python data/vi/build_styled.py viwikisource-latest-pages-articles.xml.bz2 vi.txt.gz out_dir   # -> out_dir/<voice>/text.jsonl
Sources: Vietnamese Wikisource (out of copyright) and OpenSubtitles, used only as prompts for the teacher, not redistributed.
Each row: raw (what the teacher reads), prompt (how), style (0 plain, 1 story, 2 talk, 3 suspense), text and phonemes (what the student learns).
"""
import gzip, itertools, json, os, random, re, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_passages import NOT, STORY, clean, pages, passages, prep  # noqa: E402
from build_spoken import BAD  # noqa: E402

VOICES = ("ngoc_huyen", "hai_dang")
WANT = {0: 270, 1: 620, 2: 620, 3: 270}  # clips for each voice
FEAR = re.compile(r"\b(?:tối om|tối đen|bóng tối|bóng đen|bóng người|đêm khuya|nửa đêm|rùng mình|lạnh ngắt|lạnh toát|im phăng phắc|lặng ngắt|nín thở|run rẩy|sợ hãi|hoảng|kinh hãi|rón rén|thì thầm|con ma|hồn ma|ma quỷ|chạy đi|cứu tôi|cứu với|nguy rồi|rình|tiếng động|ghê rợn|bất thình lình|thình lình|coi chừng|bóng ma|có ma|tiếng hét|la hét|kinh hoàng|im lặng|trốn đi|suỵt|đừng lại gần)\b", re.I)
SAD = re.compile(r"\b(?:khóc|nước mắt|buồn|đau khổ|đau lòng|thương nhớ|xin lỗi|mồ côi|qua đời|tủi|cô đơn|vĩnh biệt|nức nở)\b", re.I)
GLAD = re.compile(r"\b(?:vui(?! lòng)|mừng|tuyệt|cười|hạnh phúc|hay quá|đẹp quá|cảm ơn|chúc)\b", re.I)
LEWD = re.compile(r"\b(làm tình|trym|chim|bú|cởi|lên giường|ngủ với|trinh|khỏa thân|trần truồng|hôn em|hôn anh|bao cao su|gái gọi|cương|sướng|nứng|dâm|quái quỷ|chết tiệt|khốn nạn|ko|k|dc|hok)\b", re.I)
MAD = re.compile(r"\b(?:im đi|câm|cút|đồ (?:ngốc|tồi|hèn|điên)|tức giận|tức quá|nổi giận|sao dám|thôi đi|đủ rồi|bực|quát|mắng|nói dối|ra khỏi)\b", re.I)


def style(t, talk):
    if FEAR.search(t):
        return 3, "suspenseful storyteller, hushed and tense, then urgent"
    mood = "sad and tender" if SAD.search(t) else "annoyed and heated" if MAD.search(t) else "cheerful and lively" if GLAD.search(t) else ""
    if talk or len(re.findall("[?!]", t)) >= 2:
        return 2, f"natural everyday conversation, {mood or 'lively and expressive'}"
    return 1, f"warm storyteller, {mood or 'expressive'}, natural pauses and breaths"


def talks(path, rnd):
    """Runs of neighbouring subtitle lines, 90-230 characters."""
    good = lambda s: 6 <= len(s) <= 110 and s[0].isupper() and s[-1] in ".?!" and not re.search(r"\.\.|…|ñ|\d|[\"“”\[\]():;/#*♪@]", s) \
        and not BAD.search(s) and not re.search(r"(?<=[a-zà-ỹ,] )[A-ZĐ]", s)
    cur, want = [], 140
    for x in itertools.islice(gzip.open(path, "rt", encoding="utf-8"), None):
        s = re.sub(r"^[-–\s]+", "", x.strip())
        if not s or not good(s):
            cur = []
            continue
        cur.append(s)
        n = sum(map(len, cur)) + len(cur)
        if n > 230 or len(cur) > 7:
            cur = []
        elif n >= want:
            t = " ".join(cur)
            if re.search("[?!]", t) and not LEWD.search(t) and len(set(cur)) == len(cur):
                yield t
            cur, want = [], rnd.randint(90, 200)


def main():
    rnd, story, texts, rows = random.Random(1), set(), [], []
    for title, x in pages(sys.argv[1]):
        cats = " ".join(re.findall(r"\[\[(?:Thể loại|Category):([^\]|]*)", x))
        if STORY.search(cats) and not NOT.search(cats):
            story.add(title.split("/")[0])
        if not (cats and NOT.search(cats)):
            texts.append((title.split("/")[0], x))
    for root, x in texts:
        if root in story:
            paras = [p for p in clean(x).split("\n") if p.strip() and p.strip()[0] not in "=|!{}#:"]
            rows += [(root, p) for p in passages(paras, rnd) if not BAD.search(p) and not re.search(r"\d", p)]
    sub = list(talks(sys.argv[2], rnd))
    rnd.shuffle(sub)
    print(len(rows), "story passages", len(sub), "talks")
    fear = [t for t in sub if FEAR.search(t)][:2500]
    rows = [(r, t, *style(t, False)) for r, t in rows] + [("sub", t, *style(t, True)) for t in fear + [t for t in sub if not FEAR.search(t)][:5000]]
    used = {json.loads(x)["text"] for x in open("runs/vi12/st_heldout.jsonl", encoding="utf-8")}  # test passages stay unseen
    with Pool(8) as p:
        done = p.map(prep, [r[1] for r in rows], chunksize=64)
    pool, seen, per = {k: [] for k in WANT}, set(used), {}
    order = list(range(len(rows)))
    rnd.shuffle(order)
    for i in order:
        (root, raw, k, how), d = rows[i], done[i]
        if d and d[0] not in seen and (root == "sub" or per.get(root, 0) < 900):
            seen.add(d[0])
            per[root] = per.get(root, 0) + 1
            pool[k].append({"raw": re.sub(r"\s+", " ", raw), "prompt": how, "style": k, "text": d[0], "phonemes": d[1], "work": root})
    pool[0] = [{**r, "style": 0, "prompt": ""} for r in pool[1][-2 * WANT[0]:]]  # calm reading of story text
    pool[1] = pool[1][: -2 * WANT[0]]
    print({k: len(v) for k, v in pool.items()})
    for i, v in enumerate(VOICES):
        out = [r for k, n in WANT.items() for r in pool[k][i * n : (i + 1) * n]]
        rnd.shuffle(out)
        os.makedirs(f"{sys.argv[3]}/{v}", exist_ok=True)
        with open(f"{sys.argv[3]}/{v}/text.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": f"vx{i}{j:04d}", **r}, ensure_ascii=False) + "\n" for j, r in enumerate(out))
        print(v, len(out), {k: sum(r["style"] == k for r in out) for k in WANT}, sum(len(r["raw"]) for r in out), "chars")
        for k in WANT:
            for r in [r for r in out if r["style"] == k][:3]:
                print(k, r["prompt"], "|", r["raw"])


if __name__ == "__main__":
    main()
