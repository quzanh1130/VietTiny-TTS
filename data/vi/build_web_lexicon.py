"""Lexicon for g2p.py and web/g2p.js, read off sea-g2p (Apache 2.0): Vietnamese syllables, common English words, abbreviations.

python data/vi/build_web_lexicon.py subtitles.txt.gz words.tsv 82000 letters.json words.tsv homographs.tsv     # -> web/lexicon.txt.gz

Lines: "word<TAB>phonemes[<TAB>phonemes between English words]"; section 2: "CAPS<TAB>expansion" ("*" = English letter names,
"=" = read as a word); section 3: the sounds letters.onnx puts out (train_letters.py); 4 and 5: see build_words.py and build_homographs.py. Capitals that are not listed are read with Vietnamese letter names.
"""
import collections, gzip, io, itertools, json, os, re, sys, unicodedata
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_english import TERMS  # noqa: E402
from build_text import SYL, VI  # noqa: E402

BRANDS = "|".join("""TikTok YouTube Shopee Lazada Tiki Momo VNPay ViettelPay Vinamilk VinFast Vingroup Viettel VNPT FPT Techcombank Vietcombank Agribank Sacombank
Bamboo Vietjet Samsung iPhone iPad MacBook Xiaomi Oppo Vivo Huawei Sony Toyota Honda Yamaha Hyundai Mercedes Gemini Claude Anthropic OpenAI DeepSeek Llama Nvidia Intel Ryzen
Netflix Disney Pixar Marvel Pokemon Minecraft Roblox Facebook Messenger Viber Skype Wikipedia Ubuntu VietTiny VieNeu Covid Highlands Starbucks Lotteria Jollibee""".split())
TONES = ["", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323"]
ONSETS = ["", *"b c ch d đ g gh gi h k kh l m n ng ngh nh p ph qu r s t th tr v x".split()]
LETTERS = dict(zip("abcdđefghijklmnopqrstuvwxyz", "a bê xê đê đê e ép gờ hát i giây ca lờ mờ nờ ô phê qui rờ ét tê u vê vê_kép ích y dét".split()))
_G = None


CONTRACTIONS = """i'm i've i'll i'd you're you've you'll you'd he's he'll he'd she's she'll she'd it's it'll it'd we're we've we'll we'd they're they've they'll they'd
that's that'll that'd there's there'll there'd here's what's what're what'll what'd who's who're who'll who'd where's where'd when's why's why'd how's how'd let's
don't doesn't didn't isn't aren't wasn't weren't haven't hasn't hadn't won't wouldn't can't couldn't shouldn't mustn't mightn't needn't ain't o'clock y'all ma'am
should've could've would've might've must've o'neill o'brien rock'n'roll""".split()


def tools():
    global _G
    if _G is None:
        from sea_g2p import G2P, Normalizer

        _G = G2P(), Normalizer()
    return _G


def strip_tone(s):
    d = unicodedata.normalize("NFD", s)
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in TONES[1:]))


def toned(rime):
    """All six tones of a toneless rime, in both the old and the new mark positions (hoà/hòa)."""
    v = [i for i, c in enumerate(rime) if strip_tone(c) in "aăâeêioôơuưy"]
    for t in TONES:
        for i in v if t else v[:1]:
            yield unicodedata.normalize("NFC", rime[: i + 1] + t + rime[i + 1 :])


def phones(job):
    w, many = job
    g, _ = tools()
    a = g.convert(f"là {w} nhé").split(" ")[1:-1]
    b = g.convert(f"with {w} street").split(" ")[1:-1]
    if not a or not a[0] or (len(a) > 1 and not many):
        return w, None, None
    a, b = " ".join(a), " ".join(b)
    return w, a.replace("ˈɛʐəː2", "ɹˈəː2"), b if len(b.split(" ")) == len(a.split(" ")) and b != a else None


def caps(w):
    _, n = tools()
    o = n.normalize(f"anh {w} em")[4:-3]
    low = w.lower()
    if o == low:
        return w, "="
    if o == f"<en>{' '.join(low)}</en>":
        return w, "*"
    return w, None if o == " ".join(LETTERS[c].replace("_", " ") for c in low) else o


def main():
    subs, english, top = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seen = collections.Counter()
    for line in itertools.islice(gzip.open(subs, "rt", encoding="utf-8"), 1_500_000):
        seen.update(re.findall(rf"[{VI}]+", line.lower()))
    rows = [r for f in ("datasets/vi_all2/train.jsonl",) for r in map(json.loads, open(f, encoding="utf-8"))]
    for r in rows:
        seen.update({w: 5 for w in re.findall(rf"[{VI}]+", r["text"].lower())})
    rimes = collections.Counter()
    for w, c in seen.items():
        if SYL.fullmatch(w) and strip_tone(w) != w:  # a tone mark: surely Vietnamese
            s = strip_tone(w)
            o = max((o for o in ONSETS if s.startswith(o) and len(s) > len(o)), key=len)
            rimes[s[len(o) :]] += c
    rimes = [r for r, c in rimes.items() if c >= 3]
    syl = {o + t for o in ONSETS for r in rimes for t in toned(r) if SYL.fullmatch(o + t)}
    en = [w for w in (x.split("\t")[0].strip() for x in open(english, encoding="utf-8")) if len(w) > 1 or w in "ai"][:top]
    extra = {w for r in rows for w in re.findall(r"[a-z]+", r["text"].lower()) if len(w) > 1} | {w for w, c in seen.items() if c >= 300}
    words = sorted(syl | set(en) | extra | set(LETTERS))
    print("rimes", len(rimes), "syllables", len(syl), "English", len(en), "words", len(words))
    n = tools()[1]
    terms = json.dumps(TERMS).replace("\\n", "|") + "|" + BRANDS
    extra |= {w for x in terms.split("|") for y in (x, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", x)) for w in re.findall(r"[a-z]{2,}", y.lower() + " " + n.normalize(y))}
    extra |= set(CONTRACTIONS)
    words = sorted(set(words) | extra)
    whole = set(en) | extra  # may come out as several pieces ("gameshow"); odd syllables may not
    A = "ABCDEFGHIJKLMNOPQRSTUVWXYZĐ"
    caps_in = ["".join(x) for k in (2, 3, 4) for x in itertools.product(A, repeat=k)]
    with Pool(6) as p:
        lex = [x for x in p.imap(phones, [(w, w in whole) for w in words], chunksize=500) if x[1]]
        cap = [x for x in p.imap(caps, caps_in, chunksize=4000) if x[1]]
    known = {w for w, *_ in lex}
    # Four capitals that sea-g2p reads as a word are kept only as a rule: "in the lexicon -> word".
    cap = [(w, o) for w, o in cap if not (len(w) == 4 and o == "=")]
    out = "\n".join("\t".join(x for x in r if x) for r in lex) + "\n\n" + "\n".join("\t".join(r) for r in cap) + "\n\n" + "".join(json.load(open(sys.argv[4], encoding="utf-8"))) + "\n"
    # Sections 4 and 5: build_words.py, build_homographs.py
    out += "".join("\n" + open(f, encoding="utf-8").read() for f in sys.argv[5:7])
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as f:
        f.write(out.encode())
    open("web/lexicon.txt.gz", "wb").write(buf.getvalue())
    print("lexicon", len(lex), "with English variant", sum(bool(x[2]) for x in lex), "| capitals", len(cap),
          "| bytes", len(out.encode()), "gz", len(buf.getvalue()), "| four-letter", [x for x in cap if len(x[0]) == 4][:12])
    print("letters", {c: tools()[0].convert(f"<en>{c}</en>") for c in "abcdefghijklmnopqrstuvwxyz"})


if __name__ == "__main__":
    main()
