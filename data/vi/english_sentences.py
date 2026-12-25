"""Whole English sentences for every voice, so the model speaks both languages.

python data/vi/english_sentences.py text fleurs_train.tsv eng_sentences.tsv.bz2 300   # -> datasets/en/<voice>/text.jsonl
python data/vi/english_sentences.py gen                                               # VieNeu reads them (resumable)
python data/vi/english_sentences.py merge vi_all3 bi_all                              # add them to a manifest

Sources: google/fleurs en_us train (CC BY 4.0) and Tatoeba (CC BY 2.0 FR); the FLEURS test set is kept for the benchmark.
"""
import bz2, csv, glob, json, os, random, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voices import VOICES  # noqa: E402

load = lambda f: [json.loads(x) for x in open(f, encoding="utf-8")]
BAD = re.compile(r"\b(sex\w*|fuck\w*|shit\w*|bitch\w*|kill\w*|murder\w*|suicid\w*|rap(e|ed|ist)|nazi\w*|hitler|porn\w*|naked|bastard\w*|whore\w*|damn\w*|drunk|Tom|Mary)\b", re.I)


def text(fleurs, tatoeba, n):
    from sea_g2p import G2P, Normalizer

    norm, g2p, vocab = Normalizer(), G2P(), json.load(open("datasets/vi/vocab.json", encoding="utf-8"))
    ok = lambda s, a, b: a <= len(s.split()) <= b and s.isascii() and s[0].isupper() and s[-1] in ".?!" and not BAD.search(s) and not re.search(r'["()\[\]/:;*_]|\.\.', s)
    rng = random.Random(0)
    a = sorted({r[2] for r in csv.reader(open(fleurs, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)})
    b = sorted({x.rstrip("\n").split("\t")[2] for x in bz2.open(tatoeba, "rt", encoding="utf-8")})
    a, b = [s for s in a if ok(s, 5, 26)], [s for s in b if ok(s, 6, 20)]
    ask = [s for s in b if s[-1] != "."]
    for x in (a, b, ask):
        rng.shuffle(x)
    need = n * len(VOICES)
    picked = list(dict.fromkeys(a + ask[: need // 4] + b))[: need * 2]  # every FLEURS sentence, a quarter questions, then the rest
    rows = []
    for s in picked:
        ph = g2p.convert(norm.normalize(s))
        if len(rows) < need and all(c in vocab for c in ph):
            rows.append({"id": f"xx{len(rows):05d}", "text": s, "phonemes": ph})
    rng.shuffle(rows)
    for k, slug, *_ in VOICES:
        os.makedirs(f"datasets/en/{slug}", exist_ok=True)
        with open(f"datasets/en/{slug}/text.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows[k :: len(VOICES)])
    print(len(rows), "sentences; pools", len(a), len(b))


def gen():
    for k, slug, voice, _ in VOICES:
        d = f"datasets/en/{slug}"
        if not os.path.exists(f"{d}/gen.ok"):
            subprocess.run([sys.executable, "data/vi/generate_vieneu.py", "--text", f"{d}/text.jsonl", "--out-dir", d, "--voice", voice, "--batch", "32"], check=True)
            assert len(glob.glob(f"{d}/wavs/*.wav")) >= 0.95 * len(load(f"{d}/text.jsonl")), d
            open(f"{d}/gen.ok", "w").close()


def merge(src, dst):
    os.makedirs(f"datasets/{dst}", exist_ok=True)
    for part in ("train", "heldout"):
        out = load(f"datasets/{src}/{part}.jsonl")
        n = len(out)
        for k, slug, *_ in VOICES:
            out += [{**r, "id": f"{slug}_{r['id']}"} for r in load(f"datasets/en/{slug}/{part}.jsonl")]
        with open(f"datasets/{dst}/{part}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
        print(part, n, "+", len(out) - n, f"{sum(r['n_frames'] for r in out) / 80 / 3600:.1f} h")


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    text(rest[0], rest[1], int(rest[2])) if job == "text" else gen() if job == "gen" else merge(*rest)
