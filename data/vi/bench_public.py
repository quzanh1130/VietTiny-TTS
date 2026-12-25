"""Reading errors on public sentences (FLEURS + VIVOS test sets), heard by Gipformer 1.5: the benchmark in README.md.

python data/vi/bench_public.py pick test.tsv prompts-test.txt.gz > bench.json    # 100 sentences from each set, none sharing text with datasets/
python data/vi/bench_public.py say bench.json out/minh_quan minh_quan            # or fill the folder with <id>.wav from any other TTS
python data/vi/bench_public.py score bench.json gipformer_dir out/minh_quan ...  # needs `pip install sherpa-onnx sea-g2p`

test.tsv: google/fleurs data/vi_vn; prompts-test.txt.gz: AILAB-VNUHCM/vivos; gipformer_dir: g-group-ai-lab/gipformer1.5-68M-rnnt.
A sentence counts at most 100% wrong, so one recognizer hiccup cannot dominate.
"""
import csv, glob, gzip, json, os, random, re, sys, unicodedata
from pathlib import Path

key = lambda s: re.sub(r"[\W_]+", " ", s.lower()).strip()
grams = lambda s: {tuple(w[i : i + 6]) for w in [key(s).split()] for i in range(len(w) - 5)}


def pick(tsv, prompts):
    seen, texts = set(), set()
    for f in glob.glob("datasets/*/**/*.jsonl", recursive=True):
        for line in open(f, encoding="utf-8"):
            t = json.loads(line).get("text", "")
            seen |= grams(t)
            texts.add(key(t))
    fleurs = {}
    for r in csv.reader(open(tsv, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        fleurs.setdefault("f" + r[0], r[2])
    vivos = dict(x.strip().split(" ", 1) for x in gzip.open(prompts, "rt", encoding="utf-8"))
    vivos = {i: t.capitalize() + "." for i, t in vivos.items() if len(t.split()) >= 6}
    rnd, out = random.Random(1), []
    for d in (fleurs, vivos):
        ok = [(i, t) for i, t in d.items() if key(t) not in texts and len(grams(t) & seen) <= 0.3 * max(1, len(grams(t)))]
        rnd.shuffle(ok)
        out += ok[:100]
    json.dump(out, sys.stdout, ensure_ascii=False)


def say(bench, out, voice):
    import soundfile as sf
    from say import VietTiny

    t = VietTiny()
    os.makedirs(out, exist_ok=True)
    for i, s in json.load(open(bench, encoding="utf-8")):
        sf.write(f"{out}/{i}.wav", t.synthesize(s, voice), t.sample_rate)


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def score(bench, model, *dirs):
    import sherpa_onnx
    import soundfile as sf
    from sea_g2p import Normalizer

    norm = Normalizer()
    words = lambda s: re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", norm.normalize(s)).lower()).split()
    asr = sherpa_onnx.OfflineRecognizer.from_transducer(
        **{k: f"{model}/{k}.onnx" for k in ("encoder", "decoder", "joiner")}, tokens=f"{model}/tokens.txt", num_threads=4,
        sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search")
    for d in dirs:
        wrong = total = 0
        for i, t in json.load(open(bench, encoding="utf-8")):
            w, sr = sf.read(f"{d}/{i}.wav", dtype="float32")
            s = asr.create_stream()
            s.accept_waveform(sr, w)
            asr.decode_stream(s)
            r = words(t)
            wrong += min(edits(r, words(s.result.text)), len(r))
            total += len(r)
        print(f"{Path(d).name}: {wrong / total:.1%} of {total} syllables")


if __name__ == "__main__":
    {"pick": pick, "say": say, "score": score}[sys.argv[1]](*sys.argv[2:])
