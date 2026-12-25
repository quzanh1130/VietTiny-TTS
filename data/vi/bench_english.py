"""Reading errors on English sentences (FLEURS en_us test set), heard by Parakeet TDT 0.6B v2: the English column in README.md.

python data/vi/bench_english.py pick test.tsv > english.json          # 100 sentences, none sharing text with datasets/
python data/vi/bench_public.py say english.json out/truc_ly truc_ly   # or fill the folder with <id>.wav from any other TTS
python data/vi/bench_english.py score english.json parakeet_dir out/truc_ly ...   # needs `pip install sherpa-onnx transformers`

parakeet_dir: csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8. A sentence counts at most 100% wrong.
"""
import csv, glob, json, random, sys

from bench_public import edits, grams, key


def pick(tsv):
    d = {}
    for r in csv.reader(open(tsv, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        d.setdefault("e" + r[0], r[2])
    rows = [(i, t) for i, t in sorted(d.items()) if 6 <= len(t.split()) <= 25 and t.isascii() and not any(c.isdigit() for c in t)]
    random.Random(1).shuffle(rows)
    seen, texts = set(), set()
    for f in glob.glob("datasets/en/**/text.jsonl", recursive=True) + glob.glob("datasets/bi_all/train.jsonl"):
        for line in open(f, encoding="utf-8"):
            t = json.loads(line).get("text", "")
            seen |= grams(t)
            texts.add(key(t))
    json.dump([(i, t) for i, t in rows if key(t) not in texts and len(grams(t) & seen) <= 0.3 * max(1, len(grams(t)))][:100], sys.stdout)


def score(bench, model, *dirs):
    import sherpa_onnx
    import soundfile as sf
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    words = lambda s, n=EnglishTextNormalizer({}): n(s).split()
    asr = sherpa_onnx.OfflineRecognizer.from_transducer(
        **{k: f"{model}/{k}.int8.onnx" for k in ("encoder", "decoder", "joiner")}, tokens=f"{model}/tokens.txt", num_threads=4,
        model_type="nemo_transducer")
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
        print(f"{d.rstrip('/').split('/')[-1]}: {wrong / total:.1%} of {total} words")


if __name__ == "__main__":
    {"pick": pick, "score": score}[sys.argv[1]](*sys.argv[2:])
