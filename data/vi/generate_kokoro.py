"""American English for the rhythm of all-English sentences: Kokoro reads sentences that the other voices already read.

python data/vi/generate_kokoro.py text test.json                       # pick 750 long and 350 short sentences of datasets/en, none of them in the test set
python data/vi/generate_kokoro.py say kokoro-v1.0.onnx voices-v1.0.bin af_heart   # needs `pip install kokoro-onnx`; then the same with am_michael

test.json: from bench_english.py pick. Afterwards align.py and extract.py as for any other voice. The two become voices 56 and 57 of the
predictor, and `styled_voices.py english` mixes their rhythm into every voice.
"""
import glob, json, os, random, sys

import numpy as np

OUT = os.environ.get("OUT", "datasets/en_kokoro")


def text(test):
    from g2p import G2P

    g, test, rows = G2P("web"), {t.lower() for _, t in json.load(open(test, encoding="utf-8"))}, {}
    for f in sorted(glob.glob("datasets/en/*/text.jsonl")):
        for line in open(f, encoding="utf-8"):
            t = json.loads(line)["text"]
            if t.lower() not in test:
                rows[t] = len(t.split())
    texts = sorted(rows)
    random.Random(5).shuffle(texts)
    pick = [t for t in texts if rows[t] >= 13][:750] + [t for t in texts if 6 <= rows[t] < 13][:350]
    for v in ("af_heart", "am_michael"):
        os.makedirs(f"{OUT}/{v}/wavs", exist_ok=True)
        with open(f"{OUT}/{v}/text.jsonl", "w", encoding="utf-8") as f:
            for i, t in enumerate(pick):
                f.write(json.dumps(dict(id=f"kk{i:05}", text=t, phonemes=" ".join(g(t))), ensure_ascii=False) + "\n")
    print(len(pick), "sentences")


def say(model, voices, v):
    import soundfile as sf
    from kokoro_onnx import Kokoro

    k = Kokoro(model, voices)
    for line in open(f"{OUT}/{v}/text.jsonl", encoding="utf-8"):
        r = json.loads(line)
        p = f"{OUT}/{v}/wavs/{r['id']}.wav"
        if not os.path.exists(p):
            w, sr = k.create(r["phonemes"], voice=v, speed=1.0, lang="en-us", is_phonemes=True)
            sf.write(p, np.asarray(w, np.float32), sr, subtype="PCM_16")


if __name__ == "__main__":
    {"text": text, "say": say}[sys.argv[1]](*sys.argv[2:])
