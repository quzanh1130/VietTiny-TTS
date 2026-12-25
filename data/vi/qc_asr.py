"""Transcribe generated WAVs with Whisper and write per-clip syllable error rate."""
import argparse, json, os, re, unicodedata

import numpy as np
import soundfile as sf
import torch
import torchaudio
from sea_g2p import Normalizer
from transformers import WhisperForConditionalGeneration, WhisperProcessor


NORM = Normalizer()


def words(s):
    s = NORM.normalize(s)  # Whisper writes digits; spell them out like the reference
    return re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", s).lower()).split()


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="datasets/vi")
ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--language", default="vi")
a = ap.parse_args()
name = a.model
proc = WhisperProcessor.from_pretrained(name)
model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float16).cuda().eval()
rows = [json.loads(x) for x in open(f"{a.dir}/text.jsonl", encoding="utf-8")]
rows = [r for r in rows if os.path.exists(f"{a.dir}/wavs/{r['id']}.wav")]
qc = f"{a.dir}/qc.jsonl"
done = {json.loads(x)["id"] for x in open(qc, encoding="utf-8")} if os.path.exists(qc) else set()
rows = [r for r in rows if r["id"] not in done]
rows.sort(key=lambda r: len(r["text"]))
E = N = 0
with open(qc, "a", encoding="utf-8") as f:
    for k in range(0, len(rows), a.batch):
        b = rows[k : k + a.batch]
        x = []
        for r in b:
            w, sr = sf.read(f"{a.dir}/wavs/{r['id']}.wav", dtype="float32")
            x.append(torchaudio.functional.resample(torch.from_numpy(w), sr, 16000).numpy())
        feat = proc(x, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
        with torch.no_grad():
            out = model.generate(feat, language=a.language, task="transcribe", max_new_tokens=100)
        for r, h, w in zip(b, proc.batch_decode(out, skip_special_tokens=True), x):
            ref = words(r["text"])
            e = edits(ref, words(h))
            E += e
            N += len(ref)
            f.write(json.dumps({"id": r["id"], "ser": e / len(ref), "dur": len(w) / 16000, "text": r["text"], "asr": h}, ensure_ascii=False) + "\n")
        if (k // a.batch) % 20 == 0:
            print(f"{k + len(b)}/{len(rows)} SER={E / N:.1%}", flush=True)
print(f"done n={len(rows)} SER={E / max(N, 1):.1%}")
