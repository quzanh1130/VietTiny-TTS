"""Like qc_asr.py (same qc.jsonl), but judged by Gipformer on the CPU: fairer to Central and Southern voices than Whisper.

python data/vi/qc_gipformer.py --model gipformer_dir --dir datasets/vi_vx/quang_son [--limit 20]
"""
import argparse, json, os, re, unicodedata

import sherpa_onnx
import soundfile as sf
from sea_g2p import Normalizer

from data.vi.bench_public import edits

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--dir", required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
norm = Normalizer()
words = lambda s: re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", norm.normalize(s)).lower()).split()  # noqa: E731
asr = sherpa_onnx.OfflineRecognizer.from_transducer(**{k: f"{a.model}/{k}.onnx" for k in ("encoder", "decoder", "joiner")}, tokens=a.model + "/tokens.txt", num_threads=2, sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search")
rows = [json.loads(x) for x in open(f"{a.dir}/text.jsonl", encoding="utf-8")]
rows = [r for r in rows if os.path.exists(f"{a.dir}/wavs/{r['id']}.wav")][: a.limit or None]
wrong = total = 0
out = f"{a.dir}/qc.jsonl" if not a.limit else os.devnull
with open(out + ("" if a.limit else ".tmp"), "w", encoding="utf-8") as f:
    for r in rows:
        w, sr = sf.read(f"{a.dir}/wavs/{r['id']}.wav", dtype="float32")
        s = asr.create_stream()
        s.accept_waveform(sr, w)
        asr.decode_stream(s)
        x, y = words(r["text"]), words(s.result.text)
        k = edits(x, y)
        wrong, total = wrong + k, total + len(x)
        f.write(json.dumps({"id": r["id"], "ser": k / len(x), "dur": len(w) / sr, "text": r["text"], "asr": s.result.text}, ensure_ascii=False) + "\n")
if not a.limit:
    os.replace(out + ".tmp", out)
print(f"done n={len(rows)} SER={wrong / max(total, 1):.1%}")
