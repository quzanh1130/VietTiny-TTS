"""Syllable error rate (Whisper turbo) of a VietTiny checkpoint, or of a folder of WAVs, on fixed sentences.

python data/vi/evaluate.py --ckpt runs/vi/s3/checkpoints/v03_s3_latest.pt --out runs/vi/eval/s3
python data/vi/evaluate.py --wav-dir some/folder          # files named <id>.wav
"""
import argparse, json, os, sys, time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from sea_g2p import G2P, Normalizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float16 if DEV == "cuda" else torch.float32

EXTRA = ["Xin chào các bạn, hôm nay trời đẹp quá.",
         "Đơn hàng của bạn sẽ được giao vào sáng thứ ba, vui lòng để ý điện thoại.",
         "Các nhà khoa học phát hiện sông băng cổ đã tan chảy suốt hàng nghìn năm.",
         "Trí tuệ nhân tạo đang thay đổi cách con người làm việc và học tập.",
         "Cửa hàng mở cửa từ tám giờ sáng đến chín giờ tối mỗi ngày."]


def sentences(d="datasets/vi"):
    rows = [json.loads(x) for x in open(f"{d}/heldout.jsonl", encoding="utf-8")]
    return [(r["id"], r["text"]) for r in rows] + [(f"x{i}", t) for i, t in enumerate(EXTRA)]


def synth(ckpt, voc_ckpt, out, d="datasets/vi", device="cpu"):
    sys.path.insert(0, "src")
    from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    v = torch.load(voc_ckpt, map_location="cpu", weights_only=False) if voc_ckpt else c
    p = ChotuV03Predictor(c.get("predictor_config") or c.get("model_config")).eval()
    p.load_state_dict(c.get("predictor_state_dict") or c["model_state_dict"])
    voc = ChotuV03Vocoder(v["vocoder_config"]).eval()
    voc.load_state_dict(v["vocoder_state_dict"])
    vocab = json.load(open(f"{d}/vocab.json", encoding="utf-8"))
    n, g = Normalizer(), G2P()
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(4)
    t0 = dur = 0
    t0 = time.time()
    for i, t in sentences(d):
        ids = [0] + [vocab[x] for x in g.convert(n.normalize(t)) if x in vocab] + [0]
        vec = p.voice_table[:1]
        with torch.inference_mode():
            _, lf0, voi, mcep, bap, lat, en = p.infer_from_voice(torch.tensor([ids]), vec)
            w = voc(lf0, voi, mcep, bap, lat, en, vec[:, p.enc_dim :])[0].numpy()
        sf.write(f"{out}/{i}.wav", w, 24000)
        dur += len(w) / 24000
    print(f"synth {dur:.0f}s audio in {time.time() - t0:.1f}s, step {c.get('step')}")


def score(wav_dir, tag):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    m = "openai/whisper-large-v3-turbo"
    proc = WhisperProcessor.from_pretrained(m)
    net = WhisperForConditionalGeneration.from_pretrained(m, dtype=DT).to(DEV).eval()
    import re, unicodedata
    N = Normalizer()
    words = lambda s: re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", N.normalize(s)).lower()).split()

    def edits(a, b):
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            p, d[0] = d[0], i
            for j, y in enumerate(b, 1):
                p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
        return d[-1]

    strip = lambda ws: ["".join(c for c in unicodedata.normalize("NFD", w) if c not in "\u0300\u0301\u0303\u0309\u0323") for w in ws]
    S = [(i, t) for i, t in sentences() if os.path.exists(f"{wav_dir}/{i}.wav")]
    E = Et = T = 0
    ex = []
    for k in range(0, len(S), 16):
        x = []
        for i, _ in S[k : k + 16]:
            w, sr = sf.read(f"{wav_dir}/{i}.wav", dtype="float32")
            x.append(torchaudio.functional.resample(torch.from_numpy(w), sr, 16000).numpy())
        f = proc(x, sampling_rate=16000, return_tensors="pt").input_features.to(DEV, DT)
        with torch.no_grad():
            o = net.generate(f, language="vi", task="transcribe", max_new_tokens=100)
        for (i, t), h in zip(S[k : k + 16], proc.batch_decode(o, skip_special_tokens=True)):
            r, h2 = words(t), words(h)
            E += edits(r, h2)
            Et += edits(strip(r), strip(h2))
            T += len(r)
            ex.append((t, h.strip()))
    print(f"{tag}: SER={E / T:.1%}  ignoring tones={Et / T:.1%}  ({len(S)} sentences, {T} syllables)")
    for t, h in ex[-5:] + ex[:3]:
        print("   ", t, "=>", h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--voc-ckpt", help="Vocoder weights, for predictor-only checkpoints")
    ap.add_argument("--out", default="runs/vi/eval/tmp")
    ap.add_argument("--wav-dir")
    a = ap.parse_args()
    if a.ckpt:
        synth(a.ckpt, a.voc_ckpt, a.out)
    score(a.wav_dir or a.out, a.wav_dir or a.out)
