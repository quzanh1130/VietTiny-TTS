"""English words inside Vietnamese speech, as heard by Whisper, plus the plain Vietnamese sentences as a safety check.

python data/vi/english_eval.py joint.pt key=pred.pt [key=pred.pt ...]     # joint.pt supplies the vocoder and its speaker vectors
"""
import json, os, re, sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path[:0] = ["src", "data/vi"]
from chotu_tts.models.neural_vocoder import build_vocoder  # noqa: E402
from chotu_tts.models.v03 import ChotuV03Predictor  # noqa: E402
from sea_g2p import G2P, Normalizer  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

KNOWN = "artificial intelligence machine learning deep speech recognition natural language processing marketing download password online email".split()
NEW = [w for w in json.load(open("datasets/vi_en/unseen.json"))] + ["computer"]
USER = ("Trong quá trình kiểm tra, chúng ta sẽ thử đọc một số thuật ngữ tiếng Anh như Artificial Intelligence, Machine Learning, "
        "Deep Learning, Speech Recognition và Natural Language Processing.")
VI = [json.loads(x)["text"] for x in open("datasets/vi/heldout.jsonl", encoding="utf-8")]
WHO = {"minh_quan": 0, "truc_ly": 1}
JOBS = [("known", w, f"Từ tiếp theo là {w}.") for w in KNOWN] + [("new", w, f"Từ tiếp theo là {w}.") for w in NEW] \
    + [("user", "", USER)] + [("vi", "", t) for t in VI]

norm, g2p = Normalizer(), G2P()
vocab = json.load(open("datasets/vi/vocab.json", encoding="utf-8"))
words = lambda s: re.sub(r"[^\w\s]", " ", norm.normalize(s).lower()).split()
flat = lambda s: re.sub(r"[^a-z]", "", s.lower())


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def main():
    torch.set_num_threads(4)
    j = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    voc = build_vocoder(j["vocoder_config"]).eval()
    voc.load_state_dict(j["vocoder_state_dict"])
    p0 = ChotuV03Predictor(j["predictor_config"])
    p0.load_state_dict(j["predictor_state_dict"])
    name = "openai/whisper-large-v3-turbo"
    proc = WhisperProcessor.from_pretrained(name)
    asr = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float16).cuda().eval()
    for arg in sys.argv[2:]:
        key, ck = arg.split("=")
        c = torch.load(ck, map_location="cpu", weights_only=False)
        p = ChotuV03Predictor(c["model_config"]).eval()
        p.load_state_dict(c["model_state_dict"])
        for who, k in WHO.items():
            out, wavs = f"runs/vi/eval/en_{key}", []
            os.makedirs(out, exist_ok=True)
            with torch.inference_mode():
                for i, (_, _, t) in enumerate(JOBS):
                    x = torch.tensor([[0] + [vocab[c] for c in g2p.convert(norm.normalize(t)) if c in vocab] + [0]])
                    w = voc(*p.infer_from_voice(x, p.voice_table[k : k + 1])[1:], p0.voice_table[k : k + 1, p0.enc_dim :])[0]
                    sf.write(f"{out}/{who}_{i}.wav", np.clip(w.numpy(), -1, 1), 24000)
                    wavs.append(torchaudio.functional.resample(w, 24000, 16000).numpy())
                txt = []
                for i in range(0, len(wavs), 12):
                    f = proc(wavs[i : i + 12], sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
                    txt += proc.batch_decode(asr.generate(f, language="vi", task="transcribe", max_new_tokens=120), skip_special_tokens=True)
            res = {s: [flat(w) in flat(h) for (z, w, _), h in zip(JOBS, txt) if z == s] for s in ("known", "new")}
            pairs = [(words(t), words(h)) for (z, _, t), h in zip(JOBS, txt) if z == "vi"]
            ser = sum(edits(a, b) for a, b in pairs) / sum(len(a) for a, _ in pairs)
            print(f"{key} {who} known {sum(res['known'])}/{len(res['known'])} new {sum(res['new'])}/{len(res['new'])} Vietnamese SER {ser:.1%}")
            print("   user:", next(h for (z, _, _), h in zip(JOBS, txt) if z == "user"))
            print("   missed:", [(w, h.split(" là ")[-1]) for (z, w, _), h in zip(JOBS, txt) if w and flat(w) not in flat(h)], flush=True)


if __name__ == "__main__":
    main()
