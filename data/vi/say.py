"""VietTiny-TTS: Vietnamese synthesis with the exported ONNX model.

python data/vi/say.py "Xin chào các bạn!" out.wav [voice] [int8|fp32]     # voices: see voices.py
"""
import json, sys, time
from pathlib import Path

import numpy as np
from sea_g2p import G2P, Normalizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chotu_tts.inference.onnx import OnnxBackend  # noqa: E402

D = ROOT / "models/viettiny"


class VietTiny:
    sample_rate = 24000

    def __init__(self, model="viettiny_int8.onnx", root=D):
        root = Path(root)
        if not (root / model).exists():
            raise FileNotFoundError(f"{root / model} not found: download the weights first, see README.md")
        # The encoder sees up to 160 phonemes ahead, so intonation can follow the end of the sentence.
        self.b = OnnxBackend(root / model, root / "vocab.json", lookahead=160)
        self.vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        self.voices = {f.stem: np.fromfile(f, np.float32)[None] for f in sorted((root / "voices").glob("*.bin"))}
        self.norm, self.g2p = Normalizer(), G2P()

    def stream(self, text, voice="minh_quan"):
        """Yield float32 mono chunks at 24 kHz."""
        if voice not in self.voices:
            raise ValueError(f"unknown voice {voice!r}, choose one of: {', '.join(self.voices)}")
        ph = self.g2p.convert(self.norm.normalize(text))
        yield from self.b._synth_ids([0] + [self.vocab[c] for c in ph if c in self.vocab] + [0], self.voices[voice])

    def synthesize(self, text, voice="minh_quan"):
        return np.concatenate(list(self.stream(text, voice)))


ChotuVi = VietTiny  # former name

if __name__ == "__main__":
    import soundfile as sf

    if len(sys.argv) < 3:
        sys.exit(__doc__)
    text, out, voice, size = (sys.argv[1:] + ["minh_quan", "int8"][len(sys.argv) - 3 :])[:4]
    tts = VietTiny(f"viettiny_{size}.onnx")
    t = time.perf_counter()
    w = tts.synthesize(text, voice)
    t = time.perf_counter() - t
    sf.write(out, w, tts.sample_rate)
    print(f"{len(w) / tts.sample_rate:.2f}s audio in {t * 1000:.0f} ms -> {out}")
