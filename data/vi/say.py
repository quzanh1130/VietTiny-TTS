"""VietTiny-TTS: Vietnamese and English synthesis with the exported ONNX model.

python data/vi/say.py "Xin chào các bạn!" out.wav [voice] [int8|fp32]     # voices: see voices.py
"""
import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data/vi")]
from chotu_tts.inference.onnx import OnnxBackend  # noqa: E402
from g2p import G2P  # noqa: E402

D = ROOT / "models/viettiny"
ALIAS = {"minh_quan": "hai_dang"}  # the same VieNeu voice under an older name, listed twice in v0.2

PASSAGE, PAUSE = 330, 0.2  # phonemes read in one go, as in the training passages; seconds between two passages


def passages(sentences):
    """Join neighbouring sentences, so that the voice reads on from one to the next. English ones stay apart: they have a rhythm of their own."""
    out = []
    for s, english in sentences:
        if out and out[-1][1] == english and len(out[-1][0]) + 1 + len(s) <= PASSAGE:
            out[-1] = (out[-1][0] + " " + s, english)
        else:
            out.append((s, english))
    return out


class VietTiny:
    sample_rate = 24000

    def __init__(self, model="viettiny_int8.onnx", root=D):
        root = Path(root)
        for f in (root / model, root / "viettiny_rhythm.onnx"):
            if not f.exists():
                raise FileNotFoundError(f"{f} not found: download the weights first, see README.md")
        # The encoder sees up to 160 phonemes ahead, so intonation can follow the end of the sentence.
        self.b = OnnxBackend(root / model, root / "vocab.json", lookahead=160, rhythm_path=root / "viettiny_rhythm.onnx")
        self.vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        self.voices = {f.stem: np.fromfile(f, np.float32)[None] for f in sorted((root / "voices").glob("*.bin"))}
        # How each voice reads all-English sentences: replaces the first part of the voice, the timbre stays.
        self.english = {}
        for f in (root / "voices" / "en").glob("*.bin"):
            e, v = np.fromfile(f, np.float32), self.voices[f.stem]
            self.english[f.stem] = np.concatenate([e[None], v[:, len(e) :]], 1)
        self.g2p = G2P(root if (root / "lexicon.txt.gz").exists() else ROOT / "web")

    def stream(self, text, voice="hai_dang"):
        """Yield float32 mono chunks at 24 kHz."""
        voice = voice if voice in self.voices else ALIAS.get(voice, voice)
        if voice not in self.voices:
            raise ValueError(f"unknown voice {voice!r}, choose one of: {', '.join(self.voices)}")
        for i, (ph, english) in enumerate(passages(self.g2p.styled(text))):
            if i:
                yield np.zeros(int(self.sample_rate * PAUSE), np.float32)
            v = self.english.get(voice, self.voices[voice]) if english else self.voices[voice]
            yield from self.b._synth_ids([0] + [self.vocab[c] for c in ph if c in self.vocab] + [0], v)

    def synthesize(self, text, voice="hai_dang"):
        return np.concatenate(list(self.stream(text, voice)))


ChotuVi = VietTiny  # former name

if __name__ == "__main__":
    import soundfile as sf

    if len(sys.argv) < 3:
        sys.exit(__doc__)
    text, out, voice, size = (sys.argv[1:] + ["hai_dang", "int8"][len(sys.argv) - 3 :])[:4]
    tts = VietTiny(f"viettiny_{size}.onnx")
    t = time.perf_counter()
    w = tts.synthesize(text, voice)
    t = time.perf_counter() - t
    sf.write(out, w, tts.sample_rate)
    print(f"{len(w) / tts.sample_rate:.2f}s audio in {t * 1000:.0f} ms -> {out}")
