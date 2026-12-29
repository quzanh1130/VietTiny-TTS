"""VietTiny-TTS with sherpa-onnx (pip install "sherpa-onnx>=2.0.4" -r requirements-vi.txt).

hf download anhnq1130/VietTiny-TTS --include "sherpa-onnx/*" --local-dir viettiny-sherpa   # once: the model
python examples/sherpa-onnx/say.py viettiny-sherpa/sherpa-onnx "Xin chào các bạn!" out.wav [voice] [speed]
python examples/sherpa-onnx/say.py viettiny-sherpa/sherpa-onnx --bench [threads]
"""
import sys, time
from pathlib import Path

import sherpa_onnx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "data/vi")]
from g2p import G2P  # noqa: E402


class SherpaVietTiny:
    def __init__(self, folder, threads=4):
        folder = Path(folder)
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(model=str(folder / "model.onnx"), tokens=str(folder / "tokens.txt"))
        # one sentence at a time, so that the callback below hears the first one early
        config = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=threads), max_num_sentences=1)
        self.tts = sherpa_onnx.OfflineTts(config)
        self.speakers = [l.split(" ", 1)[1] for l in (folder / "speakers.txt").read_text(encoding="utf-8").splitlines()]
        self.g2p = G2P(ROOT / "web")

    def synthesize(self, text, voice="hai_dang", speed=1.0, callback=None):
        """callback(samples, progress) gets each sentence as it is ready and returns 1 to go on."""
        audio, styled = [], self.g2p.styled(text)
        while styled:
            # neighbouring sentences with the same rhythm (Vietnamese or English) go together
            n = next((i for i, s in enumerate(styled) if s[1] != styled[0][1]), len(styled))
            c = sherpa_onnx.GenerationConfig()
            c.sid = self.speakers.index(voice) + (len(self.speakers) // 2 if styled[0][1] else 0)
            c.speed, c.silence_scale = speed, 1.0
            c.phoneme_codepoints = [[ord(x) for x in p] for p, _ in styled[:n]]
            audio += self.tts.generate("", c, callback).samples if callback else self.tts.generate("", c).samples
            styled = styled[n:]
        return audio


def bench(tts, load):
    import statistics

    for line in (ROOT / "examples/native/bench.txt").read_text(encoding="utf-8").splitlines():
        rows = []
        for i in range(23):
            t, first = time.perf_counter(), []
            tts.g2p.styled(line)
            a, t = time.perf_counter() - t, time.perf_counter()
            audio = tts.synthesize(line, callback=lambda x, p: (first.append(time.perf_counter() - t), 1)[1])
            rows.append((a, first[0], time.perf_counter() - t))
        a, b, c = (round(1000 * statistics.median(x), 2) for x in zip(*rows[3:]))
        print(f'{{"load": {load:.1f}, "text": {a}, "first": {b}, "total": {c}, "audio": {len(audio) / 24000:.3f}}}')


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    folder, text, *rest = sys.argv[1:]
    t = time.perf_counter()
    tts = SherpaVietTiny(folder, int(rest[0]) if text == "--bench" and rest else 4)
    load = 1000 * (time.perf_counter() - t)
    if text == "--bench":
        bench(tts, load)
    else:
        import soundfile as sf

        t = time.perf_counter()
        audio = tts.synthesize(text, *rest[1:2], speed=float(rest[2]) if len(rest) > 2 else 1.0)
        print(f"{len(audio) / 24000:.2f} s of audio in {1000 * (time.perf_counter() - t):.0f} ms")
        sf.write(rest[0] if rest else "out.wav", audio, 24000)
