"""Speed of VietTiny-TTS in Python: the same three texts and the same count as the other examples.

python examples/bench.py [threads] [int8|fp32] [cpu|cuda]
"""
import statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data/vi")]
import onnxruntime as ort  # noqa: E402

threads, size, device = (sys.argv[1:] + ["0", "int8", "cpu"][len(sys.argv) - 1 :])[:3]
Session = ort.InferenceSession


def session(path, options=None, providers=None):
    if options is None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
    return Session(path, options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"])


ort.InferenceSession = session
from say import VietTiny  # noqa: E402

t = time.perf_counter()
tts = VietTiny(f"viettiny_{size}.onnx")
load = 1000 * (time.perf_counter() - t)
if device == "cuda" and "CUDAExecutionProvider" not in tts.b.sess.get_providers():
    sys.exit("CUDA did not start: install onnxruntime-gpu[cuda,cudnn]")
for line in (ROOT / "examples/native/bench.txt").read_text(encoding="utf-8").splitlines():
    rows = []
    for i in range(23):
        t = time.perf_counter()
        tts.g2p.styled(line)
        a, t, first, n = time.perf_counter() - t, time.perf_counter(), 0, 0
        for x in tts.stream(line):
            first = first or time.perf_counter() - t
            n += len(x)
        rows.append((a, first, time.perf_counter() - t))
    a, b, c = (round(1000 * statistics.median(x), 2) for x in zip(*rows[3:]))
    print(f'{{"load": {load:.1f}, "text": {a}, "first": {b}, "total": {c}, "audio": {n / 24000:.3f}}}')
