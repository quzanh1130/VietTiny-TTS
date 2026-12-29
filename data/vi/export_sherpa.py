"""One ONNX file for sherpa-onnx: phoneme ids and a speaker number in, a whole sentence of audio out.

python data/vi/export_sherpa.py [out folder] [int8|fp32]      # needs: pip install onnx numpy

Writes model.onnx, tokens.txt, lexicon.txt and speakers.txt. sherpa-onnx takes it as a Coqui VITS model.
Speakers 0-23 are the voices; the same number plus 24 is that voice with its rhythm for all-English sentences.
"""
import gzip, json, sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, compose, helper as h, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "models/viettiny"
FIXED = ("phoneme_chunk", "voice_vec", "commit_len", "hint", "log_dur")


def build(size="int8"):
    main = onnx.load(D / f"viettiny_{size}.onnx")
    rhythm = compose.add_prefix(onnx.load(D / "viettiny_rhythm.onnx"), "r/")
    index = json.loads((D / "voices/index.json").read_text(encoding="utf-8"))
    slugs = sorted(index, key=lambda s: index[s]["id"])
    voices = np.stack([np.fromfile(D / f"voices/{s}.bin", np.float32) for s in slugs])
    english = voices.copy()
    for i, s in enumerate(slugs):
        if (f := D / f"voices/en/{s}.bin").exists():
            e = np.fromfile(f, np.float32)
            english[i, : len(e)] = e
    states = [i for i in main.graph.input if i.name not in FIXED]
    main = compose.add_prefix(main, "m/")

    c = lambda name, x: nh.from_array(np.array(x), name)
    init = [c("voices", np.concatenate([voices, english])), c("zero", np.int64([0])), c("one", np.int64([1])), c("m1", np.int64([-1])), c("m2", np.int64([-2])), c("big", np.int64([2**62]))]
    n = [
        # sherpa-onnx adds a comma before the end mark; this model was not trained with it
        h.make_node("Slice", ["input", "zero", "m2", "one"], ["head"]),
        h.make_node("Slice", ["input", "m1", "big", "one"], ["tail"]),
        h.make_node("Concat", ["head", "tail"], ["ids"], axis=1),
        h.make_node("Shape", ["ids"], ["count"], start=1, end=2),
        h.make_node("Gather", ["voices", "sid"], ["voice"], axis=0),
        # scales = [noise, length, noise_w]: only the length is used
        h.make_node("Slice", ["scales", "one", "two", "zero"], ["length"]),
        h.make_node("Log", ["length"], ["log_length"]),
        h.make_node("Add", ["r/log_dur", "log_length"], ["log_dur"]),
    ]
    init.append(c("two", np.int64([2])))
    for s in states:
        t = s.type.tensor_type
        dims = [d.dim_value or 1 for d in t.shape.dim]
        init.append(c(f"shape/{s.name}", np.int64(dims)))
        n.append(h.make_node("ConstantOfShape", [f"shape/{s.name}"], [f"m/{s.name}"], value=nh.from_array(np.zeros(1, np.int64 if t.elem_type == T.INT64 else np.float32))))
    feed = {"r/phonemes": "ids", "r/voice_vec": "voice", "m/phoneme_chunk": "ids", "m/voice_vec": "voice", "m/commit_len": "count", "m/hint": "r/hint", "m/log_dur": "log_dur", "m/audio_chunk": "output"}
    nodes = n[:5] + list(rhythm.graph.node) + n[5:] + list(main.graph.node)
    for x in nodes:
        x.input[:] = [feed.get(i, i) for i in x.input]
        x.output[:] = [feed.get(i, i) for i in x.output]
    g = h.make_graph(
        nodes, "viettiny",
        [h.make_tensor_value_info("input", T.INT64, [1, "n"]), h.make_tensor_value_info("input_lengths", T.INT64, [1]), h.make_tensor_value_info("scales", T.FLOAT, [3]), h.make_tensor_value_info("sid", T.INT64, [1])],
        [h.make_tensor_value_info("output", T.FLOAT, [1, "samples"])],
        [*init, *rhythm.graph.initializer, *main.graph.initializer],
    )
    m = h.make_model(g, opset_imports=main.opset_import, ir_version=main.ir_version)
    for k, v in dict(model_type="vits", comment="coqui", language="Vietnamese", voice="vi", sample_rate=24000, n_speakers=2 * len(slugs), add_blank=0, blank_id=0, use_eos_bos=1, bos_id=0, eos_id=0, pad_id=0, punctuation=", . ? !", frontend="", url="https://github.com/quzanh1130/VietTiny-TTS", license="Apache-2.0").items():
        p = m.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.checker.check_model(m)
    return m, slugs


if __name__ == "__main__":
    out, size = Path((sys.argv[1:] or ["viettiny-sherpa"])[0]), (sys.argv[2:] or ["int8"])[0]
    out.mkdir(parents=True, exist_ok=True)
    m, slugs = build(size)
    onnx.save(m, out / "model.onnx")
    vocab = json.loads((D / "vocab.json").read_text(encoding="utf-8"))
    (out / "tokens.txt").write_text("".join(f"{k} {v}\n" for k, v in vocab.items() if len(k) == 1), encoding="utf-8")
    # Plain words only: numbers, abbreviations and spelling by context need the text rules (g2p.py or g2p.js) and phoneme_codepoints
    words = gzip.decompress((ROOT / "web/lexicon.txt.gz").read_bytes()).decode().split("\n\n")[0]
    rows = [r.split("\t") for r in words.split("\n")]
    (out / "lexicon.txt").write_text("".join(f"{r[0]} || {r[1]}\n" for r in rows if len(r) > 1 and r[1]), encoding="utf-8")
    (out / "speakers.txt").write_text("".join(f"{i} {s}\n" for i, s in enumerate(slugs + [f"{s} (English)" for s in slugs])), encoding="utf-8")
    print(out / "model.onnx", f"{(out / 'model.onnx').stat().st_size / 1e6:.2f} MB, {2 * len(slugs)} speakers")
