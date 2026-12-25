"""g2p.py against web/g2p.js (must be equal) and against sea-g2p (how often the sounds agree).

python data/vi/test_g2p.py folder name=sentences.json ...     # folder with lexicon.txt.gz and letters.onnx; sentences: ["...", ...]
ORT_WEB=path/to/ort.wasm.min.mjs also checks the letters model in JavaScript.
"""
import json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_public import edits  # noqa: E402
from g2p import G2P  # noqa: E402

JS = """
import fs from "fs"; import zlib from "zlib"; const [dir, input] = process.argv.slice(-2);
const { G2P } = await import(process.cwd() + "/web/g2p.js");
let ort = null, m = null;
if (process.env.ORT_WEB && fs.existsSync(dir + "/letters.onnx")) { ort = await import(process.env.ORT_WEB); ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = fs.readFileSync(process.env.ORT_WEB.replace(/[^/]*$/, "ort-wasm-simd-threaded.wasm")); m = await ort.InferenceSession.create(fs.readFileSync(dir + "/letters.onnx")); }
const g = new G2P(zlib.gunzipSync(fs.readFileSync(dir + "/lexicon.txt.gz")).toString(), ort, m), out = [];
for (const t of JSON.parse(fs.readFileSync(input))) { await g.learn(t); out.push([g.normalize(t), g.sentences(t).map((s) => g.phonemize(s)).filter((p) => /[^\\s,.?!]/.test(p))]); }
fs.writeFileSync(input + ".out", JSON.stringify(out));
"""


def main():
    folder, sets = sys.argv[1], {k: json.load(open(f, encoding="utf-8")) for k, f in (a.split("=", 1) for a in sys.argv[2:])}
    g, flat = G2P(folder), [t for v in sets.values() for t in v]
    if not os.environ.get("ORT_WEB"):
        g.letters = None
    mine = [[g.normalize(t), g(t)] for t in flat]
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as f:
        json.dump(flat, f), f.flush()
        subprocess.run(["node", "--input-type=module", "-e", JS, "--", folder, f.name], check=True)
        js = json.load(open(f.name + ".out", encoding="utf-8"))
        os.remove(f.name + ".out")
    bad = [(t, a, b) for t, a, b in zip(flat, mine, js) if a != b]
    print(f"Python = JavaScript: {len(flat) - len(bad)}/{len(flat)}")
    for t, a, b in bad[:6]:
        print("  ", t, "\n     py", a, "\n     js", b)
    from sea_g2p import G2P as Sea, Normalizer

    n, s, at = Normalizer(), Sea(), 0
    for k, v in sets.items():
        same = wrong = total = 0
        shown = []
        for t, (_, p) in zip(v, mine[at:]):
            a, b = ([w for w in re.sub(r"[,.?!]", " ", x).split()] for x in (s.convert(n.normalize(t)), " ".join(p)))
            e = edits(a, b)
            same, wrong, total = same + (e == 0), wrong + e, total + len(a)
            if e:
                shown.append((t, [x for x in a if x not in b][:6], [x for x in b if x not in a][:6]))
        at += len(v)
        print(f"{k}: {same / len(v):.1%} sentences as sea-g2p, {1 - wrong / total:.2%} words")
        for x in shown[: int(os.environ.get("SHOW", 0))]:
            print("    ", x)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
