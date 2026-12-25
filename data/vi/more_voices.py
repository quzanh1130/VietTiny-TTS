"""Data for voices added to a trained model: reading, conversation and English-mixed sentences already read correctly by the first voices.

python data/vi/more_voices.py text 8           # text.jsonl for every voice with spk_id >= 8, in datasets/vi_{mv,sp,en}/<voice>
python data/vi/more_voices.py gen 8            # VieNeu reads them (resumable)
python data/vi/more_voices.py merge 8 vi_all2 vi_all3    # old manifest + new voices
"""
import glob, json, os, random, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voices import VOICES  # noqa: E402

SETS = {"vi_mv": 1100, "vi_sp": 650, "vi_en": 420}
load = lambda f: [json.loads(x) for x in open(f, encoding="utf-8")]
job, first = sys.argv[1], int(sys.argv[2])
new = [v for v in VOICES if v[0] >= first]


def dump(f, rows):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, "w", encoding="utf-8") as h:
        h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


if job == "text":
    for name, n in SETS.items():
        dirs = ["datasets/vi"] if name == "vi_mv" else [f"datasets/{name}/{s}" for k, s, *_ in VOICES if k < first]
        rows = []
        for d in dirs:
            ok = {r["id"] for r in load(f"{d}/train.jsonl")}  # leaves out held-out sentences too
            rows += [r for r in load(f"{d}/text.jsonl") if r["id"] in ok]
        for k, slug, *_ in new:
            f = f"datasets/{name}/{slug}/text.jsonl"
            if not os.path.exists(f):
                dump(f, random.Random(k).sample(rows, n))
        print(name, len(rows), "sentences to pick from")
elif job == "gen":
    for k, slug, voice, _ in new:
        for name in SETS:
            d = f"datasets/{name}/{slug}"
            if os.path.exists(f"{d}/gen.ok"):
                continue
            subprocess.run([sys.executable, "data/vi/generate_vieneu.py", "--text", f"{d}/text.jsonl", "--out-dir", d, "--voice", voice, "--batch", "32"], check=True)
            n, want = len(glob.glob(f"{d}/wavs/*.wav")), sum(1 for _ in open(f"{d}/text.jsonl"))
            assert n >= 0.95 * want, (d, n, want)
            open(f"{d}/gen.ok", "w").close()
elif job == "merge":
    src, dst = sys.argv[3:5]
    for part in ("train", "heldout"):
        out = load(f"datasets/{src}/{part}.jsonl")
        n = len(out)
        for k, slug, *_ in new:
            for name in SETS:
                for r in load(f"datasets/{name}/{slug}/{part}.jsonl"):
                    assert r["spk_id"] == k
                    out.append({**r, "id": f"{slug}_{r['id']}"})
        dump(f"datasets/{dst}/{part}.jsonl", out)
        print(part, n, "+", len(out) - n, f"{sum(r['n_frames'] for r in out) / 80 / 3600:.1f} h")
