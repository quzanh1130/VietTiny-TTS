"""Per-voice text.jsonl for datasets/vi_mv/<slug>: sentences the first voice already read correctly, minus the held-out ones."""
import json, os, random, sys

sys.path.insert(0, os.path.dirname(__file__))
from voices import VOICES  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1100
load = lambda f: [json.loads(x) for x in open(f, encoding="utf-8")]
ok = {r["id"] for r in load("datasets/vi/train.jsonl")}
rows = [r for r in load("datasets/vi/text.jsonl") if r["id"] in ok]
for k, slug, _, _ in VOICES[1:]:
    d = f"datasets/vi_mv/{slug}"
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/text.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in random.Random(k).sample(rows, N))
