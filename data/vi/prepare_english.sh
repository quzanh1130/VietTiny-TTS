#!/usr/bin/env bash
# Alignment -> features for the English-mixed clips in datasets/vi_en, then datasets/vi_all2 (vi_all + English-mixed).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
python -c "import sys; sys.path.insert(0,'data/vi'); from voices import VOICES; print('\n'.join(f'{k} {s} ' + ('' if g.endswith('Bắc') else '--ignore-tones') for k,s,_,g in VOICES))" | while read -r k s tones; do
  d=datasets/vi_en/$s; base=datasets/vi_mv/$s; [ "$k" = 0 ] && base=datasets/vi
  [ -f "$d/train.jsonl" ] && continue
  echo "== $s"
  python data/vi/capped.py 3 data/vi/align.py --dir "$d" --base-vocab datasets/vi/vocab.json --init "$base/aligner.pt" --foreign --max-ser 0.34 --steps 1000 $tones < /dev/null 2>&1 | grep -E "clips=|step 999 |Error"
  python data/vi/extract.py --dir "$d" --spk-id "$k" --heldout 15 --workers 6 --energy-from "$base/features_meta.json" < /dev/null
done
mkdir -p datasets/vi_all2
python - <<'P'
import json, sys
sys.path.insert(0, "data/vi")
from voices import VOICES
for part in ("train", "heldout"):
    out = [json.loads(x) for x in open(f"datasets/vi_all/{part}.jsonl", encoding="utf-8")]
    n = len(out)
    for _, s, *_ in VOICES:
        out += [{**r, "id": f"{s}_{r['id']}"} for r in map(json.loads, open(f"datasets/vi_en/{s}/{part}.jsonl", encoding="utf-8"))]
    with open(f"datasets/vi_all2/{part}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(part, n, "+", len(out) - n, f"{sum(r['n_frames'] for r in out[n:]) / 80 / 3600:.2f} h with English")
P
