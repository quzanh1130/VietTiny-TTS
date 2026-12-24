#!/usr/bin/env bash
# QC -> alignment -> features for every voice in datasets/vi_mv, then one merged manifest.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
python -c "import sys; sys.path.insert(0,'data/vi'); from voices import VOICES; print('\n'.join(f'{k} {s} ' + ('' if g.endswith('Bắc') else '--ignore-tones') for k,s,_,g in VOICES[1:]))" | while read -r k s tones; do
  d=datasets/vi_mv/$s
  [ -f "$d/train.jsonl" ] && continue
  until [ "$(find "$d/wavs" -name '*.wav' 2>/dev/null | wc -l)" -ge 1080 ]; do sleep 5; done
  sleep 15   # let the generator finish its last batch
  echo "== $s"
  python data/vi/capped.py 4 data/vi/qc_asr.py --dir "$d" --batch 32 < /dev/null 2>&1 | tail -1
  python data/vi/capped.py 3 data/vi/align.py --dir "$d" --base-vocab datasets/vi/vocab.json --init datasets/vi/aligner.pt --steps 1000 $tones < /dev/null 2>&1 | grep -E "clips=|step (0|999) |Error"
  python data/vi/extract.py --dir "$d" --spk-id "$k" --heldout 20 --workers 6 < /dev/null
done
python - <<'P'
import json, sys
sys.path.insert(0, "data/vi")
from voices import VOICES
for part in ("train", "heldout"):
    out = []
    for k, s, *_ in VOICES:
        for r in map(json.loads, open(f"datasets/{'vi' if k == 0 else 'vi_mv/' + s}/{part}.jsonl", encoding="utf-8")):
            assert r["spk_id"] == k
            out.append({**r, "id": f"{s}_{r['id']}"})
    with open(f"datasets/vi_mv/{part}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(part, len(out), f"{sum(r['n_frames'] for r in out) / 80 / 3600:.2f} h")
P
