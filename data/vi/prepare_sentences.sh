#!/usr/bin/env bash
# QC -> alignment -> features for the whole English sentences in datasets/en.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
python -c "import sys; sys.path.insert(0,'data/vi'); from voices import VOICES; print('\n'.join(f'{k} {s}' for k,s,*_ in VOICES))" | while read -r k s; do
  d=datasets/en/$s; m=datasets/vi_mv/$s; [ "$k" = 0 ] && m=datasets/vi
  [ -f "$d/train.jsonl" ] && continue
  until [ -f "$d/gen.ok" ]; do sleep 5; done
  echo "== $s en-full $(date +%T)"
  python data/vi/capped.py 7 data/vi/qc_asr.py --dir "$d" --batch 32 --language en < /dev/null 2>&1 | tail -1
  python data/vi/capped.py 3 data/vi/align.py --dir "$d" --base-vocab datasets/vi/vocab.json --init "$m/aligner.pt" --steps 600 --foreign --max-ser 0.2 < /dev/null 2>&1 | grep -E "clips=|step 599 |Error"
  python data/vi/extract.py --dir "$d" --spk-id "$k" --workers 6 --heldout 10 --energy-from "$m/features_meta.json" < /dev/null 2>&1 | tail -1
  echo "$d $(wc -l < "$d/train.jsonl")"
done
echo ALL_ENGLISH_PREPARED
