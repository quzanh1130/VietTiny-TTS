#!/usr/bin/env bash
# prepare_passages.sh: VieNeu reads datasets/vi_st (build_passages.py), then QC -> alignment -> features for every voice.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
list() { python -c "import sys; sys.path.insert(0,'data/vi'); from voices import VOICES; print('\n'.join(f'{k}|{s}|{v}|' + ('' if g.endswith('Bắc') else '--ignore-tones') for k,s,v,g in VOICES[1:]))"; }
list | while IFS='|' read -r k s v tones; do
  d=datasets/vi_st/$s
  [ -f "$d/gen.ok" ] || { python data/vi/generate_vieneu.py --text "$d/text.jsonl" --out-dir "$d" --voice "$v" --batch 32 --max-vram-gb 6 < /dev/null 2>&1 | tail -1; touch "$d/gen.ok"; }
done &
list | while IFS='|' read -r k s v tones; do
  d=datasets/vi_st/$s; m=datasets/vi_mv/$s
  [ -f "$d/train.jsonl" ] && continue
  until [ -f "$d/gen.ok" ]; do sleep 5; done
  echo "== $s $(date +%T)"
  python data/vi/capped.py 5 data/vi/qc_asr.py --dir "$d" --batch 16 < /dev/null 2>&1 | tail -1
  python data/vi/capped.py 4 data/vi/align.py --dir "$d" --base-vocab datasets/vi/vocab.json --init "$m/aligner.pt" --steps 300 $tones < /dev/null 2>&1 | grep -E "clips=|step 299 |Error"
  python data/vi/extract.py --dir "$d" --spk-id "$k" --workers 6 --heldout 12 --energy-from "$m/features_meta.json" < /dev/null 2>&1 | tail -1
  echo "$d $(wc -l < "$d/train.jsonl")"
done
wait
echo PASSAGES_READY
