#!/usr/bin/env bash
# prepare_more.sh <first spk_id>: QC -> alignment -> features for the new voices, each as soon as VieNeu has read it.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
python -c "import sys; sys.path.insert(0,'data/vi'); from voices import VOICES; print('\n'.join(f'{k} {s} ' + ('' if g.endswith('Bắc') else '--ignore-tones') for k,s,_,g in VOICES if k >= $1))" | while read -r k s tones; do
  for set in mv sp en; do
    d=datasets/vi_$set/$s; m=datasets/vi_mv/$s
    [ -f "$d/train.jsonl" ] && continue
    until [ -f "$d/gen.ok" ]; do sleep 5; done
    case $set in
      mv) opt="--init datasets/vi/aligner.pt --steps 1000"; ex="--heldout 20" ;;
      sp) opt="--init $m/aligner.pt --steps 500"; ex="--heldout 15 --energy-from $m/features_meta.json" ;;
      en) opt="--init $m/aligner.pt --steps 1000 --foreign --max-ser 0.34"; ex="--heldout 15 --energy-from $m/features_meta.json" ;;
    esac
    echo "== $s $set $(date +%T)"
    python data/vi/capped.py 7 data/vi/qc_asr.py --dir "$d" --batch 32 < /dev/null 2>&1 | tail -1
    python data/vi/capped.py 3 data/vi/align.py --dir "$d" --base-vocab datasets/vi/vocab.json $opt $tones < /dev/null 2>&1 | grep -E "clips=|step (499|999) |Error"
    python data/vi/extract.py --dir "$d" --spk-id "$k" --workers 6 $ex < /dev/null 2>&1 | tail -1
    echo "$d $(wc -l < "$d/train.jsonl")"
  done
done
echo ALL_PREPARED
