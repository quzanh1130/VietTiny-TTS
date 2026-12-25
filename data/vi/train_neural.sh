#!/usr/bin/env bash
# train_neural.sh <name> <voc-config json> <steps> <GB>: train the neural vocoder; resumes after a crash, at most 8 times.
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OMP_NUM_THREADS=8
O=runs/neural/$1; M=runs/neural/train_80.jsonl; L=$O/checkpoints/v03_s3_latest.pt; I=(--voc-config "$2")
mkdir -p "$O"
[ -s $M ] || python -c "import json; r=[l for l in open('datasets/vi_all/train.jsonl') if json.loads(l)['n_frames']>=80]; open('$M','w').writelines(r); print(len(r))"
for try in 1 2 3 4 5 6 7 8; do
  if [ -f "$L" ]; then I=(--resume "$L"); fi
  echo "== try $try $(date)" >> "$O.log"
  python -u data/vi/capped.py "$4" training/train_vocoder.py --manifest $M --out-dir "$O" --device cuda "${I[@]}" \
    --lr-voc-mult 1 --lr-g 4e-4 --lr-d 2e-4 --warmup-steps 500 --amp bf16 \
    --init-predictor runs/vi5/pred.pt --no-init-voice-table --freeze-predictor --gt-pitch --gt-feature-prob 0.6 --w-mod 5 \
    --disc-size large --batch-size 16 --crop-frames 72 --steps "$3" --max-minutes 600 --log-every 50 --eval-every 0 --save-every 2000 --threads 8 --seed "$try" >> "$O.log" 2>&1 && break
  sleep 20
done
