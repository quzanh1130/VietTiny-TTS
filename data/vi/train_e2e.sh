#!/usr/bin/env bash
# End-to-end GAN fine-tuning of predictor + vocoder. Re-running resumes from the latest checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
L=runs/vi/s3/checkpoints/v03_s3_latest.pt
if [ -f "$L" ]; then R=(--resume "$L"); else R=(--init-predictor "${PRED:-runs/vi/s2/checkpoints/v03_s3_latest.pt}"); fi
exec python3 -u data/vi/capped.py "${GB:-3.0}" training/train_vocoder.py \
  --manifest datasets/vi/train.jsonl --out-dir runs/vi/s3 --device cuda \
  --init-ckpt runs/init/voc.pt --lr-voc-mult 1 "${R[@]}" --steps "${STEPS:-15000}" --batch-size 12 --crop-frames 64 \
  --disc-size small --lr-g 5e-5 --w-adv 0.1 --w-pred 0.3 \
  --val-fraction 0.02 --eval-every 500 --save-every 1000 --log-every 100
