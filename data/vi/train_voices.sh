#!/usr/bin/env bash
# Eight-voice model: predictor (voice table included) -> pace fix -> vocoder without smearing.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
R=runs/vi4; M=datasets/vi_mv/train.jsonl; N=${PRED_STEPS:-16000}
if [ ! -f $R/pred.pt ]; then
  python3 -u data/vi/capped.py 5 training/train.py --manifest $M --device cuda --batch-size 32 --crop-frames 256 --stage 3 --train-voices \
    --w-latent 0 --lr 5e-4 --warmup-steps 200 --steps "$N" --val-fraction 0.02 --log-every 200 --val-every 2000 --save-every 2000 \
    --resume $R/init.pt --out-dir $R/p > $R/p.log 2>&1
  python3 data/vi/calibrate_pace.py $R/p/checkpoints/v03_s3_latest.pt $R/pred.pt $M
fi
python3 -u data/vi/capped.py 6 training/train_vocoder.py --manifest $M --out-dir $R/voc --device cuda \
  --init-ckpt "${VOC:-runs/vi3/voc2/checkpoints/v03_s3_step3000.pt}" --init-predictor $R/pred.pt --no-init-voice-table --freeze-predictor \
  --gt-pitch --gt-feature-prob 0.5 --w-mod 5 --disc-warmup-steps 200 --disc-size fast --batch-size 8 --crop-frames 96 \
  --lr-g 1e-4 --lr-d 1e-4 --lr-voc-mult 1 --steps "${VOC_STEPS:-5000}" --log-every 100 --eval-every 0 --save-every 1000 > $R/voc.log 2>&1
echo "all done"
