#!/usr/bin/env bash
# Durations first, then the whole predictor (the encoder must learn tones, so it is not frozen).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OMP_NUM_THREADS=4
C=(--manifest datasets/vi/train.jsonl --device cuda --batch-size 32 --warmup-steps 200 --val-fraction 0.03 --log-every 200 --val-every 1000 --save-every 2000)
[ -f runs/vi/s1/checkpoints/v03_s1_latest.pt ] || python3 -u data/vi/capped.py 3.0 training/train.py "${C[@]}" --stage 1 --lr 1e-3 --steps "${S1:-3000}" --resume runs/init/pred.pt --out-dir runs/vi/s1
python3 -u data/vi/capped.py 3.0 training/train.py "${C[@]}" --stage 3 --lr 1e-3 --crop-frames 256 --steps "$(( ${S1:-3000} + ${S2:-12000} ))" --resume runs/vi/s1/checkpoints/v03_s1_latest.pt --out-dir runs/vi/s2
