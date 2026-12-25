#!/usr/bin/env bash
# train_more.sh <data> <out dir> <old predictor> <old vocoder ckpt> [predictor steps] [vocoder steps]: v0.2 -> more voices. Re-run to resume.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=$1/train.jsonl; R=$2; PS=${5:-40000}; VS=${6:-100000}; mkdir -p "$R"
if [ ! -f "$R/pred.pt" ]; then
  [ -f "$R/init.pt" ] || python data/vi/grow_voices.py pred "$3" "$R/init.pt"
  L=$R/p/checkpoints/v03_s3_latest.pt; [ -f "$L" ] || L=$R/init.pt
  python -u data/vi/capped.py 5 training/train.py --manifest "$M" --device cuda --batch-size 32 --crop-frames 256 --stage 3 --train-voices \
    --w-latent 0 --lr 5e-4 --warmup-steps 200 --steps "$PS" --val-fraction 0.02 --log-every 200 --val-every 2000 --save-every 10000 \
    --resume "$L" --out-dir "$R/p" >> "$R/p.log" 2>&1
  python data/vi/calibrate_pace.py "$R/p/checkpoints/v03_s3_latest.pt" "$R/pred.pt" "$M"
fi
python -c "import json,sys; r=[l for l in open(sys.argv[1]) if json.loads(l)['n_frames']>=80]; open(sys.argv[2],'w').writelines(r); print(len(r),'clips for the vocoder')" "$M" "$R/train_80.jsonl"
L=$R/voc/checkpoints/v03_s3_latest.pt
for try in 1 2 3 4 5 6; do
  if [ ! -f "$L" ]; then L0=$R/voc_init.pt; [ -f "$L0" ] || python data/vi/grow_voices.py voc "$4" "$R/pred.pt" "$L0"; else L0=$L; fi
  echo "== try $try $(date)" >> "$R/voc.log"
  python -u data/vi/capped.py 14 training/train_vocoder.py --manifest "$R/train_80.jsonl" --out-dir "$R/voc" --device cuda --resume "$L0" \
    --lr-voc-mult 1 --lr-g 4e-4 --lr-d 2e-4 --warmup-steps 500 --amp bf16 \
    --init-predictor "$R/pred.pt" --no-init-voice-table --freeze-predictor --gt-pitch --gt-feature-prob 0.6 --w-mod 5 \
    --disc-size large --batch-size "${VOC_BATCH:-16}" --crop-frames 72 --steps "$VS" --log-every 50 --eval-every 0 --save-every 10000 --threads 6 --seed "$try" >> "$R/voc.log" 2>&1 && { echo ALL_TRAINED; exit 0; }
  sleep 20
done
echo VOCODER_FAILED; exit 1
