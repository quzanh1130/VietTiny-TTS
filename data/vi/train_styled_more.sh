#!/usr/bin/env bash
# train_styled_more.sh <run of train_styled.sh> <new run>: the other 22 voices learn story reading too. Finished steps are skipped.
# Needs GIP (Gipformer folder) and datasets/vi_vx/<voice>/wavs. After export_neural.py, run ROUND=2 styled_voices.py apply.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:.:data/vi PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ROUND=2
A=$1; R=$2; D=datasets/vi_vx; mkdir -p "$R"
step() { local n=$1; shift; [ -f "$R/$n.ok" ] && return 0; echo "== $n $(date +%T)"; "$@" > "$R/$n.log" 2>&1 || { echo "FAILED $n"; tail -n 8 "$R/$n.log" | cut -c1-400; exit 1; }; tail -n 2 "$R/$n.log" | cut -c1-300; touch "$R/$n.ok"; }
V=$(python -c "import styled_voices as s; print(*s.TWO)")
i=0; for v in $V; do OMP_NUM_THREADS=2 step qc_$v python data/vi/qc_gipformer.py --model "$GIP" --dir $D/$v & i=$((i+1)); [ $((i%4)) = 0 ] && wait; done; wait
for v in $V; do [ -f "$R/qc_$v.ok" ] || exit 1; done
export OMP_NUM_THREADS=6
step filter python data/vi/styled_voices.py filter
for v in $V; do
  step align_$v python data/vi/align.py --dir $D/$v --base-vocab datasets/vi/vocab.json --init datasets/vi_st/$v/aligner.pt --steps 600
  step feats_$v python data/vi/extract.py --dir $D/$v --workers 8 --heldout 10 --energy-from datasets/vi_mv/$v/features_meta.json
done
step label python data/vi/styled_voices.py label
step mix python data/vi/styled_voices.py mix "$A/train.jsonl" "$R"
step grow python data/vi/styled_voices.py grow "$A/pred.pt" "$R/pred_init.pt"
step pred python -u data/vi/capped.py 11 training/train.py --manifest "$R/train.jsonl" --device cuda --batch-size 24 --crop-frames 480 --stage 3 --train-voices --w-latent 0 --lr 4e-4 --warmup-steps 300 --amp bf16 --steps 36000 --val-fraction 0.01 --log-every 200 --val-every 4000 --save-every 12000 --resume "$R/pred_init.pt" --out-dir "$R/p"
step pace python data/vi/calibrate_pace.py "$R/p/checkpoints/v03_s3_latest.pt" "$R/pred.pt" "$R/train.jsonl"
step vocstart python -c "import sys, torch; c = torch.load(sys.argv[1], map_location='cpu', weights_only=False); c['step'] = 100000; torch.save(c, sys.argv[2])" "$A/voc/checkpoints/v03_s3_latest.pt" "$R/voc_start.pt"
step vocinit python data/vi/grow_voices.py voc "$R/voc_start.pt" "$R/pred.pt" "$R/voc_init.pt"
step voc python -u data/vi/capped.py 13 training/train_vocoder.py --manifest "$R/train_80.jsonl" --out-dir "$R/voc" --device cuda --resume "$R/voc_init.pt" --lr-voc-mult 1 --lr-g 4e-4 --lr-d 2e-4 --warmup-steps 500 --amp bf16 --init-predictor "$R/pred.pt" --no-init-voice-table --freeze-predictor --gt-pitch --gt-feature-prob 0.6 --w-mod 5 --disc-size large --batch-size 16 --crop-frames 72 --steps 130000 --log-every 50 --eval-every 0 --save-every 10000 --threads 6 --seed 2
echo STYLED_READY "$(date +%T)"
