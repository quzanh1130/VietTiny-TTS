#!/usr/bin/env bash
# train_styled.sh <old run> <new run>: QC, alignment and features of datasets/vi_vx, then predictor and vocoder. Finished steps are skipped.
# <old run>/voc_start.pt is its vocoder checkpoint with the step set back to 100000. After export_neural.py, run styled_voices.py apply.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A=$1; R=$2; D=datasets/vi_vx; mkdir -p "$R"
step() { local n=$1; shift; [ -f "$R/$n.ok" ] && return 0; echo "== $n $(date +%T)"; "$@" > "$R/$n.log" 2>&1 || { echo "FAILED $n"; tail -8 "$R/$n.log" | cut -c1-400; exit 1; }; tail -2 "$R/$n.log" | cut -c1-300; touch "$R/$n.ok"; }
for v in ngoc_huyen hai_dang; do step qc_$v python data/vi/qc_asr.py --dir $D/$v --batch 16; done
step filter python data/vi/styled_voices.py filter
for v in ngoc_huyen hai_dang; do
  step align_$v python data/vi/align.py --dir $D/$v --base-vocab datasets/vi/vocab.json --init datasets/vi_st/$v/aligner.pt --steps 1000
  step feats_$v python data/vi/extract.py --dir $D/$v --workers 8 --heldout 40 --energy-from datasets/vi_mv/$v/features_meta.json
done
step label python data/vi/styled_voices.py label
step mix python data/vi/styled_voices.py mix "$A/train.jsonl" "$R"
step grow python data/vi/styled_voices.py grow "$A/pred.pt" "$R/pred_init.pt"
step pred python -u data/vi/capped.py 11 training/train.py --manifest "$R/train.jsonl" --device cuda --batch-size 24 --crop-frames 480 --stage 3 --train-voices --w-latent 0 --lr 4e-4 --warmup-steps 300 --amp bf16 --steps 24000 --val-fraction 0.01 --log-every 200 --val-every 4000 --save-every 12000 --resume "$R/pred_init.pt" --out-dir "$R/p"
step pace python data/vi/calibrate_pace.py "$R/p/checkpoints/v03_s3_latest.pt" "$R/pred.pt" "$R/train.jsonl"
step vocinit python data/vi/grow_voices.py voc "$A/voc_start.pt" "$R/pred.pt" "$R/voc_init.pt"
step voc python -u data/vi/capped.py 13 training/train_vocoder.py --manifest "$R/train_80.jsonl" --out-dir "$R/voc" --device cuda --resume "$R/voc_init.pt" --lr-voc-mult 1 --lr-g 4e-4 --lr-d 2e-4 --warmup-steps 500 --amp bf16 --init-predictor "$R/pred.pt" --no-init-voice-table --freeze-predictor --gt-pitch --gt-feature-prob 0.6 --w-mod 5 --disc-size large --batch-size 16 --crop-frames 72 --steps 120000 --log-every 50 --eval-every 0 --save-every 10000 --threads 6 --seed 2
echo STYLED_READY "$(date +%T)"
