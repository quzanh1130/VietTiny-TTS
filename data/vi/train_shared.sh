#!/usr/bin/env bash
# train_shared.sh <run of train_styled_more.sh, with English> <new run>: one way of reading for all voices, and six voices of Bambu Breeze (v0.7).
# Needs GIP (Gipformer folder) and datasets/vi_bb/<voice>/{text.jsonl,wavs} from generate_bambu.py. Finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:.:data/vi PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
A=$1; R=$2; D=datasets/vi_bb; mkdir -p "$R"
step() { local n=$1; shift; [ -f "$R/$n.ok" ] && return 0; echo "== $n $(date +%T)"; "$@" > "$R/$n.log" 2>&1 || { echo "FAILED $n"; tail -n 8 "$R/$n.log" | cut -c1-400; exit 1; }; tail -n 2 "$R/$n.log" | cut -c1-300; touch "$R/$n.ok"; }
# Bambu's voice, its row, the voice whose aligner it starts from
BAMBU="vi_nu2_bac:60:ngoc_huyen vi_nam1_bac:61:hai_dang vi_nam10_bac:62:hai_dang vi_nu6_nam:63:thuc_doan vi_nam8_nam:64:thai_son vi_nu1_bac:65:ngoc_huyen"
TR="$A/train.jsonl"; HE="$A/heldout.jsonl"
for x in $BAMBU; do
  IFS=: read -r v k like <<< "$x"
  step qc_$v python data/vi/qc_gipformer.py --model "$GIP" --dir $D/$v
  step align_$v python data/vi/align.py --dir $D/$v --base-vocab datasets/vi/vocab.json --init datasets/vi_st/$like/aligner.pt --steps 600 --foreign --max-ser 0.12
  step feats_$v python data/vi/extract.py --dir $D/$v --workers 6 --heldout 15 --spk-id $k
  TR="$TR $D/$v/train.jsonl"; HE="$HE $D/$v/heldout.jsonl"
done
step middle python data/vi/shared_style.py middle "$R" $TR
export MIDDLE_PITCH=$R/middle.json
step data python data/vi/shared_style.py data "$R" $TR -- $HE
step style_a python -u data/vi/shared_style.py train "$R" style_a.pt 12000 0
step style_b python -u data/vi/shared_style.py train "$R" style_b.pt 8000 0.05 style_a.pt
step pace python data/vi/shared_style.py pace "$R" style_b.pt
# the sound network learns to follow a given melody, then goes on together with the vocoder, judged on the finished sound
step follow python data/vi/shared_style.py follow "$A/pred.pt" "$R/pred_init.pt"
step pred python -u training/train.py --manifest "$A/train.jsonl" --device cuda --batch-size 24 --crop-frames 480 --stage 3 --w-latent 0 --lr 4e-4 --warmup-steps 300 --amp bf16 --steps 32000 --val-fraction 0.01 --log-every 200 --val-every 4000 --save-every 4000 --resume "$R/pred_init.pt" --out-dir "$R/p"
step start python data/vi/shared_style.py start "$R/p/checkpoints/v03_s3_latest.pt" "$A/voc/checkpoints/v03_s3_latest.pt" "$R/sound_init.pt"
# clips of 80 frames and more; every Bambu clip twice, they are few
step mix python -c "
import json, sys
n = 0
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    for p in sys.argv[2:]:
        for x in open(p, encoding='utf-8'):
            r = json.loads(x)
            if r.get('n_frames', 80) >= 80:
                f.write(x * (2 if r['spk_id'] >= 60 else 1)); n += 1
print(n, 'clips')" "$R/train_80.jsonl" $TR
step sound python -u training/train_vocoder.py --manifest "$R/train_80.jsonl" --out-dir "$R/sound" --device cuda --resume "$R/sound_init.pt" --lr-g 2e-4 --lr-voc-mult 1 --lr-d 2e-4 --warmup-steps 500 --amp bf16 --gt-pitch --gt-feature-prob 0.3 --w-pred 0.2 --w-mod 5 --disc-size large --batch-size 16 --crop-frames 72 --steps 20000 --log-every 50 --eval-every 0 --save-every 3000 --threads 4 --seed 2
step release python data/vi/shared_style.py release "$R/sound/checkpoints/v03_s3_latest.pt" "$R/style_b.pt" "$R/viettiny.pt"
V=$(python -c "from voices import RELEASED; print(','.join(v[1] for v in RELEASED))")
step export python training/export_neural.py --predictor "$R/viettiny.pt" --vocoder "$R/viettiny.pt" --vocab datasets/vi/vocab.json --voices "$V" --out-dir "$R/final"
echo SHARED_READY "$(date +%T)"
