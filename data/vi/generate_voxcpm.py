"""VoxCPM2 reads build_styled.py passages in a given voice and style. Resumable; several processes may share a folder.

python data/vi/generate_voxcpm.py --dir datasets/vi_vx/ngoc_huyen --ref ref.wav --part 0/1
Runs in its own environment (pip install voxcpm). Saved at 24 kHz, 16 bit.
"""
import argparse, json, os, shutil, time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from voxcpm import VoxCPM

SR = 24000


def trim(w, pad=0.08):
    i = np.nonzero(np.abs(w) > 0.02 * max(np.abs(w).max(), 1e-6))[0]
    return w[max(0, i[0] - int(pad * SR)) : i[-1] + int(pad * SR)] if len(i) else w[:0]


ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--part", default="0/1")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
k, n = map(int, a.part.split("/"))
rows = [json.loads(x) for x in open(f"{a.dir}/text.jsonl", encoding="utf-8")][k::n][: a.limit or None]
os.makedirs(f"{a.dir}/wavs", exist_ok=True)
todo = [r for r in rows if not os.path.exists(f"{a.dir}/wavs/{r['id']}.wav")]
if todo:
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    rs = torchaudio.transforms.Resample(m.tts_model.sample_rate, SR)
    t0 = audio = 0
    t0 = time.time()
    for i, r in enumerate(todo):
        if shutil.disk_usage(a.dir).free < 2 * 2**30:
            raise SystemExit("less than 2 GB free: stopped")
        torch.manual_seed(int(r["id"][2:]))
        text = (f"({r['prompt']})" if r["prompt"] else "") + r["raw"]
        try:
            w = m.generate(text=text, reference_wav_path=a.ref, cfg_value=2.0, inference_timesteps=10)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("out of memory, skipped", r["id"], flush=True)
            continue
        w = trim(rs(torch.from_numpy(np.asarray(w, dtype=np.float32))).numpy())
        if len(w) < SR:
            print("too short", r["id"], flush=True)
            continue
        w = w * min(1.0, 0.98 / np.abs(w).max())
        tmp = f"{a.dir}/wavs/{r['id']}.tmp"
        sf.write(tmp, w, SR, format="WAV", subtype="PCM_16")
        os.replace(tmp, tmp[:-3] + "wav")
        audio += len(w) / SR
        if i % 20 == 19 or i + 1 == len(todo):
            e = time.time() - t0
            print(f"{i + 1}/{len(todo)} {audio / 3600:.2f}h audio {audio / e:.2f}x left {e / (i + 1) * (len(todo) - i - 1) / 3600:.1f}h", flush=True)
print("done", len(rows))
