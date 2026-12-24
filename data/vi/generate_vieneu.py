"""Synthesize text.jsonl with VieNeu v3 Turbo on GPU. Resumable: existing WAVs are skipped."""
import argparse, json, os, time

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 24000


def trim(w, pad=0.08, thr=0.01):
    idx = np.nonzero(np.abs(w) > thr * max(np.abs(w).max(), 1e-6) * 2)[0]
    if not len(idx):
        return w[:0]
    p = int(pad * SR)
    return w[max(0, idx[0] - p) : idx[-1] + p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--voice", default="Minh Quân")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-vram-gb", type=float, default=4.5)
    a = ap.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb / total))
    from vieneu import Vieneu

    tts = Vieneu(device="cuda", backend="pytorch", max_batch_size=a.batch)
    rows = [json.loads(x) for x in open(a.text, encoding="utf-8")]
    rows = rows[: a.limit or None]
    wavs = os.path.join(a.out_dir, "wavs")
    os.makedirs(wavs, exist_ok=True)
    todo = [r for r in rows if not os.path.exists(f"{wavs}/{r['id']}.wav")]
    rs = torchaudio.transforms.Resample(tts.sample_rate, SR)
    t0, audio = time.time(), 0.0
    for k in range(0, len(todo), a.batch * 4):
        b = todo[k : k + a.batch * 4]
        # Watermark off: it would be learned as noise by the student model.
        out = tts.infer_batch([r["text"] for r in b], voice=a.voice, apply_watermark=False, batch_size=a.batch)
        for r, w in zip(b, out):
            w = trim(rs(torch.from_numpy(np.asarray(w, dtype=np.float32))).numpy())
            if len(w) < SR // 3:
                continue
            tmp = f"{wavs}/{r['id']}.tmp"
            sf.write(tmp, w, SR, format="WAV", subtype="PCM_16")
            os.replace(tmp, f"{wavs}/{r['id']}.wav")
            audio += len(w) / SR
        el = time.time() - t0
        print(f"{k + len(b)}/{len(todo)} audio={audio / 60:.1f}min elapsed={el:.0f}s speed={audio / el:.1f}x "
              f"vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
