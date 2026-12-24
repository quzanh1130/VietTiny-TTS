"""aligned.jsonl -> 80 Hz feature .npz files + train/held-out manifests (training/README.md contract)."""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import compute_log_energy_80hz, extract_80hz_features, n_frames_80hz  # noqa: E402


def one(job):
    d, r = job
    w, _ = sf.read(f"{d}/wavs/{r['id']}.wav", dtype="float32")
    T = n_frames_80hz(len(w))
    assert sum(r["durs"]) == T, r["id"]
    f = extract_80hz_features(w, T)
    assert all(np.isfinite(x).all() and len(x) == T for x in f.values()), r["id"]
    return r, f, compute_log_energy_80hz(w, T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/vi")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--spk-id", type=int, default=0)
    ap.add_argument("--energy-from", help="features_meta.json whose energy mean/std to reuse (same voice, other dataset)")
    ap.add_argument("--heldout", type=int, default=60)
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    os.makedirs(f"{d}/feats", exist_ok=True)
    rows = [json.loads(x) for x in open(f"{d}/aligned.jsonl", encoding="utf-8")]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, [(d, r) for r in rows], chunksize=8))
    e = np.concatenate([x[2] for x in res])
    mean, std = float(e.mean()), float(e.std())
    if a.energy_from:
        m = json.load(open(a.energy_from))
        mean, std = m["energy_mean"], m["energy_std"]
    out = []
    for r, f, le in res:
        p = f"{d}/feats/{r['id']}.npz"
        np.savez(p, ids=np.array(r["ids"], np.int64), spk_id=np.int64(a.spk_id), durs=np.array(r["durs"], np.int64),
                 energy=((le - mean) / std).astype(np.float32), **f)
        out.append({"id": r["id"], "text": r["text"], "phonemes": r["phonemes"], "spk_id": a.spk_id,
                    "audio_path": f"{d}/wavs/{r['id']}.wav", "feat_path": p, "n_frames": len(le)})
    for name, part in (("heldout", out[: a.heldout]), ("train", out[a.heldout :])):
        with open(f"{d}/{name}.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in part)
    json.dump({"energy_mean": mean, "energy_std": std, "n": len(out)}, open(f"{d}/features_meta.json", "w"))
    print(f"features {len(out)} clips, {len(e) / 80 / 3600:.2f} h")


if __name__ == "__main__":
    main()
