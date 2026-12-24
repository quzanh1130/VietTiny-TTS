"""How closely predicted pitch follows the teacher on held-out clips (teacher durations, so contours line up).

python data/vi/prosody_eval.py name=ckpt [name=ckpt ...]
Prints contour correlation, error in semitones, pitch range relative to the teacher, the same for the last
fifth of each sentence, and the correlation of predicted log-durations.
"""
import json, sys

import numpy as np
import torch

sys.path[:0] = ["src", "."]
from chotu_tts.models.v03 import ChotuV03Predictor  # noqa: E402
from training.dataset import frame_positions  # noqa: E402
from training.train import predictor_outputs  # noqa: E402

import os  # noqa: E402

rows = [json.loads(x) for x in open(os.environ.get("MANIFEST", "datasets/vi_mv/heldout.jsonl"), encoding="utf-8")]
if os.environ.get("ENDS"):  # e.g. ENDS=? for questions only
    rows = [r for r in rows if r["text"].endswith(os.environ["ENDS"])]
torch.set_num_threads(4)


def stats(p, t):
    a, b = p - p.mean(), t - t.mean()
    return [(a @ b) / np.sqrt((a @ a) * (b @ b) + 1e-9), np.sqrt(((a - b) ** 2).mean()), p.std() / t.std()]


print(f"{'':10s} pitch corr | error st | range vs teacher || sentence end: corr | error | range || duration corr")
for arg in sys.argv[1:]:
    name, f = arg.split("=")
    c = torch.load(f, map_location="cpu", weights_only=False)
    m = ChotuV03Predictor(c.get("model_config") or c["predictor_config"]).eval()
    m.load_state_dict(c.get("model_state_dict") or c["predictor_state_dict"])
    R = []
    for r in rows:
        z = np.load(r["feat_path"])
        T = len(z["log_f0"])
        d = z["durs"]
        with torch.inference_mode():
            ids, spk = torch.from_numpy(z["ids"])[None], torch.tensor([r["spk_id"]])
            phon, pos = frame_positions(d, 0, T)
            o = predictor_outputs(m, {"ids": ids, "spk": spk, "p_mask": None, "f_mask": None,
                                      "p2f": torch.from_numpy(phon)[None].long(), "pos": torch.from_numpy(pos)[None]})
            ld = o["log_dur"]
        lf0 = o["lf0"][0].numpy() * 12 / np.log(2)
        v = (z["voicing"] > 0.5)
        g = z["log_f0"] * 12 / np.log(2)
        e = v & (np.arange(T) >= 0.8 * T)
        if e.sum() < 10:
            continue
        R.append(stats(lf0[v], g[v]) + stats(lf0[e], g[e]) + [np.corrcoef(ld[0].numpy(), np.log(np.maximum(d, 1)))[0, 1]])
    x = np.mean(R, 0)
    print(f"{name:10s} {x[0]:.3f}      | {x[1]:.2f}     | {x[2]:.2f}             || {x[3]:.3f} | {x[4]:.2f} | {x[5]:.2f} || {x[6]:.3f}   (n={len(R)})", flush=True)
