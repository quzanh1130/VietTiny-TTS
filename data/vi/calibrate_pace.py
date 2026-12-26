"""Shift predicted log-durations so training clips keep their true total length (MSE on logs runs short).

python data/vi/calibrate_pace.py in.pt out.pt [manifest]
"""
import json, random, sys

import numpy as np
import torch

sys.path.insert(0, "src")
from chotu_tts.models.v03 import ChotuV03Predictor  # noqa: E402

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
key = next(k for k in ("pred_state_dict", "predictor_state_dict", "model_state_dict") if k in ck)
m = ChotuV03Predictor(ck.get("predictor_config") or ck["model_config"]).eval()
m.load_state_dict(ck[key])
manifest = sys.argv[3] if len(sys.argv) > 3 else "datasets/vi/train.jsonl"  # not the held-out set
rows = [json.loads(x) for x in open(manifest, encoding="utf-8")]
rows = random.Random(0).sample(rows, min(800, len(rows)))
P, T = [], []
with torch.inference_mode():
    for r in rows:
        z = np.load(r["feat_path"])
        P.append(m.encode_phonemes(torch.from_numpy(z["ids"])[None], torch.tensor([r["spk_id"]]))[1][0].numpy())
        T.append(z["durs"])
P, T = np.concatenate(P), np.concatenate(T)
ratio = lambda s: np.maximum(np.round(np.exp(np.clip(P + s, 0, 4.5))), 1).sum() / T.sum()
shift = min(np.arange(-0.4, 0.4, 0.005), key=lambda s: abs(ratio(s) - 1))
print(f"length ratio {ratio(0):.3f} -> {ratio(shift):.3f} with shift {shift:+.3f}")
ck[key] = {k: v.clone() for k, v in ck[key].items()}
ck[key]["rhythm.head.2.bias" if m.rhythm is not None else "dur_head.2.bias"] += float(shift)
torch.save(ck, sys.argv[2])
