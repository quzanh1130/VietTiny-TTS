"""Give a trained model room for the new voices.

python data/vi/grow_voices.py pred old_pred.pt init.pt                   # new voices start near an old one of the same gender and region
python data/vi/grow_voices.py voc old_vocoder_ckpt.pt new_pred.pt out.pt # vocoder checkpoint to continue, driven by the new predictor
"""
import sys

import torch

sys.path.insert(0, "data/vi")
from voices import VOICES  # noqa: E402

load = lambda f: torch.load(f, map_location="cpu", weights_only=False)
if sys.argv[1] == "pred":
    c = load(sys.argv[2])
    sd, old = dict(c["model_state_dict"]), c["model_state_dict"]["voice_table"]
    torch.manual_seed(0)
    rows = [old]
    for k, slug, _, group in VOICES[len(old):]:
        like = [i for i, _, _, g in VOICES[1 : len(old)] if g == group]
        rows.append((old[like].mean(0) + 0.3 * old.std() * torch.randn(old.shape[1]))[None])
        print(slug, "starts near", [VOICES[i][1] for i in like])
    sd["voice_table"] = torch.cat(rows)
    torch.save({"step": 0, "model_config": {**c["model_config"], "num_speakers": len(VOICES)}, "model_state_dict": sd}, sys.argv[3])
else:
    v, p = load(sys.argv[2]), load(sys.argv[3])
    v["predictor_config"], v["predictor_state_dict"] = p["model_config"], p["model_state_dict"]
    torch.save(v, sys.argv[4])
