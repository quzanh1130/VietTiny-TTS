"""Starting point for the 8-voice model: trained one-voice predictor, new voices seeded from English ones of the same gender.

python data/vi/init_voices.py runs/vi2/A_9000.pt runs/init/chotu_en.pt runs/vi4/init.pt
"""
import sys

import torch

SEED = {1: "af_bella", 2: "af_heart", 3: "am_adam", 4: "am_fenrir", 5: "bf_emma", 6: "bm_lewis", 7: "af_nicole"}
src, en, out = sys.argv[1:4]
c = torch.load(src, map_location="cpu", weights_only=False)
e = torch.load(en, map_location="cpu", weights_only=False)
sd = {k: v.clone() for k, v in c["model_state_dict"].items()}
for k, name in SEED.items():
    sd["voice_table"][k] = e["pred_state_dict"]["voice_table"][e["voices"].index(name)]
torch.save({"step": 0, "model_config": c["model_config"], "model_state_dict": sd}, out)
