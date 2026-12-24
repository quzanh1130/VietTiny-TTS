"""Convert the released English checkpoint into init files for train.py / train_vocoder.py."""
import sys
import torch

src, out = sys.argv[1:3]
c = torch.load(src, map_location="cpu", weights_only=True)
sd = dict(c["pred_state_dict"])
vt = sd["voice_table"].clone()
vt[0] = vt[c["voices"].index("am_michael")]  # our single speaker is spk_id 0, male
sd["voice_table"] = vt
torch.save({"step": 0, "model_config": c["predictor_config"], "model_state_dict": sd}, f"{out}/pred.pt")
torch.save({"vocoder_config": c["vocoder_config"], "vocoder_state_dict": c["vocoder_state_dict"]}, f"{out}/voc.pt")
print(c["voices"], "disc", {k.split(".")[0] for k in c["disc_state_dict"]})
