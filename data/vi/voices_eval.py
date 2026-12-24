"""Read the held-out sentences in every voice (PyTorch): runs/vi/eval/<tag>_<voice>/<id>.wav

python data/vi/voices_eval.py <tag> <vocoder-stage checkpoint>
"""
import json, os, sys

import numpy as np
import soundfile as sf
import torch

sys.path[:0] = ["src", os.path.dirname(os.path.abspath(__file__))]
from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder  # noqa: E402
from evaluate import sentences  # noqa: E402
from sea_g2p import G2P, Normalizer  # noqa: E402
from voices import VOICES  # noqa: E402

tag, ck = sys.argv[1:3]
c = torch.load(ck, map_location="cpu", weights_only=False)
p = ChotuV03Predictor(c["predictor_config"]).eval()
p.load_state_dict(c["predictor_state_dict"])
v = ChotuV03Vocoder(c["vocoder_config"]).eval()
v.load_state_dict(c["vocoder_state_dict"])
vocab = json.load(open("datasets/vi/vocab.json", encoding="utf-8"))
n, g = Normalizer(), G2P()
torch.set_num_threads(4)
ids = [(i, torch.tensor([[0] + [vocab[x] for x in g.convert(n.normalize(t)) if x in vocab] + [0]])) for i, t in sentences()]
with torch.inference_mode():
    for k, slug, *_ in VOICES:
        os.makedirs(f"runs/vi/eval/{tag}_{slug}", exist_ok=True)
        vec = p.voice_table[k : k + 1]
        for i, x in ids:
            _, a, b, mc, bp, la, e = p.infer_from_voice(x, vec)
            w = v(a, b, mc, bp, la, e, vec[:, p.enc_dim :])[0].numpy()
            sf.write(f"runs/vi/eval/{tag}_{slug}/{i}.wav", np.clip(w, -1, 1), 24000)
print("ok")
