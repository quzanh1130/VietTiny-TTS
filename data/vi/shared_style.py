"""One way of reading for all voices (v0.7): train it, then pack it with the sound network into viettiny.pt.

python data/vi/shared_style.py middle run train.jsonl ...       # middle pitch of every speaker -> run/middle.json
export MIDDLE_PITCH=run/middle.json
python data/vi/shared_style.py data run train.jsonl ... -- heldout.jsonl ...   # lengths and melody of every clip -> run/style_data.pt
python data/vi/shared_style.py train run style_a.pt 12000 0                    # plain error
python data/vi/shared_style.py train run style_b.pt 8000 0.05 style_a.pt       # plus a judge that compares the melody with real ones
python data/vi/shared_style.py pace run style_b.pt                             # give the clips their true length back
python data/vi/shared_style.py follow old_pred.pt pred_init.pt                 # start of the sound network: it follows a given melody
python data/vi/shared_style.py start pred.pt old_voc.pt sound_init.pt          # that network and a trained vocoder, to go on together
python data/vi/shared_style.py release sound.pt run/style_b.pt viettiny.pt     # sound.pt: what training/train_vocoder.py saved

Every length is measured against the voice's own average, every pitch against its middle pitch: what is left is the way of reading.
"""
import json, math, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "data/vi")]
import styled_voices as S  # noqa: E402
from chotu_tts.models.v03 import ChotuV03Predictor  # noqa: E402
from chotu_tts.models.v03.reading_style import SPACE, SharedRhythm, Style  # noqa: E402
from voices import BAMBU, RELEASED, VOICES  # noqa: E402
from word_joints import joints  # noqa: E402

VOCAB = json.loads((ROOT / "models/viettiny/vocab.json").read_text(encoding="utf-8"))
PUNCT = [VOCAB[c] for c in ",.?!"]
MARKS = [VOCAB[c] for c in "ˈˌː"]
ACCENT = {k: ("Bắc", "Trung", "Nam").index(g.split(", ")[1]) for k, _, _, g in VOICES + BAMBU}
TWO = list(S.TWO.values())
NOBODY = 66
OLD_GAIN = 1.12  # the voices from before v0.7 came out a little flatter than in v0.6
ENGLISH_PACE = 0.2  # English came out a fifth too short and swallowed small words: this gives it the length it had in v0.6
AMERICAN = 0.95  # how English is pronounced: with half of it, one sound in thirteen was lost or wrong. Not 1, or the voices could not be told apart
SHORTEST = 3  # frames of 12.5 ms: shorter English sounds are not heard


def accent(s):
    """0 Northern, 1 Central, 2 Southern, 3 American. Rows 26-33 and 34-55 are the expressive readings of styled_voices.py."""
    return ACCENT[s] if s in ACCENT else 0 if s < 34 else ACCENT[TWO[s - 34]] if s < 56 else 3


def rows(files):
    return [json.loads(x) for f in files for x in open(f, encoding="utf-8")]


def _pitch(r):
    z = np.load(r["feat_path"])
    return r["spk_id"], z["log_f0"][z["voicing"] > 0.5][::4]


def middle(run, *files):
    by = {}
    q = rows(files)
    random.Random(0).shuffle(q)
    for r in q:
        by.setdefault(r["spk_id"], []).append(r)
    with ProcessPoolExecutor(6) as ex:
        got = {}
        for s, x in ex.map(_pitch, [r for v in by.values() for r in v[:500]], chunksize=20):
            got.setdefault(s, []).append(x)
    json.dump({str(s): float(np.median(np.concatenate(x))) for s, x in sorted(got.items())}, open(f"{run}/middle.json", "w"))


def _clip(r):
    from training.dataset import load_sample, phoneme_prosody

    s = load_sample(r)
    p, ok = phoneme_prosody(s)
    kind = "bambu" if r["spk_id"] >= 60 else "en" if "/en" in r["feat_path"] and "vi_en" not in r["feat_path"] else "old"
    return r["spk_id"], s.ids, joints(s.ids.tolist(), r["text"], SPACE, PUNCT), np.log(np.clip(s.durs, 1, None)).astype(np.float32), p, ok, kind


def data(run, *files):
    i = files.index("--")
    with ProcessPoolExecutor(6) as ex:
        tr, va = (list(ex.map(_clip, rows(f), chunksize=50)) for f in (files[:i], files[i + 1 :]))
    length, loud = {}, {}
    for s, ids, _, d, p, *_ in tr + va:
        k = (ids != SPACE) & (ids != 0)
        length.setdefault(s, []).append(d[k])
        loud.setdefault(s, []).append(p[k, 3])
    mean = {s: float(np.concatenate(v).mean()) for s, v in length.items()}
    loud = {s: (float(np.concatenate(v).mean()), float(np.concatenate(v).std())) for s, v in loud.items()}
    for x in tr + va:
        x[4][:, 3] = np.clip((x[4][:, 3] - loud[x[0]][0]) / loud[x[0]][1], -5, 5)
    torch.save({"mean": mean, "loud": loud, "tr": tr, "va": va}, f"{run}/style_data.pt")


class Judge(nn.Module):
    """Sees length, pitch and loudness of neighbouring phonemes at three widths, together with the text."""

    def __init__(self, dim=128):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        self.emb, self.j, self.acc = nn.Embedding(179, 48), nn.Embedding(4, 16), nn.Embedding(4, 16)
        self.nets = nn.ModuleList(
            nn.ModuleList([sn(nn.Conv1d(85, dim, 5, padding=2))] + [sn(nn.Conv1d(dim, dim, 5, padding=2 * d, dilation=d)) for d in ds] + [sn(nn.Conv1d(dim, 1, 1))])
            for ds in ((1, 1), (2, 4), (4, 12)))

    def forward(self, y, ids, jo, acc, mask):
        t = torch.cat([y, self.emb(ids), self.j(jo[..., 0]), self.acc(acc)[:, None].expand(-1, ids.shape[1], -1)], -1).transpose(1, 2)
        out, feats = [], []
        for net in self.nets:
            h = t
            for c in net[:-1]:
                h = F.leaky_relu(c(h * mask[:, None]), 0.2)
                feats.append(h * mask[:, None])
            out.append(net[-1](h)[:, 0])
        return out, feats


def collate(b, mean):
    pad = lambda k, v: nn.utils.rnn.pad_sequence([torch.as_tensor(x[k]) for x in b], True, v).cuda()  # noqa: E731
    ids, d, s = pad(1, 178), pad(3, 0.0), torch.tensor([x[0] for x in b]).cuda()
    m = (ids != 178).float()
    y = torch.cat([(d - torch.tensor([mean[x[0]] for x in b]).cuda()[:, None])[..., None], pad(4, 0.0)], -1)
    return s, torch.tensor([accent(x[0]) for x in b]).cuda(), ids, pad(2, 0), y, torch.cat([m[..., None], pad(5, 0.0)], -1), m


def train(run, name, steps, adv, start=None):
    steps, adv = int(steps), float(adv)
    torch.manual_seed(0)
    random.seed(0)
    D = torch.load(f"{run}/style_data.pt", weights_only=False)
    mean = D["mean"]

    def batches(kind):
        o = sorted((x for x in D["tr"] if x[6] == kind), key=lambda x: len(x[1]) + random.random() * 15)
        return [o[i : i + 32] for i in range(0, len(o) - 31, 32)]

    P, net = [batches(k) for k in ("bambu", "old", "en")], Style().cuda().train()
    if start:
        net.load_state_dict(torch.load(f"{run}/{start}", weights_only=False)["sd"])
    lr = 2e-4 if start else 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05, betas=(0.5, 0.9) if adv else (0.9, 0.98))
    if adv:
        judge = Judge().cuda()
        oj = torch.optim.AdamW(judge.parameters(), 4e-4, betas=(0.5, 0.9))
    W, t0 = torch.tensor([3.0, 1.0, 1.5, 1.0, 1.0]).cuda(), time.time()
    for st in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (st + 1) / 300) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * st / steps)))
        s, ac, ids, jo, y, ok, m = collate(random.choice(random.choices(P, (0.5, 0.4, 0.1))[0]), mean)
        rd = torch.where(torch.rand(len(s), device="cuda") < 0.15, NOBODY, s)  # now and then no reader is named, so that the accent row learns the accent
        with torch.autocast("cuda", torch.bfloat16):
            p = net(ids, jo, ac, rd, m)
        p = p.float()
        loss = ((p - y) ** 2 * ok * W).sum() / ok.sum()
        if adv:
            seen, fake, n = torch.where(ok > 0, y, p.detach()), torch.where(ok > 0, p, p.detach()), m.sum()
            a, b = judge(seen, ids, jo, ac, m)[0], judge(fake.detach(), ids, jo, ac, m)[0]
            lj = sum(((F.relu(1 - u) + F.relu(1 + v)) * m).sum() / n for u, v in zip(a, b))
            oj.zero_grad()
            lj.backward()
            oj.step()
            b, fb = judge(fake, ids, jo, ac, m)
            with torch.no_grad():
                fa = judge(seen, ids, jo, ac, m)[1]
            fool = -sum((v * m).sum() / n for v in b) / 3
            match = sum((u - v).abs().sum() / n / u.shape[1] for u, v in zip(fa, fb)) / len(fa)
            loss = loss + adv * min(1, st / 1000) * (fool + 4 * match)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (st + 1) % max(1, steps // 20) == 0:
            print(f"{st + 1} {time.time() - t0:.0f}s loss {loss.item():.3f}", flush=True)
    torch.save({"cfg": net.cfg, "sd": net.state_dict(), "mean": mean, "loud": D["loud"]}, f"{run}/{name}")


def pace(run, name):
    """An error on log lengths runs short: find the constant that gives Bambu's clips their true length back."""
    c = torch.load(f"{run}/{name}", weights_only=False)
    net = Style(**c["cfg"]).cuda().eval()
    net.load_state_dict(c["sd"])
    P, Y = [], []
    with torch.no_grad():
        for x in [x for x in torch.load(f"{run}/style_data.pt", weights_only=False)["tr"] if x[6] == "bambu"][::8]:
            s, a, i, j, _, _, m = collate([x], c["mean"])
            P.append(net(i, j, a, s, m)[0, :, 0].cpu().numpy() + c["mean"][x[0]])
            Y.append(np.exp(x[3]))
    P, Y = np.concatenate(P), np.concatenate(Y)
    ratio = lambda s: np.maximum(np.round(np.exp(np.clip(P + s, 0, 5))), 1).sum() / Y.sum()  # noqa: E731
    c["pace"] = float(min(np.arange(-0.2, 0.2, 0.005), key=lambda s: abs(ratio(s) - 1)))
    torch.save(c, f"{run}/{name}")
    print(f"length {ratio(0):.3f} -> {ratio(c['pace']):.3f}")


def follow(src, dst):
    """The trained predictor without its rhythm network, and with room for Bambu's voices (rows 60-65, started from a voice of the same kind)."""
    c = torch.load(src, map_location="cpu", weights_only=False)
    old = {k: v for k, v in c["model_state_dict"].items() if not k.startswith("rhythm.")}
    like = [1, 3, 3, 7, 6, 2]
    t = old["voice_table"]
    old["voice_table"] = torch.cat([t, t[:1].expand(60 - len(t), -1), t[like]])  # rows 58 and 59 are not used
    m = ChotuV03Predictor({**c["model_config"], "num_speakers": 66, "rhythm": {"follow": True}})
    m.load_state_dict(old, strict=False)
    torch.save({"step": 0, "model_config": m.config(), "model_state_dict": m.state_dict()}, dst)


def start(pred, voc, dst):
    """voc: a training checkpoint of the vocoder, with its judges. The voices keep the vocoder's speaker vectors of their old rows."""
    p, v = (torch.load(f, map_location="cpu", weights_only=False) for f in (pred, voc))
    E = p["model_config"]["enc_dim"]
    sd, old = dict(p["model_state_dict"]), v["predictor_state_dict"]["voice_table"]
    table = sd["voice_table"].clone()
    table[: len(old), E:] = old[: len(table), E:]
    sd["voice_table"] = table
    torch.save({**v, "step": 0, "predictor_config": p["model_config"], "predictor_state_dict": sd}, dst)


def release(sound, style, dst):
    """All networks and the 30 voices in one file, which training/export_neural.py turns into the ONNX files."""
    c, t = (torch.load(f, map_location="cpu", weights_only=False) for f in (sound, style))
    conf, base = c["predictor_config"], {**S.ONE, **S.TWO}
    sd, cfg, E = dict(c["predictor_state_dict"]), t["cfg"], conf["enc_dim"]
    table = torch.cat([sd["voice_table"], sd["voice_table"][:, E:]], 1)  # decoder and vocoder share the second part
    net = Style(**cfg)
    net.load_state_dict(t["sd"])
    cond = lambda r, a: (net.acc.weight[a] + net.reader.weight[r]).detach()  # noqa: E731
    vec, english, K, C, M, L, Q, short = [], [], [], [], [], [], [], []
    for k, name, _, group in RELEASED:
        old = name in base
        row, us = S.number(name, 1) if old else k, 56 if group.startswith("Nữ") else 57  # how it reads; the American voice of the same sex
        vec.append(torch.cat([table[row, :E], table[k, E:]]))
        english.append(table[row, :E] * (1 - AMERICAN) + table[us, :E] * AMERICAN)
        K += [vec[-1][:E], english[-1]]
        C += [cond(row, accent(row)), (cond(row, 3) + cond(us, 3)) / 2]
        M += [t["mean"][row] + (0.0 if old else t["pace"]), (t["mean"][row] + t["mean"][us]) / 2 + ENGLISH_PACE]
        L += [torch.tensor(t["loud"][row]), (torch.tensor(t["loud"][row]) + torch.tensor(t["loud"][us])) / 2]
        Q += [[OLD_GAIN if old else 1.0], [1.0]]
        short += [0.0, math.log(SHORTEST)]
    vec = torch.stack(vec)
    shared = SharedRhythm(cfg, len(K), E, PUNCT, MARKS)
    shared.net.load_state_dict(t["sd"])
    shared.follow.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("rhythm.")})
    for name, x in dict(keys=torch.stack(K), cond=torch.stack(C), mean=torch.tensor(M), loud=torch.stack(L), gain=torch.tensor(Q), floor=torch.tensor(short)).items():
        getattr(shared, name).copy_(x)
    D = sd["voice_table"].shape[1]
    sd["voice_table"] = vec[:, :D].clone()
    torch.save({
        "version": "0.7", "voices": [v[1] for v in RELEASED], "model_config": {**conf, "num_speakers": len(RELEASED)}, "model_state_dict": sd,
        "vocoder_config": c["vocoder_config"], "vocoder_state_dict": c["vocoder_state_dict"], "vocoder_voices": vec[:, D:].clone(),
        "english_voices": torch.stack(english).clone(), "style_config": cfg, "shared_rhythm": shared.state_dict()}, dst)


if __name__ == "__main__":
    {f.__name__: f for f in (middle, data, train, pace, follow, start, release)}[sys.argv[1]](*sys.argv[2:])
