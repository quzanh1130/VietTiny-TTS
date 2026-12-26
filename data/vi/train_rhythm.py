"""Teach the rhythm network phoneme lengths on its own (fast), before the whole predictor is tuned with it.

python data/vi/train_rhythm.py old_pred.pt out.pt steps train.jsonl[,more.jsonl] heldout.jsonl[,more.jsonl]
"""
import json, math, random, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, "src")
from chotu_tts.models.v03 import ChotuV03Predictor  # noqa: E402

SPACE, VOCAB = 16, json.load(open("datasets/vi/vocab.json", encoding="utf-8"))
assert VOCAB[" "] == SPACE
PUNCT = [VOCAB[c] for c in ",.?!"]


def load(paths):
    def one(r):
        z = np.load(r["feat_path"])
        kind = "passage" if "/vi_st/" in r["feat_path"] else "english" if "/en/" in r["feat_path"] else "sentence"
        return r["spk_id"], torch.tensor(z["ids"].astype(np.int64)), torch.tensor(z["durs"].astype(np.float32)), kind

    rows = [json.loads(x) for p in paths.split(",") for x in open(p, encoding="utf-8")]
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, rows))


def collate(b):
    pad = torch.nn.utils.rnn.pad_sequence
    ids = pad([x[1] for x in b], True, 178).cuda()
    d = pad([x[2] for x in b], True, 0.0).cuda()
    return torch.tensor([x[0] for x in b]).cuda(), ids, d, (ids != 178).float()


def report(fn, data):
    """fn(spk, ids, mask) -> log lengths. Syllable-length correlation and spread, and the same for pauses at punctuation."""
    out = {}
    data = sorted(data, key=lambda r: len(r[1]))
    for a in range(0, len(data), 64):
        b = data[a : a + 64]
        spk, ids, _, mask = collate(b)
        with torch.no_grad():
            y = fn(spk, ids, mask).float().exp().cpu().numpy()
        for (_, x, t, kind), q in zip(b, y):
            x, t = x.numpy(), t.numpy()
            cut = [0] + [j for j in range(len(x)) if x[j] == SPACE] + [len(x) - 1]
            w = [(u + 1, v) for u, v in zip(cut, cut[1:]) if v > u + 1]
            if len(w) < 5:
                continue
            z, p = (np.log([s[u:v].sum() for u, v in w]) for s in (t, q))
            o = out.setdefault(kind, ([], [], [], []))
            o[0].append(np.corrcoef(z, p)[0, 1])
            o[1].append(p.std() / z.std())
            for j in cut[1:-1]:
                if x[j - 1] in PUNCT:
                    o[2].append(t[j])
                    o[3].append(q[j])
    return " | ".join(f"{k}: syl {np.mean(o[0]):.3f}/{np.mean(o[1]):.0%} pause {np.corrcoef(o[2], o[3])[0, 1]:.2f}/{np.std(o[3]) / np.std(o[2]):.0%}"
                      for k, o in sorted(out.items()))


def main():
    old, dst, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    torch.manual_seed(0)
    random.seed(0)
    ck = torch.load(old, map_location="cpu", weights_only=False)
    base = ChotuV03Predictor(ck["model_config"]).cuda().eval()
    base.load_state_dict(ck["model_state_dict"])
    cfg = {**ck["model_config"], "rhythm": {"dim": 160, "layers": 4}}
    model = ChotuV03Predictor(cfg).cuda()
    model.load_state_dict(ck["model_state_dict"], strict=False)
    net, table = model.rhythm.train(), model.voice_table.detach()[:, : model.enc_dim]
    tr, va = load(sys.argv[4]), load(sys.argv[5])
    print(len(tr), "clips", len(va), "held out", flush=True)
    print("before:", report(lambda s, i, m: base.encode_phonemes(i, s, m)[1], va), flush=True)
    order = sorted(range(len(tr)), key=lambda i: len(tr[i][1]) + random.random() * 20)
    batches = [order[i : i + 64] for i in range(0, len(order), 64)]
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05, betas=(0.9, 0.98))
    t0 = time.time()
    for st in range(steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1, (st + 1) / 300) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * st / steps)))
        spk, ids, d, m = collate([tr[j] for j in random.choice(batches)])
        with torch.autocast("cuda", torch.bfloat16):
            y = net(ids, table[spk], m)[1]
        loss = ((y.float() - d.clamp(min=1).log()) ** 2 * m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (st + 1) % max(1, steps // 4) == 0:
            net.eval()
            print(f"{st + 1} {time.time() - t0:.0f}s {loss.item():.4f}", report(lambda s, i, k: net(i, table[s], k)[1], va), flush=True)
            net.train()
    torch.save({"step": 0, "model_config": model.config(), "model_state_dict": model.state_dict()}, dst)


if __name__ == "__main__":
    main()
