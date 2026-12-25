"""Vietnamese vocab + phoneme durations.

Trains a small one-speaker text/mel aligner (forward-sum loss, beta-binomial
prior) on the clips themselves, then takes the monotonic Viterbi path at 80 Hz.
Writes vocab.json, aligned.jsonl (ids + durs summing to the 80 Hz frame count).
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

sys.path.insert(0, str(Path(__file__).parent))
from build_text import all_vietnamese  # noqa: E402

HOP, SR = 300, 24000
NEW = ["2", "4", "5", "6", "̪", "ɗ", "-", "1", "7", "̩", "ʐ"]


def build_vocab(base):
    v = json.loads(Path(base).read_text(encoding="utf-8"))
    free = (i for i in range(1, 178) if i not in set(v.values()))  # 0 = BOS/EOS, 178 = pad
    for c in NEW:
        if c not in v:
            v[c] = next(free)
    return v


class Aligner(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        self.emb = nn.Embedding(179, d, padding_idx=178)
        self.t = nn.ModuleList([nn.Conv1d(d, d, 5, padding=2) for _ in range(2)])
        self.m = nn.ModuleList([nn.Conv1d(80 if i == 0 else d, d, 5, padding=2) for i in range(3)])
        self.t_out, self.m_out = nn.Conv1d(d, 80, 1), nn.Conv1d(d, 80, 1)

    def forward(self, ids, mel, plen):
        h = self.emb(ids).transpose(1, 2)
        for c in self.t:
            h = h + F.relu(c(h))
        g = mel
        for i, c in enumerate(self.m):
            g = F.relu(c(g)) if i == 0 else g + F.relu(c(g))
        s = -torch.cdist(self.m_out(g).transpose(1, 2).float(), self.t_out(h).transpose(1, 2).float()) ** 2 / 8
        pad = torch.arange(ids.shape[1], device=ids.device)[None] >= plen[:, None]
        return s.masked_fill(pad[:, None], -1e4)  # [B, T, P]


def log_prior(pl, tl):
    """Batched beta-binomial diagonal prior [B, T, P]."""
    t = torch.arange(1, int(tl.max()) + 1, device=pl.device, dtype=torch.float64)[None, :, None]
    k = torch.arange(int(pl.max()), device=pl.device, dtype=torch.float64)[None, None]
    n, T = (pl - 1).double()[:, None, None], tl.double()[:, None, None]
    k = torch.minimum(k, n)  # padded positions are masked elsewhere
    a, b = t, (T - t + 1).clamp(min=1)
    lg = torch.lgamma
    return (lg(n + 1) - lg(k + 1) - lg(n - k + 1) + lg(k + a) + lg(n - k + b) - lg(n + a + b)
            + lg(a + b) - lg(a) - lg(b)).float()


def toneless_ser(r):
    import re, unicodedata

    from sea_g2p import Normalizer

    toneless_ser.norm = norm = getattr(toneless_ser, "norm", None) or Normalizer()
    bare = lambda t: unicodedata.normalize("NFC", "".join(
        c for c in unicodedata.normalize("NFD", norm.normalize(t).lower()) if c not in "\u0300\u0301\u0303\u0309\u0323"))
    x, y = (re.sub(r"[^\w\s]", " ", bare(r[k])).split() for k in ("text", "asr"))
    d = list(range(len(y) + 1))
    for i, p in enumerate(x, 1):
        prev, d[0] = d[0], i
        for j, q in enumerate(y, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (p != q))
    return d[-1] / max(1, len(x))


def viterbi(lp):
    T, P = lp.shape
    q = np.full(P, -np.inf)
    q[0] = lp[0, 0]
    back = np.zeros((T, P), bool)
    for t in range(1, T):
        prev = np.concatenate(([-np.inf], q[:-1]))
        back[t] = prev > q
        q = np.maximum(prev, q) + lp[t]
    d, j = np.zeros(P, np.int64), P - 1
    for t in range(T - 1, -1, -1):
        d[j] += 1
        j -= back[t, j]
    return d, q[-1] / T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/vi")
    ap.add_argument("--base-vocab", required=True)
    ap.add_argument("--max-ser", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--prior-end", type=float, default=0.0)
    ap.add_argument("--ignore-tones", action="store_true",
                    help="Judge clips on syllables without tones: Whisper hears Central tones as other Northern ones")
    ap.add_argument("--foreign", action="store_true", help="Keep sentences that contain non-Vietnamese words")
    ap.add_argument("--init", help="Start from this aligner (e.g. another voice's), so little data is enough")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = random.Random(0)
    vocab = build_vocab(a.base_vocab)
    Path(a.dir, "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    ser = {r["id"]: toneless_ser(r) if a.ignore_tones else r["ser"]
           for r in map(json.loads, open(f"{a.dir}/qc.jsonl", encoding="utf-8"))}
    fb = torchaudio.transforms.MelSpectrogram(SR, 1024, hop_length=HOP, n_mels=80, power=1.0).cuda()
    data, bad = [], 0
    for r in map(json.loads, open(f"{a.dir}/text.jsonl", encoding="utf-8")):
        if ser.get(r["id"], 9) > a.max_ser or not (a.foreign or all_vietnamese(r["text"])) or any(c not in vocab for c in r["phonemes"]):
            bad += 1
            continue
        w, _ = sf.read(f"{a.dir}/wavs/{r['id']}.wav", dtype="float32")
        T = math.ceil(len(w) / HOP)
        ids = [0] + [vocab[c] for c in r["phonemes"]] + [0]
        if len(ids) > T:
            bad += 1
            continue
        mel = torch.log(fb(torch.from_numpy(w).cuda()) + 1e-3)[:, :T]
        data.append((r, ids, F.pad(mel, (0, T - mel.shape[1]))))
    print(f"clips={len(data)} rejected={bad} hours={sum(d[2].shape[1] for d in data) / 80 / 3600:.2f}", flush=True)
    mu = torch.cat([d[2] for d in data[:300]], 1).mean()
    sd = torch.cat([d[2] for d in data[:300]], 1).std()

    def batch(b):
        pad = nn.utils.rnn.pad_sequence
        ids = pad([torch.tensor(d[1]) for d in b], batch_first=True, padding_value=178).cuda()
        mel = pad([((d[2] - mu) / sd).T for d in b], batch_first=True).transpose(1, 2)
        pl = torch.tensor([len(d[1]) for d in b]).cuda()
        tl = torch.tensor([d[2].shape[1] for d in b]).cuda()
        return ids, mel, log_prior(pl, tl), pl, tl

    net = Aligner().cuda()
    if a.init:
        net.load_state_dict(torch.load(a.init))
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    t0 = time.time()
    for step in range(a.steps):
        ids, mel, pr, pl, tl = batch(rng.sample(data, 16))
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1, step / 100) * (0.1 if step > a.steps * 0.8 else 1)
        # Fade the diagonal prior out, otherwise it flattens phoneme durations.
        pw = min(1.0, max(a.prior_end, 1.5 - 1.5 * step / (0.6 * a.steps)))
        lp = F.log_softmax(F.pad(net(ids, mel, pl) + pw * pr, (1, 0), value=-1.0), -1).transpose(0, 1)
        tgt = torch.arange(1, ids.shape[1] + 1, device="cuda")[None].expand(len(ids), -1)
        loss = F.ctc_loss(lp, tgt, tl, pl, blank=0, zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save(net.state_dict(), f"{a.dir}/aligner.pt")
    with torch.no_grad(), open(f"{a.dir}/aligned.jsonl", "w", encoding="utf-8") as f:
        for k in range(0, len(data), 32):
            b = data[k : k + 32]
            ids, mel, pr, pl, tl = batch(b)
            lp = F.log_softmax(net(ids, mel, pl) + a.prior_end * pr, -1).cpu().numpy()
            for i, (r, x, m) in enumerate(b):
                d, score = viterbi(lp[i, : m.shape[1], : len(x)])
                assert d.sum() == m.shape[1] and d.min() >= 1
                f.write(json.dumps({**r, "ids": x, "durs": d.tolist(), "score": float(score)}, ensure_ascii=False) + "\n")
    print(f"aligned {len(data)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
