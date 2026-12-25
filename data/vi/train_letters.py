"""Letters -> sounds for English words that are in no dictionary: a tiny transformer with CTC, taught by sea-g2p.

python data/vi/train_letters.py words.txt web/letters.onnx     # words.txt: one lowercase word per line
"""
import json, random, re, sys
from multiprocessing import Pool

import torch
import torch.nn as nn
import torch.nn.functional as F

UP, LETTERS = 3, "\0abcdefghijklmnopqrstuvwxyz'"


def phones(w):
    global G
    try:
        G
    except NameError:
        from sea_g2p import G2P

        G = G2P()
    p = G.convert(f"with {w} street").split(" ")[1:-1]
    return (w, p[0]) if len(p) == 1 and 0 < len(p[0]) < UP * len(w) else None  # several pieces: sea-g2p does not know it either


class Letters(nn.Module):
    def __init__(self, n_out, dim=128, layers=4):
        super().__init__()
        self.emb, self.up = nn.Embedding(len(LETTERS), dim), nn.Linear(dim, dim * UP)
        self.pos = nn.Parameter(torch.randn(1, 96, dim) * 0.02)
        self.conv = nn.ModuleList(nn.Conv1d(dim, dim, 5, padding=2, groups=dim) for _ in range(layers))
        self.qkv = nn.ModuleList(nn.Linear(dim, 3 * dim) for _ in range(layers))
        self.o = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
        self.a = nn.ModuleList(nn.Linear(dim, 2 * dim) for _ in range(layers))
        self.b = nn.ModuleList(nn.Linear(2 * dim, dim) for _ in range(layers))
        self.n1, self.n2 = (nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers)) for _ in range(2))
        self.out, self.drop = nn.Linear(dim, n_out), nn.Dropout(0.1)

    def forward(self, ids):
        """ids: (batch, letters), 0 = padding -> (batch, UP * letters, sounds), sound 0 = blank."""
        b, t = ids.shape
        pad = (ids == 0)[:, :, None].expand(-1, -1, UP).reshape(b, -1)
        x = self.up(self.emb(ids)).view(b, t * UP, -1)
        x = x + self.pos[:, : t * UP]
        for i in range(len(self.o)):
            h = self.n1[i](x)
            h = h + self.conv[i]((h * ~pad[..., None]).transpose(1, 2)).transpose(1, 2)
            q, k, v = (y.view(b, t * UP, 4, -1).transpose(1, 2) for y in self.qkv[i](h).chunk(3, -1))
            w = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
            w = w.masked_fill(pad[:, None, None], -1e4).softmax(-1)
            x = x + self.drop(self.o[i]((w @ v).transpose(1, 2).reshape(b, t * UP, -1)))
            x = x + self.drop(self.b[i](F.gelu(self.a[i](self.n2[i](x)))))
        return self.out(x)


def batch(rows, sounds, dev):
    m = max(len(w) for w, _ in rows)
    x = torch.tensor([[LETTERS.index(c) for c in w] + [0] * (m - len(w)) for w, _ in rows])
    y = torch.tensor([sounds.index(c) for _, p in rows for c in p])
    return x.to(dev), y.to(dev), torch.tensor([len(w) * UP for w, _ in rows]), torch.tensor([len(p) for _, p in rows])


def decode(best, sounds):
    return "".join(sounds[a] for a, b in zip(best, [0] + best[:-1]) if a and a != b)


def main():
    words = sorted({w for w in open(sys.argv[1]).read().split() if re.fullmatch(r"[a-z]+", w) and 3 <= len(w) <= 24})
    with Pool(6) as p:
        rows = [r for r in p.imap(phones, words, chunksize=1000) if r]
    random.Random(0).shuffle(rows)
    sounds = ["", *sorted({c for _, p in rows for c in p})]
    test, rows = rows[:3000], rows[3000:]
    print(len(rows), "words,", len(sounds), "sounds", flush=True)
    torch.manual_seed(0)
    dev, steps, bs = "cuda", 24000, 256
    m = Letters(len(sounds)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps, pct_start=0.05)
    rows.sort(key=lambda r: len(r[0]))
    rng = random.Random(1)
    for s in range(1, steps + 1):
        k = rng.randrange(len(rows) - bs)  # neighbours in length: little padding
        x, y, lx, ly = batch(rows[k : k + bs], sounds, dev)
        with torch.autocast("cuda", torch.bfloat16):
            z = m(x)
        loss = F.ctc_loss(z.float().log_softmax(-1).transpose(0, 1), y, lx, ly, zero_infinity=True)
        opt.zero_grad(), loss.backward(), nn.utils.clip_grad_norm_(m.parameters(), 1.0), opt.step(), sched.step()
        if s % 6000 == 0:
            print(s, round(loss.item(), 4), flush=True)
    m = m.cpu().eval()
    import onnx
    from onnxruntime import InferenceSession
    from onnxruntime.quantization import QuantType, quantize_dynamic

    f = sys.argv[2]
    torch.onnx.export(m, (torch.ones(2, 7, dtype=torch.long),), f + ".tmp", input_names=["letters"], output_names=["sounds"],
                      dynamic_axes={"letters": {0: "b", 1: "t"}, "sounds": {0: "b", 1: "u"}}, opset_version=17, dynamo=False)
    quantize_dynamic(f + ".tmp", f, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    g = onnx.load(f)
    onnx.helper.set_model_props(g, {"sounds": json.dumps(sounds, ensure_ascii=False)})
    onnx.save(g, f)
    s, strip, ok, near = InferenceSession(f), lambda p: re.sub("[ˈˌ]", "", p), 0, 0
    for w, p in test:
        q = decode(s.run(None, {"letters": [[LETTERS.index(c) for c in w]]})[0][0].argmax(-1).tolist(), sounds)
        ok += q == p
        near += strip(q) == strip(p)
    print(f"unseen words: {ok / len(test):.1%} exact, {near / len(test):.1%} apart from stress", flush=True)
    json.dump(sounds, open(f.replace(".onnx", ".json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
