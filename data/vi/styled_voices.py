"""Glue for the styled passages (build_styled.py, generate_voxcpm.py): every voice-style pair is a voice of its own.

python data/vi/styled_voices.py filter                      # after qc_asr.py: also drop clips that do not sound like the voice
python data/vi/styled_voices.py label                       # after extract.py: put the voice-style number into features and manifests
python data/vi/styled_voices.py grow old_pred.pt init.pt    # rows for them, each starting at the plain voice
python data/vi/styled_voices.py mix old_train.jsonl out_dir # training lists: styled clips x3 plus as many old clips
python data/vi/styled_voices.py apply pred.pt voc.pt voices # after training: exported <voice>.bin files take over the story reading
"""
import collections, json, os, random, sys

import numpy as np

D, FIRST = "datasets/vi_vx", 26
BASE = {"ngoc_huyen": 2, "hai_dang": 3}
number = lambda v, style: FIRST + 4 * list(BASE).index(v) + style  # noqa: E731
read = lambda f: [json.loads(x) for x in open(f, encoding="utf-8")]  # noqa: E731


def write(f, rows):
    with open(f, "w", encoding="utf-8") as h:
        h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def filter_clips():
    import soundfile as sf
    import torch

    from training.perceptual import SpeakerEmbedding

    net = SpeakerEmbedding().cuda().eval()
    for v in BASE:
        qc, E = read(f"{D}/{v}/qc.jsonl"), []
        style = {r["id"]: r["style"] for r in read(f"{D}/{v}/text.jsonl")}
        for r in qc:
            w, sr = sf.read(f"{D}/{v}/wavs/{r['id']}.wav", dtype="float32")
            with torch.no_grad():
                E.append(torch.nn.functional.normalize(net(torch.from_numpy(w)[None].cuda(), sr).float(), dim=-1)[0].cpu())
        E = torch.stack(E)
        ok = torch.tensor([r["ser"] <= 0.15 for r in qc])
        like = E @ torch.nn.functional.normalize(E[ok].mean(0), dim=0)
        rate = torch.tensor([len(r["text"].split()) / r["dur"] for r in qc])
        cut = torch.quantile(like[ok], 0.07)
        far, odd = like < cut, (rate < rate.median() * 0.6) | (rate > rate.median() * 1.5)
        for i, r in enumerate(qc):
            r["like"] = round(float(like[i]), 3)
            if far[i] or odd[i]:
                r["ser"], r["asr"] = 9.0, ""
        os.replace(f"{D}/{v}/qc.jsonl", f"{D}/{v}/qc_all.jsonl")
        write(f"{D}/{v}/qc.jsonl", qc)
        kept = collections.Counter(style[r["id"]] for r in qc if r["ser"] <= 0.15)
        print(v, f"{len(qc)} clips, wrong words {int((~ok).sum())}, other voice {int(far.sum())} (below {cut:.2f}), odd pace {int(odd.sum())}, kept {dict(sorted(kept.items()))}")


def label():
    for v in BASE:
        style = {r["id"]: r["style"] for r in read(f"{D}/{v}/text.jsonl")}
        for part in ("train", "heldout"):
            rows = read(f"{D}/{v}/{part}.jsonl")
            for r in rows:
                r["spk_id"] = number(v, style[r["id"]])
                z = dict(np.load(r["feat_path"]))
                z["spk_id"] = np.int64(r["spk_id"])
                np.savez(r["feat_path"], **z)
            write(f"{D}/{v}/{part}.jsonl", rows)
            print(v, part, len(rows), f"{sum(r['n_frames'] for r in rows) / 288000:.2f} h", dict(collections.Counter(r["spk_id"] for r in rows)))


def grow(old, out):
    import torch

    c = torch.load(old, map_location="cpu", weights_only=False)
    t = c["model_state_dict"]["voice_table"]
    assert len(t) == FIRST
    torch.manual_seed(0)
    new = torch.stack([t[b] + 0.15 * t.std() * torch.randn(t.shape[1]) for b in BASE.values() for _ in range(4)])
    sd = {**c["model_state_dict"], "voice_table": torch.cat([t, new])}
    torch.save({"step": 0, "model_config": {**c["model_config"], "num_speakers": len(t) + len(new)}, "model_state_dict": sd}, out)
    print("voices", len(t) + len(new))


def mix(old, out):
    rnd = random.Random(0)
    new = [r for v in BASE for r in read(f"{D}/{v}/train.jsonl")]
    rows = new * 3 + rnd.sample(read(old), 3 * len(new))
    rnd.shuffle(rows)
    write(f"{out}/train.jsonl", rows)
    write(f"{out}/train_80.jsonl", [r for r in rows if r["n_frames"] >= 80])
    write(f"{out}/heldout.jsonl", [r for v in BASE for r in read(f"{D}/{v}/heldout.jsonl")])
    print(len(new), "styled clips,", len(rows), "rows")


def apply(pred, voc, out):
    """Rhythm and phrasing (the encoder's part of the voice) from style 1, timbre (decoder and vocoder) from the plain voice."""
    from training.export_neural import load

    p, _, table = load(pred, voc)
    for v, b in BASE.items():
        x = table[b].clone()
        x[: p.enc_dim] = table[number(v, 1)][: p.enc_dim]
        x.numpy().astype(np.float32).tofile(f"{out}/{v}.bin")


if __name__ == "__main__":
    {"filter": filter_clips, "label": label, "grow": grow, "mix": mix, "apply": apply}[sys.argv[1]](*sys.argv[2:])
