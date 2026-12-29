"""Glue for the styled passages (build_styled.py, generate_voxcpm.py): every voice-style pair is a voice of its own.

python data/vi/styled_voices.py filter                      # after qc_asr.py: also drop clips that do not sound like the voice
python data/vi/styled_voices.py label                       # after extract.py: put the voice-style number into features and manifests
python data/vi/styled_voices.py grow old_pred.pt init.pt    # rows for them, each starting at the plain voice
python data/vi/styled_voices.py mix old_train.jsonl out_dir # training lists: styled clips x3 plus as many old clips
python data/vi/styled_voices.py apply pred.pt voc.pt voices # after training: exported <voice>.bin files take over the story reading
python data/vi/styled_voices.py english pred.pt voices       # voices/en/<voice>.bin: half their own reading, half the American rows 56 (woman) and 57 (man)

The first two voices have a number for each style; the other 22 (ROUND=2) have one number each for all their styled clips.
"""
import collections, json, os, random, sys

import numpy as np

D, FIRST = "datasets/vi_vx", 26
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voices import VOICES  # noqa: E402

ONE = {"ngoc_huyen": 2, "hai_dang": 3}
TWO = {v: k for k, v, *_ in VOICES if v not in ("minh_quan", "adam", *ONE)}
ROUND = int(os.environ.get("ROUND", 1))
BASE = ONE if ROUND == 1 else TWO  # voices this round adds
if os.environ.get("ONLY"):
    BASE = {v: BASE[v] for v in os.environ["ONLY"].split()}
number = lambda v, style: FIRST + 4 * list(ONE).index(v) + style if v in ONE else FIRST + 4 * len(ONE) + list(TWO).index(v)  # noqa: E731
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
    assert len(t) == (FIRST if ROUND == 1 else number(next(iter(TWO)), 1))
    torch.manual_seed(0)
    new = torch.stack([t[b] + 0.15 * t.std() * torch.randn(t.shape[1]) for b in BASE.values() for _ in range(4 if ROUND == 1 else 1)])
    if ROUND == 2:  # start from what story reading changed in the first two voices
        e = c["model_config"]["enc_dim"]
        new[:, :e] += torch.stack([t[number(v, 1)][:e] - t[b][:e] for v, b in ONE.items()]).mean(0)
    sd = {**c["model_state_dict"], "voice_table": torch.cat([t, new])}
    torch.save({"step": 0, "model_config": {**c["model_config"], "num_speakers": len(t) + len(new)}, "model_state_dict": sd}, out)
    print("voices", len(t) + len(new))


def mix(old, out):
    rnd = random.Random(0)
    new = [r for v in BASE for r in read(f"{D}/{v}/train.jsonl")]
    times, old = (3, read(old)) if ROUND == 1 else (2, read(old))
    rows = new * times + rnd.sample(old, min(len(old), times * len(new)))
    rnd.shuffle(rows)
    write(f"{out}/train.jsonl", rows)
    write(f"{out}/train_80.jsonl", [r for r in rows if r["n_frames"] >= 80])
    write(f"{out}/heldout.jsonl", [r for v in BASE for r in read(f"{D}/{v}/heldout.jsonl")])
    print(len(new), "styled clips,", len(rows), "rows")


def apply(pred, voc, out):
    """Rhythm and phrasing (the encoder's part of the voice) from style 1, timbre (decoder and vocoder) from the plain voice."""
    from training.export_neural import load

    p, _, table = load(pred, voc)
    for v, b in {**ONE, **(TWO if ROUND == 2 else {})}.items():
        x = table[b].clone()
        x[: p.enc_dim] = table[number(v, 1)][: p.enc_dim]
        x.numpy().astype(np.float32).tofile(f"{out}/{v}.bin")


def english(pred, out):
    """The encoder's part of the voice for all-English sentences."""
    import torch

    c = torch.load(pred, map_location="cpu", weights_only=False)
    t, e = c["model_state_dict"]["voice_table"], c["model_config"]["enc_dim"]
    os.makedirs(f"{out}/en", exist_ok=True)
    for _, v, _, group in VOICES:
        if v in ONE or v in TWO:
            american = t[56 if group.startswith("Nữ") else 57]
            ((t[number(v, 1)] + american) / 2)[:e].numpy().astype(np.float32).tofile(f"{out}/en/{v}.bin")


if __name__ == "__main__":
    {"filter": filter_clips, "label": label, "grow": grow, "mix": mix, "apply": apply, "english": english}[sys.argv[1]](*sys.argv[2:])
