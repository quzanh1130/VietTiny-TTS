"""Bambu Breeze reads datasets/vi_bb/<voice>/text.jsonl, sentence by sentence with 0.2 s in between -> wavs/<id>.wav (24 kHz).

python data/vi/generate_bambu.py bambu_repo [limit]      # bambu_repo: huggingface.co/Achilles822/bambu-breeze; about 5 GB of GPU memory
text.jsonl rows: {"id", "text", "raw"}, raw being the text as Bambu gets it. Folders: see BAMBU in train_shared.sh.
"""
import json, os, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

repo, limit = Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.path.insert(0, str(repo / "code"))
from bambu_batch import synth_batch  # noqa: E402
from bambu_server import BambuServer  # noqa: E402
from may_kokoro.tokens import encode_ids  # noqa: E402
from text_tools import split_sentences  # noqa: E402

T = BambuServer(str(repo / "weights/bambu-breeze-v1-fp16.safetensors"), str(repo / "config.yml"), str(repo / "voices"), compile=False)
D = Path("datasets/vi_bb")
jobs = [(v.name, json.loads(x)) for v in sorted(D.iterdir()) for x in open(v / "text.jsonl", encoding="utf-8")]
jobs = [(v, r) for v, r in jobs if not (D / v / f"wavs/{r['id']}.wav").exists()][:limit]
for a in range(0, len(jobs), 24):
    part, todo, done = jobs[a : a + 24], [], {}
    for k, (v, r) in enumerate(part):
        p = [encode_ids(s, "vi") for s in split_sentences(r["raw"])]
        if p and all(3 < len(x) < 480 for x in p):
            todo += [(k, n, v, x) for n, x in enumerate(p)]
    todo.sort(key=lambda s: len(s[3]))
    while todo:
        n = 16
        while n > 1 and len(todo[min(len(todo), n) - 1][3]) * n > 1900:  # long sentences in smaller batches
            n -= 1
        q, todo = todo[:n], todo[n:]
        for s, y in zip(q, synth_batch(T.m, T.smp, [x[3] for x in q], torch.stack([T.voices[x[2]] for x in q]), fp16=True)):
            done[s[:2]] = y.numpy()
    for k, (v, r) in enumerate(part):
        w = [x for key in sorted(x for x in done if x[0] == k) for x in (np.zeros(4800, np.float32), done[key])][1:]
        if not w:
            continue
        w = np.concatenate(w)
        i = np.flatnonzero(np.abs(w) > 0.02 * np.abs(w).max())
        w = w[max(0, i[0] - 1920) : i[-1] + 1920]
        f = D / v / f"wavs/{r['id']}"
        f.parent.mkdir(exist_ok=True)
        sf.write(f"{f}.tmp", w * min(1, 0.98 / np.abs(w).max()), 24000, format="WAV", subtype="PCM_16")
        os.replace(f"{f}.tmp", f"{f}.wav")
    print(min(a + 24, len(jobs)), "/", len(jobs), flush=True)
