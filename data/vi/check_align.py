"""Acoustic sanity check of durations: voicing/energy per phoneme and F0 contour per tone."""
import json, sys, collections
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "datasets/vi"
inv = {v: k for k, v in json.load(open(f"{d}/vocab.json", encoding="utf-8")).items()}
V, E, D = (collections.defaultdict(list) for _ in range(3))
tone = collections.defaultdict(list)
for r in map(json.loads, open(f"{d}/train.jsonl", encoding="utf-8")):
    z = np.load(r["feat_path"])
    e = np.cumsum(z["durs"])
    s = e - z["durs"]
    ph = [inv.get(int(i), "^") for i in z["ids"]]
    for c, a, b in zip(ph, s, e):
        V[c].append(z["voicing"][a:b].mean()); E[c].append(z["energy"][a:b].mean()); D[c].append(b - a)
    st = 0
    for i, c in enumerate(ph):  # word = tokens between spaces/punctuation
        if c in "^ ,.?!":
            if i > st:
                w = ph[st:i]; m = [x for x in w if x in "2456ɜ"]
                a, b = s[st], e[i - 1]; v = z["voicing"][a:b] > 0.5
                if len(m) <= 1 and v.sum() >= 8:
                    f = z["log_f0"][a:b][v]
                    tone[m[0] if m else "ngang"].append([x.mean() for x in np.array_split(f, 4)])
            st = i + 1
print("group  voiced  energy  median_dur(ms)")
for n, cs in (("vowel", "aeiouəɛɔy"), ("nasal", "mnŋɲ"), ("voiceless", "stkfcxʃh"), ("pause", ",.?!^"), ("space", " ")):
    f = lambda M: np.concatenate([M[c] for c in cs if c in M])
    print(f"{n:10s} {f(V).mean():.2f}  {f(E).mean():+.2f}  {np.median(f(D)) * 12.5:.0f}")
ref = np.mean([x for v in tone.values() for x in v])
print("tone contour in semitones, 4 quarters")
for k, nme in (("ngang", "ngang"), ("2", "huyen"), ("ɜ", "sac"), ("4", "hoi"), ("5", "nga"), ("6", "nang")):
    print(f"{nme:6s} n={len(tone[k]):6d}", np.round((np.median(tone[k], 0) - ref) * 12 / np.log(2), 1))
