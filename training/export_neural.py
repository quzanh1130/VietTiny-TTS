"""Export predictor + neural vocoder to stateful streaming ONNX (fp32 and int8).

Same calling convention as export_onnx.py (phoneme_chunk, voice_vec, commit_len, states -> audio_chunk, new_*), with
  voice_vec [1, voice_dim + 128]: predictor voice followed by the vocoder's speaker vector.
  hint [1, C, enc_dim], log_dur [1, C]: the same positions of the outputs of <prefix>_rhythm.onnx (phonemes [1, P] of the whole
  passage, voice_vec -> hint, log_dur), which reads the text once before the audio starts.
A released viettiny.pt (v0.7 on) also holds the shared way of reading and the voices' English reading; both are exported from it.
The encoder looks far ahead, so pass the rest of the sentence as look-ahead (160 phonemes makes the result exact).

PYTHONPATH=src:. python training/export_neural.py --predictor pred.pt --vocoder voc.pt --vocab vocab.json --voices a,b,.. --out-dir out
"""
from __future__ import annotations

import argparse, json, math, shutil
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

from chotu_tts.models.neural_vocoder import HOP, N_BINS, N_FFT, build_vocoder
from chotu_tts.models.v03 import ChotuV03Predictor
from chotu_tts.models.v03.reading_style import SharedRhythm
from chotu_tts.models.v03.vocoder import FS, HOP_80HZ
from training.export_onnx import _looped_block_forward_step
from training.onnx_graph import dedup_and_optimize_onnx, dedup_inits
from training.onnx_quant import minify_names, pack_inits_int8_and_fp16

VOC_AHEAD = 7  # 80 Hz frames after the committed ones that the vocoder needs
DEC_AHEAD = 16 + VOC_AHEAD  # 4 decoder loops x 4 frames, on top of that
R = 30  # N_FFT = R * R
STATES = ["enc_kv", "dec_kv", "enc_pos", "dec_pos", "feat_buf", "stem_buf", "conv_buf", "phase_state", "pulse_buf", "noise_buf", "ola_buf"]
TEXT = ["hint", "log_dur"]  # what the rhythm network says about the phonemes of this chunk
INPUTS = ["phoneme_chunk", "voice_vec", "commit_len"] + TEXT + STATES
OUTPUTS = ["audio_chunk"] + [f"new_{s}" for s in STATES]


class TextRhythm(nn.Module):
    def __init__(self, pred: ChotuV03Predictor) -> None:
        super().__init__()
        self.net, self.dim = pred.rhythm.eval(), pred.enc_dim

    def forward(self, phonemes, voice_vec):
        return self.net(phonemes, voice_vec[:, : self.dim])


class StreamingVietTiny(nn.Module):
    def __init__(self, pred: ChotuV03Predictor, voc: nn.Module, noise: float = 1.0) -> None:
        super().__init__()
        self.pred, self.voc, self.noise = pred.eval(), voc.eval(), noise
        self.voice_dim = pred.voice_dim
        del self.pred.voice_table
        self.pred.rhythm = None
        n = np.arange(R)
        a, tw = 2 * np.pi * np.outer(n, n) / R, 2 * np.pi * np.outer(n, n) / N_FFT
        for k, v in {"dft_re": np.cos(a), "dft_im": -np.sin(a), "tw_re": np.cos(tw), "tw_im": -np.sin(tw)}.items():
            self.register_buffer(k, torch.from_numpy(v.astype(np.float32)))
        self.register_buffer("conj", torch.arange(N_BINS - 2, 0, -1))
        # Linear interpolation x300 as in F.interpolate: weights of the previous, current and next frame.
        x = (np.arange(HOP_80HZ) + 0.5) / HOP_80HZ - 0.5
        self.register_buffer("interp", torch.from_numpy(np.stack([np.maximum(-x, 0), 1 - np.abs(x), np.maximum(x, 0)]).astype(np.float32)))
        self.register_buffer("harm", torch.arange(1, HOP_80HZ + 1, dtype=torch.float32))
        self.pads = [b.pad for b in voc.blocks]

    def init_states(self):
        p, v = self.pred, self.voc
        kv = lambda loops, heads, win, dim: torch.zeros(loops, 2, 1, heads, win, dim // heads)  # noqa: E731
        i = lambda: torch.zeros(1, dtype=torch.int64)  # noqa: E731
        return (kv(p.enc_loops, p.enc_heads, p.enc_window, p.enc_dim), kv(p.dec_loops, p.dec_heads, p.dec_window, p.dec_dim), i(), i(),
                torch.zeros(1, 1, 88), torch.zeros(1, 88, 2), torch.zeros(1, v.dim, sum(a for a, _ in self.pads)), torch.zeros(1),
                torch.zeros(1, N_FFT // 2), torch.zeros(1, N_FFT // 2 + VOC_AHEAD * HOP_80HZ), torch.zeros(1, 2, N_FFT))

    # ---- 900-point FFT as 30 x 30
    def _dft(self, re, im):
        """[..., N_FFT] complex -> forward DFT."""
        s = re.shape[:-1]
        a, b = re.reshape(-1, R, R).transpose(1, 2), im.reshape(-1, R, R).transpose(1, 2)  # [., n2, n1]
        u, v = a @ self.dft_re - b @ self.dft_im, a @ self.dft_im + b @ self.dft_re
        a, b = u * self.tw_re - v * self.tw_im, u * self.tw_im + v * self.tw_re
        u, v = self.dft_re @ a - self.dft_im @ b, self.dft_re @ b + self.dft_im @ a
        return u.reshape(*s, N_FFT), v.reshape(*s, N_FFT)

    def _stft(self, x, n):
        """x starts N_FFT/2 samples before the first frame centre; n frames."""
        i = torch.arange(n, device=x.device)[:, None] * HOP + torch.arange(N_FFT, device=x.device)
        f = x[0][i][None] * self.voc.window
        re, im = self._dft(f, torch.zeros_like(f))
        return re[..., :N_BINS], im[..., :N_BINS]

    def _irfft(self, re, im):
        re, im = torch.cat([re, re[..., self.conj]], -1), torch.cat([im, -im[..., self.conj]], -1)
        return self._dft(re, -im)[0] / N_FFT  # real part of the inverse = Re(DFT(conj x)) / N

    def forward(self, phoneme_chunk, voice_vec, commit_len, hint, log_dur, enc_kv, dec_kv, enc_pos, dec_pos, feat_buf, stem_buf, conv_buf, phase, pulse_buf, noise_buf, ola_buf):
        p, v = self.pred, self.voc
        ids = phoneme_chunk.clamp(0, p.pad_id)
        c = commit_len.reshape(1)
        dec_spk, voc_spk = voice_vec[:, p.enc_dim : self.voice_dim], voice_vec[:, self.voice_dim :]
        enc, enc_kv, new_enc_pos = _looped_block_forward_step(p.encoder, p.emb(ids) + voice_vec[:, None, : p.enc_dim], enc_kv, enc_pos, c)
        enc = enc + hint
        durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.5))), min=1.0).to(torch.int64)
        ends = torch.cumsum(durs, 0)
        starts = ends - durs
        t = ends[c[0] - 1]
        idx = torch.arange(ends[-1], device=ids.device)[: t + DEC_AHEAD]
        ph = (idx[:, None] >= ends[None]).to(torch.int64).sum(1)
        d, j = durs[ph].float(), (idx - starts[ph]).float()
        frac = torch.where(d > 1, j / torch.clamp(d - 1, min=1.0), torch.full_like(d, 0.5))
        pos = torch.stack([frac, frac * frac, torch.clamp(j, max=10.0) / 10, torch.clamp(d - 1 - j, max=10.0) / 10, torch.log(d),
                           torch.tanh((idx.float() + dec_pos[0].float()) / 300)], -1)[None]
        h = p.dec_in(torch.cat([enc[:, ph], pos], -1)) + p.dec_spk_proj(dec_spk)[:, None]
        h, dec_kv, new_dec_pos = _looped_block_forward_step(p.decoder, h, dec_kv, dec_pos, t.reshape(1), film=p.dec_film(dec_spk).view(1, p.dec_loops, 2, p.dec_dim))
        o = p.out_head(h)[:, : t + VOC_AHEAD]
        m = p.n_mcep
        lf0 = torch.clamp(o[..., :1] * p.lf0_std + p.lf0_mean, 3.85, 6.2)
        mcep = o[..., 2 : 2 + m] * p.mcep_std + p.mcep_mean
        b = 2 + m + p.n_bap
        x = torch.cat([(lf0 - 5.2) * 2.5, torch.sigmoid(o[..., 1:2]), mcep * 0.25, 0.03 + 0.97 * torch.sigmoid(o[..., 2 + m : b]), o[..., b:]], -1)

        # ---- vocoder; x [1, L, 88], of which the first t frames are committed
        prev = torch.where(dec_pos == 0, x[:, :1], feat_buf)
        lo = torch.cat([prev, x[:, :-1]], 1)  # frame before
        hi = torch.cat([x[:, 1:], x[:, -1:]], 1)  # frame after
        new_feat = x[:, t - 1 : t]
        x2 = torch.stack([0.25 * lo + 0.75 * x, 0.75 * x + 0.25 * hi], 2).reshape(1, -1, 88)  # 160 Hz
        n = x2.shape[1]

        # pulses
        lg = lambda a: a[..., 0] / 2.5 + 5.2  # noqa: E731
        up = lambda a, b_, c_: torch.stack([a, b_, c_], -1) @ self.interp  # noqa: E731
        cyc = torch.exp(torch.clamp(up(lg(lo), lg(x), lg(hi)), 3.85, 6.4)) / FS  # cycles per sample [1, L, 300]
        cum = torch.cumsum(cyc, 2)
        tot = cum[:, :, -1]
        tot = tot - torch.floor(tot)
        end = phase[:, None] + torch.cumsum(tot, 1)
        ang = (end - tot)[..., None] + cum
        ang = (ang - torch.floor(ang)) * (2 * math.pi)
        new_phase = end[:, t - 1]
        new_phase = new_phase - torch.floor(new_phase)
        k = torch.floor(0.48 * FS / torch.exp(torch.clamp(lg(x), 3.85, 6.4)) / 1.1)[..., None]
        s = torch.sin(ang / 2)
        near = s.abs() < 1e-3
        d = torch.where(near, k, torch.sin((k + 0.5) * ang) / (2 * torch.where(near, torch.ones_like(s), s)) - 0.5)
        pulses = (d / torch.sqrt(k / 2) * up(lo[..., 1], x[..., 1], hi[..., 1])).reshape(1, -1)
        pulses = torch.cat([pulse_buf, pulses], 1)
        new_pulse = pulses[:, t * HOP_80HZ : t * HOP_80HZ + N_FFT // 2]
        # white noise, kept so that look-ahead frames see the same samples again in the next call
        noise = torch.where(dec_pos == 0, torch.randn_like(noise_buf), noise_buf)
        noise = torch.cat([noise, torch.randn_like(x[:, :1, :1].expand(1, t, HOP_80HZ).reshape(1, -1))], 1) * self.noise
        new_noise = noise[:, t * HOP_80HZ :]
        pr, pi = self._stft(F.pad(pulses, (0, N_FFT // 2)), n)
        nr, ni = self._stft(F.pad(noise, (0, N_FFT // 2)), n)

        # network
        t2 = 2 * t
        y = torch.cat([stem_buf, x2.transpose(1, 2)], 2)
        new_stem = y[:, :, t2 : t2 + 2]
        h = v.stem_norm(v.stem(F.pad(y, (0, 2))) + v.pulse_in(torch.cat([pr, pi], -1) * 0.05).transpose(1, 2))
        film = v.film(voc_spk).view(1, v.n, 2, v.dim, 1)
        bufs, at = [], 0
        for i, blk in enumerate(v.blocks):
            left, ahead = self.pads[i]
            y = torch.cat([conv_buf[:, :, at : at + left], h], 2)
            bufs.append(y[:, :, t2 : t2 + left])
            at += left
            g = blk.norm(blk.dw(F.pad(y, (0, ahead)))) * (1 + film[:, i, 0]) + film[:, i, 1]
            h = h + (blk.down(F.gelu(blk.up(g.transpose(1, 2)))) * blk.gamma).transpose(1, 2)
        # Only the committed frames and the two after them reach the committed samples.
        q = t2 + 3
        g_re, g_im, ng, a_re, a_im, mm = v.head(v.out_norm(h[:, :, :q]).transpose(1, 2)).chunk(6, -1)
        pr, pi, nr, ni = pr[:, :q], pi[:, :q], nr[:, :q], ni[:, :q]
        env = torch.exp(torch.clamp((x2[:, :q, 2 : 2 + m] * 4) @ v.env, -12.0, 6.0) + torch.clamp(mm, -6, 6))
        ng = torch.exp(torch.clamp(ng - 2, -8, 3))
        fs = math.sqrt(0.375 * N_FFT)
        re = env * (pr * (1 + g_re) - pi * g_im + nr * ng + a_re * fs)
        im = env * (pr * g_im + pi * (1 + g_re) + ni * ng + a_im * fs)
        fr = torch.cat([ola_buf, self._irfft(re, im) * v.window], 1)
        new_ola = fr[:, t2 : t2 + 2]
        fr = fr.reshape(1, -1, N_FFT // HOP, HOP)
        out = sum(F.pad(fr[:, :, i], (0, 0, i, 5 - i)) for i in range(6))[:, 5 : 5 + t2]  # hop slots of the committed samples
        audio = torch.clamp(out.reshape(1, -1) / 2.25, -0.99, 0.99)
        return audio, enc_kv, dec_kv, new_enc_pos, new_dec_pos, new_feat, new_stem, torch.cat(bufs, 2), new_phase, new_pulse, new_noise, new_ola


def load(pred_path, voc_path):
    c, j = (torch.load(f, map_location="cpu", weights_only=False) for f in (pred_path, voc_path))
    p = ChotuV03Predictor(c["model_config"]).eval()
    p.load_state_dict(c["model_state_dict"])
    v = build_vocoder(j["vocoder_config"]).eval()
    v.load_state_dict(j["vocoder_state_dict"])
    # Training checkpoints keep the vocoder's speaker vectors in their predictor; the released viettiny.pt stores them directly.
    spk = j["vocoder_voices"] if "vocoder_voices" in j else j["predictor_state_dict"]["voice_table"][:, p.enc_dim :]
    table = torch.cat([p.voice_table.detach(), spk], 1)
    return p, v, table


def load_shared(path, enc_dim: int):
    """The shared way of reading and the English reading of every voice, or (None, None)."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    if "shared_rhythm" not in c:
        return None, None
    sd = c["shared_rhythm"]
    net = SharedRhythm(c["style_config"], len(sd["keys"]), enc_dim, sd["punct"].tolist(), sd["silent"].tolist()[len(sd["punct"]) + 2 :])
    net.load_state_dict(sd)
    return net.eval(), c["english_voices"]


def quantize(src: Path, dst: Path, keep: set[str], int8_rows: set[str]) -> None:
    """int8 for the linear layers (except `keep`) and the `int8_rows` tables, fp16 for the other tables."""
    tmp = dst.with_suffix(".tmp.onnx")
    quantize_dynamic(str(src), str(tmp), op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(keep), weight_type=QuantType.QInt8,
                     per_channel=True)
    m = onnx.load(str(tmp))
    tmp.unlink()
    pack_inits_int8_and_fp16(m, set(), int8_rows, fp16_min_bytes=512)
    dedup_inits(m)
    del m.graph.value_info[:]
    minify_names(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--predictor", "--vocoder", "--vocab", "--voices", "--out-dir"):
        ap.add_argument(a, required=True)
    ap.add_argument("--prefix", default="viettiny")
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "voices").mkdir(parents=True, exist_ok=True)
    p, v, table = load(a.predictor, a.vocoder)
    index = {}
    for i, name in enumerate(a.voices.split(",")):
        table[i].numpy().astype(np.float32).tofile(out / "voices" / f"{name}.bin")
        index[name] = {"id": i, "file": f"{name}.bin", "dim": table.shape[1], "bytes": 4 * table.shape[1]}
    shared, english = load_shared(a.predictor, p.enc_dim)
    if english is not None:
        (out / "voices/en").mkdir(exist_ok=True)
        for i, name in enumerate(index):
            english[i].numpy().astype(np.float32).tofile(out / "voices/en" / f"{name}.bin")
    (out / "voices/index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    shutil.copyfile(a.vocab, out / "vocab.json")
    rhythm, small = out / "raw_rhythm.onnx", out / f"{a.prefix}_rhythm.onnx"
    with torch.no_grad():
        torch.onnx.export(shared or TextRhythm(p), (torch.randint(1, 100, (1, 40)), table[:1]), str(rhythm), input_names=["phonemes", "voice_vec"], output_names=TEXT,
                          dynamic_axes={"phonemes": {1: "len"}, "hint": {1: "len"}, "log_dur": {1: "len"}}, opset_version=17, dynamo=False)
    quantize(rhythm, small, set(), {"net.emb.weight"})
    rhythm.unlink()
    net = StreamingVietTiny(p, v).eval()
    raw, fp32 = out / "raw.onnx", out / f"{a.prefix}_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(net, (torch.randint(1, 100, (1, 40)), table[:1], torch.tensor([8]), torch.zeros(1, 40, p.enc_dim), torch.zeros(1, 40), *net.init_states()), str(raw), input_names=INPUTS,
                          output_names=OUTPUTS, dynamic_axes={"phoneme_chunk": {1: "chunk_len"}, "hint": {1: "chunk_len"}, "log_dur": {1: "chunk_len"}, "audio_chunk": {1: "audio_len"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print(dedup_and_optimize_onnx(raw, fp32))
    raw.unlink()
    m = onnx.load(str(fp32))
    shapes = {i.name: tuple(i.dims) for i in m.graph.initializer}
    keep = {n.name for n in m.graph.node if n.op_type in ("MatMul", "Gemm") and not any(
        len(shapes.get(i, ())) == 2 and min(shapes[i]) > 5 and shapes[i] not in {(R, R), (48, N_BINS)} for i in n.input)}
    quantize(fp32, out / f"{a.prefix}_int8.onnx", keep, {"pred.emb.weight", "voc.env", "voc.stem.weight"})
    for f in sorted(out.glob("*.onnx")):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
