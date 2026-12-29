// VietTiny-TTS in the browser: ONNX Runtime Web runs the same streaming loop as chotu_tts.inference.onnx.
import { loadG2P } from "./g2p.js?v=0.6.1";

export const SAMPLE_RATE = 24000;
const LOOKAHEAD = 160, PAUSE = 0.2; // the encoder sees the rest of the sentence; seconds between two passages
const PASSAGE = 330; // phonemes read in one go, as in the training passages
const VERSION = "?v=0.6"; // so that a cached older model is never mixed with this code

async function bytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

export class VietTiny {
  /**
   * ort: the onnxruntime-web module. base: folder with the model files. providers: ["wasm"], ["webgpu"], in Node ["cpu"].
   * first, grow: phonemes in the first piece of audio, and how many more in each next one. Large pieces suit a GPU.
   */
  static async load(ort, { base = "./", model = "viettiny_int8.onnx", g2p = null, providers = ["wasm"], first = 2, grow = 8 } = {}) {
    const t = new VietTiny();
    const [m, r, vocab, g] = await Promise.all([bytes(base + model + VERSION), bytes(base + "viettiny_rhythm.onnx" + VERSION), fetch(base + "vocab.json" + VERSION).then((r) => r.json()), g2p || loadG2P(base + "lexicon.txt.gz", ort, base + "letters.onnx", providers.includes("cpu") ? ["cpu"] : ["wasm"])]);
    const open = (x) => ort.InferenceSession.create(x, { executionProviders: providers });
    Object.assign(t, { first, grow, ort, base, vocab, g2p: g, voices: new Map(), styles: new Map(), session: await open(m), rhythm: await open(r) });
    // Recurrent state: every input beyond the five below, starting at zero.
    t.states = t.session.inputNames.filter((n) => !["phoneme_chunk", "voice_vec", "commit_len", "hint", "log_dur"].includes(n));
    t.meta = Object.fromEntries((t.session.inputMetadata || []).map((x) => [x.name, x]));
    return t;
  }

  async voice(slug) {
    if (!this.voices.has(slug)) {
      const b = await bytes(`${this.base}voices/${slug}.bin${VERSION}`);
      this.voices.set(slug, new this.ort.Tensor("float32", new Float32Array(b.buffer), [1, b.byteLength / 4]));
    }
    return this.voices.get(slug);
  }

  /** The voice as it reads all-English sentences: its own timbre, another rhythm (first part of the vector). */
  async english(slug) {
    if (!this.styles.has(slug)) {
      const v = Float32Array.from((await this.voice(slug)).data), b = await bytes(`${this.base}voices/en/${slug}.bin${VERSION}`);
      v.set(new Float32Array(b.buffer));
      this.styles.set(slug, new this.ort.Tensor("float32", v, [1, v.length]));
    }
    return this.styles.get(slug);
  }

  zeros() {
    const T = this.ort.Tensor;
    return Object.fromEntries(this.states.map((n) => {
      const { type, shape } = this.meta[n], dims = shape.map((d) => (typeof d === "number" ? d : 1)), k = dims.reduce((a, b) => a * b, 1);
      return [n, type === "int64" ? new T("int64", new BigInt64Array(k), dims) : new T("float32", new Float32Array(k), dims)];
    }));
  }

  /** One passage of phoneme ids -> audio chunks. */
  async *ids(ids, vec) {
    const T = this.ort.Tensor;
    const int = (x) => new T("int64", BigInt64Array.from(x, BigInt), [1, x.length]);
    const { hint, log_dur } = await this.rhythm.run({ phonemes: int(ids), voice_vec: vec }), d = hint.dims[2]; // reads the whole text once
    let state = this.zeros(), n = this.first;
    for (let pos = 0; pos < ids.length; n += this.grow) {
      const c = Math.min(n, ids.length - pos), w = ids.slice(pos, pos + c + LOOKAHEAD);
      const text = { hint: new T("float32", hint.data.slice(pos * d, (pos + w.length) * d), [1, w.length, d]), log_dur: new T("float32", log_dur.data.slice(pos, pos + w.length), [1, w.length]) };
      const out = await this.session.run({ ...state, ...text, voice_vec: vec, phoneme_chunk: int(w), commit_len: new T("int64", BigInt64Array.of(BigInt(c)), [1]) });
      state = Object.fromEntries(this.states.map((k) => [k, out[`new_${k}`] || state[k]]));
      pos += c;
      yield out[this.session.outputNames[0]].data;
    }
  }

  /** Text -> [phonemes, is it an English sentence] of every sentence. */
  async phonemes(text) {
    await this.g2p.learn(text);
    return this.g2p.styled(text);
  }

  /** Join neighbouring sentences, so that the voice reads on from one to the next. English ones stay apart: they have a rhythm of their own. */
  static passages(sentences) {
    const out = [], len = (s) => [...s].length;
    for (const [s, english] of sentences) {
      const last = out.at(-1);
      if (last && last[1] === english && len(last[0]) + 1 + len(s) <= PASSAGE) last[0] += " " + s;
      else out.push([s, english]);
    }
    return out;
  }

  /** Text -> pieces of audio (Float32Array), each as soon as it is ready. */
  async *stream(text, slug = "hai_dang") {
    for (const [i, [p, english]] of VietTiny.passages(await this.phonemes(text)).entries()) {
      if (i) yield new Float32Array(SAMPLE_RATE * PAUSE);
      yield* this.ids([0, ...[...p].map((c) => this.vocab[c]).filter((x) => x !== undefined), 0], await (english ? this.english(slug) : this.voice(slug)));
    }
  }

  /** Text -> Float32Array at 24 kHz. */
  async synthesize(text, slug = "hai_dang", onProgress = () => {}) {
    const sentences = VietTiny.passages(await this.phonemes(text)), parts = [];
    for (const [i, [p, english]] of sentences.entries()) {
      const vec = await (english ? this.english(slug) : this.voice(slug));
      if (i) parts.push(new Float32Array(SAMPLE_RATE * PAUSE));
      const ids = [0, ...[...p].map((c) => this.vocab[c]).filter((x) => x !== undefined), 0];
      for await (const a of this.ids(ids, vec)) parts.push(a);
      onProgress(i + 1, sentences.length);
      await new Promise((r) => setTimeout(r)); // let the page repaint
    }
    const out = new Float32Array(parts.reduce((s, a) => s + a.length, 0));
    let at = 0;
    for (const a of parts) out.set(a, at), (at += a.length);
    return out;
  }
}

/** Float32Array -> 16-bit mono WAV. */
export function wav(audio) {
  const b = new DataView(new ArrayBuffer(44 + audio.length * 2)), str = (o, s) => [...s].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"), b.setUint32(4, 36 + audio.length * 2, true), str(8, "WAVEfmt "), b.setUint32(16, 16, true), b.setUint16(20, 1, true), b.setUint16(22, 1, true);
  b.setUint32(24, SAMPLE_RATE, true), b.setUint32(28, SAMPLE_RATE * 2, true), b.setUint16(32, 2, true), b.setUint16(34, 16, true), str(36, "data"), b.setUint32(40, audio.length * 2, true);
  for (let i = 0; i < audio.length; i++) b.setInt16(44 + i * 2, Math.max(-1, Math.min(1, audio[i])) * 32767, true);
  return new Blob([b.buffer], { type: "audio/wav" });
}
