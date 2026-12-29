// Joins web/g2p.js to a small JavaScript engine (QuickJS) inside a C++ or Rust program,
// so that every platform reads text by the same rules.
// The host calls open(lexicon, vocabulary) once and read(text) for each text.
let g, vocab;

globalThis.open = (lexicon, vocabulary) => {
  vocab = JSON.parse(vocabulary);
  const ort = { Tensor: class { constructor(type, data) { this.data = data; } } };
  // runLetters(ids) -> [floats, steps, classes] is supplied by the host: letters.onnx, for words that are in no list
  const run = async ({ letters }) => {
    const [buffer, steps, classes] = globalThis.runLetters(Array.from(letters.data, Number));
    return { sounds: { data: new Float32Array(buffer), dims: [1, steps, classes] } };
  };
  g = new G2P(lexicon, ort, globalThis.runLetters ? { run } : null);
};

/** Text -> one line per passage: "1 0 53 12 ..." = English style (0 or 1), then the phoneme ids. */
globalThis.read = async (text) => {
  await g.learn(text);
  const out = [], len = (s) => [...s].length;
  for (const [s, english] of g.styled(text)) {
    const last = out.at(-1);
    if (last && last[1] === english && len(last[0]) + 1 + len(s) <= 330) last[0] += " " + s;
    else out.push([s, english]);
  }
  globalThis.result = out.map(([p, english]) => [english ? 1 : 0, 0, ...[...p].map((c) => vocab[c]).filter((x) => x !== undefined), 0].join(" ")).join("\n");
};
