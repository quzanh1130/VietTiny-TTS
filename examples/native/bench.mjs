// The same measurement as the C++, Rust and Python examples: the median of 20 readings after 3 to warm up.
export async function run(tts, text, voice = "hai_dang", times = 20) {
  const all = [];
  let audio;
  for (let i = -3; i < times; i++) {
    let t = performance.now(), first = 0, samples = 0;
    await tts.phonemes(text);
    const read = performance.now() - t;
    t = performance.now();
    for await (const a of tts.stream(text, voice)) {
      if (!samples) first = performance.now() - t;
      samples += a.length;
    }
    if (i >= 0) all.push([read, first, performance.now() - t]);
    audio = samples / 24000;
  }
  const mid = (k) => +all.map((x) => x[k]).sort((a, b) => a - b)[times >> 1].toFixed(2);
  return { text: mid(0), first: mid(1), total: mid(2), audio: +audio.toFixed(3) };
}
