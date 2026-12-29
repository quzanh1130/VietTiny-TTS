// node say.mjs "Xin chào các bạn!" out.wav [voice] [threads]
// node say.mjs --bench [threads]
import { readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import ort from "onnxruntime-node";
import { VietTiny, wav, SAMPLE_RATE } from "../../web/tts.js";

// web/tts.js asks for its files with fetch(): here they come from the disk
globalThis.fetch = async (url) => {
  const name = String(url).replace(/\?.*$/, "").replace(/^\.\//, "");
  const file = ["../../models/viettiny/", "../../web/"].map((d) => new URL(d + name, import.meta.url)).find((f) => existsSync(f));
  return file ? new Response(await readFile(file)) : new Response(null, { status: 404 });
};

const [first, ...rest] = process.argv.slice(2), bench = first === "--bench";
if (!first) console.log('node say.mjs "text" out.wav [voice] [threads]'), process.exit(1);
const threads = Number(rest[bench ? 0 : 2] || 0), create = ort.InferenceSession.create;
if (threads) ort.InferenceSession.create = (x, o) => create.call(ort.InferenceSession, x, { ...o, intraOpNumThreads: threads });

let t = performance.now();
const tts = await VietTiny.load(ort, { providers: ["cpu"] }), load = performance.now() - t;
if (!bench) {
  t = performance.now();
  const audio = await tts.synthesize(first, rest[1]);
  console.log(`${(audio.length / SAMPLE_RATE).toFixed(2)} s of audio in ${(performance.now() - t).toFixed(0)} ms (models loaded in ${load.toFixed(0)} ms)`);
  await writeFile(rest[0] || "out.wav", Buffer.from(await wav(audio).arrayBuffer()));
} else {
  const { run } = await import("../native/bench.mjs");
  for (const line of (await readFile(new URL("../native/bench.txt", import.meta.url), "utf8")).trim().split("\n")) console.log(JSON.stringify({ load: +load.toFixed(1), ...(await run(tts, line)) }));
}
