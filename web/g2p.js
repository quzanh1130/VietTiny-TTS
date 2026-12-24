// Vietnamese text -> phonemes for VietTiny-TTS, without the 68 MB sea-g2p library.
// The lexicon (web/lexicon.txt.gz) is read off sea-g2p (Apache 2.0); the number and symbol rules below imitate it.

const DIGIT = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"];
const LETTER = { a: "a", b: "bê", c: "xê", d: "đê", đ: "đê", e: "e", f: "ép", g: "gờ", h: "hát", i: "i", j: "giây", k: "ca", l: "lờ", m: "mờ", n: "nờ", o: "ô", p: "phê", q: "qui", r: "rờ", s: "ét", t: "tê", u: "u", v: "vê", w: "vê kép", x: "ích", y: "y", z: "dét" };
const EN_LETTER = { a: "ˈeɪ", b: "bˈiː", c: "sˈiː", d: "dˈiː", e: "ˈiː", f: "ˈɛf", g: "dʒˈiː", h: "ˈeɪtʃ", i: "ˈaɪ", j: "dʒˈeɪ", k: "kˈeɪ", l: "ˈɛl", m: "ˈɛm", n: "ˈɛn", o: "ˈoʊ", p: "pˈiː", q: "kjˈuː", r: "ˈɑːɹ", s: "ˈɛs", t: "tˈiː", u: "jˈuː", v: "vˈiː", w: "dˈʌbəljˌuː", x: "ˈɛks", y: "wˈaɪ", z: "zˈiː" };
const UNIT = {
  km: "ki lô mét", m: "mét", cm: "xen ti mét", mm: "mi li mét", kg: "ki lô gam", g: "gam", mg: "mi li gam", l: "lít", ml: "mi li lít", ha: "héc ta",
  "km/h": "ki lô mét trên giờ", "m/s": "mét trên giây", m2: "mét vuông", "m²": "mét vuông", km2: "ki lô mét vuông", "km²": "ki lô mét vuông", m3: "mét khối", "m³": "mét khối",
  "%": "phần trăm", "°c": "độ xê", "°f": "độ ép", "°": "độ", đ: "đồng", "₫": "đồng", vnd: "việt nam đồng", vnđ: "việt nam đồng", $: "§usd", usd: "§usd", "€": "euro", eur: "euro",
  k: "nghìn", tr: "triệu", h: "giờ", p: "phút", s: "giây", gb: "gigabyte", mb: "megabyte", kb: "kilobyte", tb: "terabyte", v: "vê", w: "oát", kw: "ki lô oát", kwh: "ki lô oát giờ", hz: "héc", mbps: "megabits per second",
};
const ABBR = [
  [/\bTP\.?\s*HCM\b/gi, "thành phố hồ chí minh"], [/\bTP\.\s*(?=\p{Lu})/gu, "thành phố "], [/\bTPHCM\b/g, "thành phố hồ chí minh"], [/\bv\.v\.?/gi, "vân vân"],
  [/\bGS\.\s*TS\.?/g, "giáo sư tiến sĩ "], [/\bPGS\.\s*TS\.?/g, "phó giáo sư tiến sĩ "], [/\bTh\.?S\b\.?/g, "thạc sĩ"], [/\bTS\.\s*(?=\p{Lu})/gu, "tiến sĩ "], [/\bBS\.\s*(?=\p{Lu})/gu, "bác sĩ "],
  [/\bQ\.\s*(?=\d)/g, "quận "], [/\bP\.\s*(?=\d)/g, "phường "], [/\bSĐT\b/g, "số điện thoại"], [/\bzalo\b/gi, "da lô"], [/(?<=\p{Ll})(?=\p{Lu})/gu, " "],
  [/(nghìn|ngàn|triệu|tỷ|tỉ)\s?(?:\$|usd\b)/gi, "$1 đô la"], [/(nghìn|ngàn|triệu|tỷ|tỉ)\s?(?:₫|đ(?!\p{L})|vnđ\b|vnd\b)/giu, "$1 đồng"],
];
const SYMBOL = { "&": " và ", "+": " cộng ", "=": " bằng ", "@": " a còng ", "~": " khoảng ", "≈": " khoảng ", "≥": " lớn hơn hoặc bằng ", "≤": " nhỏ hơn hoặc bằng ", ">": " lớn hơn ", "<": " nhỏ hơn ", "×": " nhân ", "÷": " chia ", "²": " bình phương", "#": " thăng ", "%": " phần trăm " };
const ROMAN = { I: 1, V: 5, X: 10, L: 50 };
const L = "\\p{L}";

const digits = (s) => [...s].map((c) => DIGIT[c]).join(" ");

function below1000(n, full) {
  const h = Math.floor(n / 100), t = Math.floor(n / 10) % 10, u = n % 10, out = [];
  if (h || full) out.push(DIGIT[h], "trăm");
  if (t > 1) out.push(DIGIT[t], "mươi");
  else if (t === 1) out.push("mười");
  else if (u && (h || full)) out.push("lẻ");
  if (u) out.push(u === 1 && t > 1 ? "mốt" : u === 5 && t ? "lăm" : DIGIT[u]);
  return out.join(" ");
}

/** Digit string -> words: 2026 -> "hai nghìn không trăm hai mươi sáu". */
export function integer(s) {
  if (s.length > 15) return digits(s);
  let n = Number(s);
  if (!n) return DIGIT[0];
  const names = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ"], g = [];
  for (; n; n = Math.floor(n / 1000)) g.push(n % 1000);
  const out = [];
  for (let i = g.length - 1; i >= 0; i--) if (g[i]) out.push(below1000(g[i], i < g.length - 1), names[i]);
  return out.filter(Boolean).join(" ");
}

// A bare run of digits: phone numbers and codes are read digit by digit.
const plain = (s) => (s.length > 1 && s[0] === "0") || (s.length > 6 && !/000$/.test(s)) ? digits(s) : integer(s);
const fraction = (s) => (/^[1-9]\d$/.test(s) ? (s[1] === "0" ? digits(s) : `${DIGIT[s[0]]} ${s[1] === "5" ? "lăm" : s[1] === "1" && s[0] > 1 ? "mốt" : s[1] === "4" && s[0] > 1 ? "tư" : DIGIT[s[1]]}`) : digits(s));

const NUM = "\\d+(?:\\.\\d{3})+(?:,\\d+)?(?![\\d])|\\d+(?:,\\d{3}){2,}(?!\\d)|\\d+,000(?!\\d)|\\d+[.,]\\d+|\\d+";
function number(s) {
  if (/^\d+(\.\d{3})+(,\d+)?$/.test(s) && !/^0\d/.test(s)) {
    const [a, b] = s.split(",");
    return integer(a.replace(/\./g, "")) + (b ? " phẩy " + digits(b) : "");
  }
  if (/^\d+(,\d{3}){2,}$/.test(s) || /^[1-9]\d*,000$/.test(s)) return integer(s.replace(/,/g, ""));
  const m = /^(\d+)([.,])(\d+)$/.exec(s);
  if (m) return `${plain(m[1])} ${m[2] === "," ? "phẩy" : "chấm"} ${digits(m[3])}`;
  return /\./.test(s) ? digits(s.replace(/\./g, "")) : plain(s);
}

const day = (s) => integer(s), okDate = (d, m) => +d >= 1 && +d <= 31 && +m >= 1 && +m <= 12;
const roman = (s) => [...s].reduce((t, c, i) => t + (ROMAN[c] < (ROMAN[s[i + 1]] || 0) ? -ROMAN[c] : ROMAN[c]), 0);

/** Written text -> words and , . ? ! only. "§usd" marks English letter names. */
export function normalize(text, caps = new Map(), known = new Map()) {
  let s = text.normalize("NFC").replace(/[\u200b-\u200d\ufeff]/g, "").replace(/[’‘]/g, "'").replace(/[\r\n]+/g, ". ");
  s = s.replace(/https?:\/\//gi, "").replace(/\b[\w.+-]+@[\w-]+(\.[\w-]+)+/g, (x) => x.replace("@", " a còng ").replace(/\./g, " chấm ").replace(/[_+-]/g, " "));
  s = s.replace(/\b(?:[a-z0-9-]+\.)+(?:com|vn|org|net|io|edu|gov|co)\b(\/[\w/.-]*)?/gi, (x) => x.replace(/\/$/, "").replace(/\./g, " chấm ").replace(/\//g, " trên ").replace(/-/g, " "));
  for (const [a, b] of ABBR) s = s.replace(a, b);

  // Dates
  s = s.replace(/(ngày\s+)?\b(\d{1,2})([/.-])(\d{1,2})\3(\d{4})\b/giu, (x, p, d, _, m, y) => (okDate(d, m) ? `ngày ${day(d)} tháng ${day(m)} năm ${integer(y)}` : x));
  s = s.replace(/(ngày\s+)?\b(\d{4})-(\d{1,2})-(\d{1,2})\b/giu, (x, p, y, m, d) => (okDate(d, m) ? `ngày ${day(d)} tháng ${day(m)} năm ${integer(y)}` : x));
  s = s.replace(/(tháng\s+|quý\s+)?(?<![\d/])(\d{1,2})\/(\d{4})\b/giu, (x, p, m, y) => (+m >= 1 && +m <= 12 ? `${p || "tháng "}${day(m)} năm ${integer(y)}` : x));
  s = s.replace(/((?:ngày|mùng|hôm nay|hôm qua|ngày mai|sáng|trưa|chiều|tối|đêm|sáng nay|chiều nay|tối nay|rằm|lễ|từ|đến|trước|sau|chủ nhật|thứ (?:hai|ba|tư|năm|sáu|bảy|\d)),?\s+|\()?(?<![\d/.,])(\d{1,2})\/(\d{1,2})(?![\d/])/giu, (x, p, d, m) =>
    okDate(d, m) && x !== "24/7" && (p || (+d > 12 && !(d === "24" && m === "7"))) ? `${p || ""}${day(d)} tháng ${day(m)}` : `${p || ""}${plain(d)} trên ${plain(m)}`);

  // Times
  s = s.replace(/\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b/g, (x, h, m, c) => (+h < 25 && +m < 60 ? `${integer(h)} giờ ${integer(m)} phút${c ? ` ${integer(c)} giây` : ""}` : x));
  s = s.replace(/\b(\d{1,2})\s?[hg](\d{2})(?:\s?(?:p|ph|phút))?(?![\p{L}\d])/giu, (_, h, m) => `${integer(h)} giờ ${integer(m)} phút`);

  // A.R.G.U.S. -> ARGUS; groups like 505-127-5223 are numbers to dial, not ranges
  s = s.replace(/(?<![\p{L}.])(?:\p{Lu}\.){2,}\p{Lu}?(?!\p{L})/gu, (x) => x.replace(/\./g, "") + (/\.$/.test(x) ? " " : ""));
  s = s.replace(/(?<![\d.,])\d+(?:-\d+){2,}(?![\d.,])/g, (x) => x.split("-").map(digits).join(", "));

  // Money before the number, ranges, minus, metres written 1m75
  s = s.replace(new RegExp(`([$€])\\s?(${NUM})(\\s?(?:nghìn|ngàn|triệu|tỷ|tỉ))?`, "g"), (_, c, n, k) => (k ? `${n}${k} ${c === "$" ? "đô la" : "euro"}` : `${n} ${c}`));
  s = s.replace(/\b(\d)m(\d{1,2})\b(?!\s?[²2])/g, (x, a, b) => (/^[23]$/.test(b) ? x : `${DIGIT[a]} mét ${b.length === 1 ? DIGIT[b] : integer(b)}`));
  s = s.replace(/(?<![\d.])(\d{4})[ -](\d{4})(?![\d.])/g, (x, a, b) => (/^1[89]00$/.test(a) && !(+b > 1899 && +b < 2101) ? `${digits(a)} ${digits(b)}` : x));
  s = s.replace(/(?<![\d.])(0\d{2,3})[ .-](\d{3})[ .-](\d{3,4})(?![\d.])/g, (_, a, b, c) => `${digits(a)}, ${digits(b)}, ${digits(c)}`);
  s = s.replace(/(\d)\s[-−]\s(?=\d[\d.,]*\s?=)/g, "$1 trừ ");
  s = s.replace(/(\d(?:[\d.,]*\d)?\s?(?:%|h|k|km|kg|g|m|cm|đ|tr|triệu|tỷ)?)\s?[-–—]\s?(?=\d)/gu, "$1 đến ");
  s = s.replace(/(^|[\s(])[-−](?=\d)/g, "$1âm ").replace(/\+(?=\d{8})/g, " cộng ");

  // Numbers with units, then the rest
  const unit = Object.keys(UNIT).sort((a, b) => b.length - a.length).map((u) => u.replace(/[$/]/g, "\\$&")).join("|");
  s = s.replace(new RegExp(`(${NUM})(\\s?)(${unit})(?![\\p{L}\\d²³])`, "giu"), (x, n, gap, u) => {
    const v = UNIT[u.toLowerCase()];
    // "5 K" or "2 s" with a space is more often a letter than a unit
    if (gap && u.length === 1 && /[a-z]/i.test(u) && !/[mgl]/.test(u)) return `${number(n)} ${u}`;
    return ` ${number(n)} ${v} `;
  });
  s = s.replace(/(?<!\p{L})([Tt]hứ|[Tt]hế kỷ|[Cc]hương|[Pp]hần|[Tt]ập|[Kk]hóa|[Hh]ạng|[Cc]ấp|[Qq]uý|[Kk]ỳ|[Ll]ần|[Vv]ua|[Đđ]ời|[Ll]oại|[Đđ]iều)\s+([IVXL]+)(?!\p{L})/gu, (_, p, r) => `${p} ${integer(String(roman(r)))}`);
  s = s.replace(new RegExp(`(?<=${L})(?=\\d)|(?<=\\d)(?=${L})`, "gu"), " ");
  s = s.replace(new RegExp(NUM, "g"), (n) => ` ${number(n)} `);

  // Symbols and punctuation
  s = s.replace(/(?<=\p{L})\/(?=\p{L})/gu, " ").replace(/[ \t]x[ \t](?=(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\b)/gu, " nhân ");
  s = s.replace(/\*+|_+/g, " ").replace(/[&+=@~≈≥≤><×÷²#%]/g, (c) => SYMBOL[c]).replace(/\//g, " trên ");
  s = s.replace(/\s[-–—]+\s/g, ", ").replace(/[-–—']/g, " ").replace(/…|\.{2,}/g, ".").replace(/[;:()[\]{}]/g, ",").replace(/[^\p{L}\p{M}\s,.?!§]/gu, " ");

  // Capitals: abbreviations unless the whole text is in capitals
  const shout = !/\p{Ll}/u.test(text) && /\p{Lu}{2,}\s+\p{Lu}{2,}/u.test(text);
  s = s.replace(new RegExp(`(?<![${L}§])\\p{Lu}{2,}(?!${L})`, "gu"), (w) => {
    const low = w.toLowerCase(), c = caps.get(w);
    if (shout || !/^[A-ZĐ]+$/.test(w)) return low;
    if (c === "*") return "§" + low;
    if (c && c !== "=") return c;
    if (c === "=" || (w.length > 3 && known.has(low))) return low;
    return [...low].map((x) => LETTER[x]).join(" ");
  });
  s = s.toLowerCase();
  s = s.replace(new RegExp(`(?<![${L}§])[bcdfghjklmnpqrstvwxzđ](?!${L})`, "gu"), (c) => LETTER[c]);
  return s.replace(/\s+/g, " ").replace(/\s+([,.?!])/g, "$1").replace(/([,.?!])(?=[^\s,.?!])/g, "$1 ").replace(/([,.?!])(?:\s*[,.?!])+/g, (x) => (/\?/.test(x) ? "?" : /!/.test(x) ? "!" : /\./.test(x) ? "." : ",")).replace(/^[\s,.?!]+|[\s,]+$/g, "");
}

// Sounds that only occur in English readings ("ây" is əɪ, so a bare ɪ after ə does not count).
const EN_SOUND = /[æɚɑʌʒθðɾɡʊᵻɐd]|(?<!t)ʃ|[iuɔɜ]ː|aɪ|eɪ|ɔɪ|(?<!ə)ɪ/;

export class G2P {
  /** lexicon: the unpacked text of lexicon.txt.gz */
  constructor(lexicon) {
    const [words, caps] = lexicon.split("\n\n");
    this.words = new Map(words.split("\n").map((l) => { const [w, ...p] = l.split("\t"); return [w, p]; }));
    this.caps = new Map(caps.trim().split("\n").map((l) => l.split("\t")));
  }

  normalize(text) {
    return normalize(text, this.caps, this.words);
  }

  /** A word that is not in the lexicon: the fewest known pieces, longest first; single letters by name. */
  guess(w) {
    const n = w.length, best = Array(n + 1).fill(null);
    best[n] = [0, []];
    for (let i = n - 1; i >= 0; i--)
      for (let j = n; j > i; j--) {
        const part = w.slice(i, j), e = j - i > 1 && this.words.get(part);
        if (!best[j] || (j - i > 1 && !e)) continue;
        const cost = best[j][0] + (e ? 1 + 1 / (j - i) : 2.2);
        if (!best[i] || cost < best[i][0]) {
          const p = e ? e[1] || e[0] : (LETTER[part] || "").split(" ").map((x) => (this.words.get(x) || [""])[0]).join(" ");
          best[i] = [cost, [p, ...best[j][1]]];
        }
      }
    return best[0][1].filter(Boolean).join(" ");
  }

  phonemize(text) {
    const tok = this.normalize(text).match(/§[a-z]+|[\p{L}\p{M}]+|[,.?!]/gu) || [];
    const entry = tok.map((w) => this.words.get(w));
    // Words spelled alike in both languages ("a", "do", "can") are read as English next to an English word.
    const en = tok.map((w, i) => w[0] === "§" || (entry[i] ? EN_SOUND.test(entry[i][0]) : /^[a-z]{4,}$/.test(w)));
    for (const [from, step] of [[0, 1], [tok.length - 1, -1]])
      for (let i = from; i >= 0 && i < tok.length; i += step) if (!en[i] && entry[i] && entry[i][1] && en[i - step]) en[i] = true;
    let out = "";
    tok.forEach((w, i) => {
      if (/[,.?!]/.test(w)) return void (out += w);
      const e = entry[i];
      const p = w[0] === "§" ? [...w.slice(1)].map((c) => EN_LETTER[c]).join(" ") : e ? (en[i] && e[1]) || e[0] : this.guess(w);
      if (p) out += (out ? " " : "") + p;
    });
    return out;
  }
}

export async function loadG2P(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`lexicon: HTTP ${r.status}`);
  const b = new Uint8Array(await r.arrayBuffer());
  // Some hosts already unpack .gz files on the way
  const text = b[0] === 0x1f && b[1] === 0x8b ? await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).text() : new TextDecoder().decode(b);
  return new G2P(text);
}
