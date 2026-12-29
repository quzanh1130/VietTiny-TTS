// Vietnamese and English text -> phonemes for VietTiny-TTS, without the 68 MB sea-g2p library.
// The lexicon (lexicon.txt.gz) is read off sea-g2p (Apache 2.0) and the Vietnamese number and symbol rules imitate it.
// data/vi/g2p.py is the same program in Python: change both, then run data/vi/test_g2p.py.

const DIGIT = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"];
const LETTER = { a: "a", b: "bê", c: "xê", d: "đê", đ: "đê", e: "e", f: "ép", g: "gờ", h: "hát", i: "i", j: "giây", k: "ca", l: "lờ", m: "mờ", n: "nờ", o: "ô", p: "phê", q: "qui", r: "rờ", s: "ét", t: "tê", u: "u", v: "vê", w: "vê kép", x: "ích", y: "y", z: "dét" };
const EN_LETTER = { a: "ˈeɪ", b: "bˈiː", c: "sˈiː", d: "dˈiː", e: "ˈiː", f: "ˈɛf", g: "dʒˈiː", h: "ˈeɪtʃ", i: "ˈaɪ", j: "dʒˈeɪ", k: "kˈeɪ", l: "ˈɛl", m: "ˈɛm", n: "ˈɛn", o: "ˈoʊ", p: "pˈiː", q: "kjˈuː", r: "ˈɑːɹ", s: "ˈɛs", t: "tˈiː", u: "jˈuː", v: "vˈiː", w: "dˈʌbəljˌuː", x: "ˈɛks", y: "wˈaɪ", z: "zˈiː" };
const UNIT = {
  km: "ki lô mét", m: "mét", cm: "xen ti mét", mm: "mi li mét", kg: "ki lô gam", g: "gam", mg: "mi li gam", l: "lít", ml: "mi li lít", ha: "héc ta",
  "km/h": "ki lô mét trên giờ", "m/s": "mét trên giây", m2: "mét vuông", "m²": "mét vuông", km2: "ki lô mét vuông", "km²": "ki lô mét vuông", m3: "mét khối", "m³": "mét khối",
  "%": "phần trăm", "°c": "độ xê", "°f": "độ ép", "°": "độ", đ: "đồng", "₫": "đồng", vnd: "việt nam đồng", vnđ: "việt nam đồng", $: "§usd", usd: "§usd", "€": "euro", eur: "euro",
  k: "nghìn", tr: "triệu", h: "giờ", p: "phút", s: "giây", gb: "gigabyte", mb: "megabyte", kb: "kilobyte", tb: "terabyte", v: "vê", w: "oát", kw: "ki lô oát", kwh: "ki lô oát giờ", hz: "héc", mbps: "megabits per second",
};
const SPELL = { LAN: "lan", NLP: "en eo pi", OEM: "âu i em", UI: "iu ai" };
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

const tidy = (s) =>
  s.replace(/\s+/g, " ").replace(/\s+([,.?!])/g, "$1").replace(/([,.?!])(?=[^\s,.?!])/g, "$1 ").replace(/([,.?!])(?:\s*[,.?!])+/g, (x) => (/\?/.test(x) ? "?" : /!/.test(x) ? "!" : /\./.test(x) ? "." : ",")).replace(/^[\s,.?!]+|[\s,]+$/g, "");

/** Written text -> words and , . ? ! only. "§usd" marks English letter names. */
export function normalize(text, caps = new Map(), known = new Map()) {
  let s = text.normalize("NFC").replace(/[\u200b-\u200d\ufeff]/g, "").replace(/[’‘]/g, "'").replace(/[\r\n]+/g, ". ");
  s = s.replace(/https?:\/\//gi, "").replace(/\b[\w.+-]+@[\w-]+(\.[\w-]+)+/g, (x) => x.replace("@", " a còng ").replace(/\./g, " chấm ").replace(/[_+-]/g, " "));
  s = s.replace(/\b(?:[a-z0-9-]+\.)+(?:com|vn|org|net|io|edu|gov|co)\b(\/[\w/.-]*)?/gi, (x) => x.replace(/\/$/, "").replace(/\./g, " chấm ").replace(/\//g, " trên ").replace(/-/g, " "));
  for (const [a, b] of ABBR) s = s.replace(a, b);
  // Our own name: spelled in Vietnamese syllables, because the English ones run together
  s = s.replace(/\bviet\s?tiny(?:([\s-]?tts)\b|\b)/gi, (_, tts) => (tts ? "việt tai ni, ti ti ét" : "việt tai ni"));
  // Letters that run together when read in English: a short pause before the "TTS" of a name, and Vietnamese syllables
  s = s.replace(/(?<=\p{L})-tts\b/giu, ", TTS").replace(/(?<=[^\s.!?:]\s+)(\p{Lu}\p{L}*\p{Ll}) TTS\b/gu, "$1, TTS");
  s = s.replace(/\b(?:LAN|NLP|OEM|UI)\b/g, (w) => SPELL[w]);
  s = s.replace(/\bVN-?(?=\d)/g, "§vn "); // flight VN-215, not the country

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
  s = s.replace(/\s[-–—]+\s/g, ", ").replace(/[-–—]/g, " ").replace(/(?<!\p{L})'|'(?!\p{L})/gu, " ").replace(/…|\.{2,}/g, ".").replace(/[;:()[\]{}]/g, ",").replace(/[^\p{L}\p{M}\s,.?!§']/gu, " ");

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
  s = s.replace(new RegExp(`(?<![${L}§'])[bcdfghjklmnpqrstvwxzđ](?![${L}'])`, "gu"), (c) => LETTER[c]);
  return tidy(s);
}

// ---- English sentences ----
const EN_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ");
const EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const EN_ORD = { one: "first", two: "second", three: "third", five: "fifth", eight: "eighth", nine: "ninth", twelve: "twelfth" };
const EN_TITLE = { Mr: "mister", Mrs: "missus", Ms: "miss", Dr: "doctor", Prof: "professor", Gen: "general", Capt: "captain", Lt: "lieutenant", Sgt: "sergeant", St: "saint", vs: "versus", Jr: "junior", Sr: "senior" };
const EN_UNIT = {
  "km/h": "kilometer per hour", mph: "mile per hour", km: "kilometer", cm: "centimeter", mm: "millimeter", m: "meter", kg: "kilogram", g: "gram", mg: "milligram", lb: "pound", lbs: "pound",
  ft: "foot", ml: "milliliter", l: "liter", gb: "gigabyte", mb: "megabyte", kb: "kilobyte", tb: "terabyte", hz: "hertz", mhz: "megahertz", ghz: "gigahertz", kw: "kilowatt", hrs: "hour", hr: "hour",
  min: "minute", sec: "second", "°c": "degree celsius", "°f": "degree fahrenheit", "°": "degree", "%": "percent",
};
const EN_SYMBOL = { "&": " and ", "+": " plus ", "=": " equals ", "@": " at ", "~": " about ", "≈": " about ", ">": " greater than ", "<": " less than ", "×": " times ", "÷": " divided by ", "#": " number ", "%": " percent ", "/": " slash " };
const MONTHS = "January February March April May June July August September October November December".split(" ");
const EN_SMALL = "in|on|at|to|of|is|it|be|we|he|me|my|by|do|go|if|no|or|so|up|us|an|as|am|the|and|not|you|all|new|now|for|but|are|was|has|had|can|get|out|see|who|why|how|yes|oh|ok";

const enDigits = (s) => [...s].map((c) => EN_ONES[c]).join(" ");
function enInteger(s) {
  if (s.length > 15) return enDigits(s);
  let n = Number(s);
  if (!n) return "zero";
  const names = ["", "thousand", "million", "billion", "trillion"], g = [];
  for (; n; n = Math.floor(n / 1000)) g.push(n % 1000);
  const out = [];
  for (let i = g.length - 1; i >= 0; i--) {
    const h = Math.floor(g[i] / 100), r = g[i] % 100;
    if (!g[i]) continue;
    if (h) out.push(EN_ONES[h], "hundred");
    if (r >= 20) out.push(EN_TENS[Math.floor(r / 10)]);
    if (r && (r < 20 || r % 10)) out.push(EN_ONES[r < 20 ? r : r % 10]);
    out.push(names[i]);
  }
  return out.filter(Boolean).join(" ");
}
const enOrdinal = (s) => enInteger(s).replace(/\w+$/, (w) => EN_ORD[w] || (/y$/.test(w) ? w.slice(0, -1) + "ieth" : w + "th"));
function enYear(s) {
  const a = +s.slice(0, 2), b = +s.slice(2);
  if (a === 20 && b < 10) return enInteger(s);
  return `${enInteger(String(a))} ${b === 0 ? "hundred" : b < 10 ? `oh ${EN_ONES[b]}` : enInteger(String(b))}`;
}
const enPlural = (w) => (/foot$/.test(w) ? w.replace(/foot$/, "feet") : /hertz$|percent$/.test(w) ? w : w.replace(/^(\w+)(.*)$/, "$1s$2"));
const EN_NUM = "\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+\\.\\d+|\\d+";
function enNumber(s) {
  const [a, b] = s.replace(/,/g, "").split(".");
  const i = (a.length > 1 && a[0] === "0") || (a.length > 6 && s === a) ? enDigits(a) : enInteger(a);
  return b ? `${i} point ${enDigits(b)}` : i;
}

/** English text -> words, "§abc" (letter names) and , . ? ! only. */
export function normalizeEnglish(text, caps = new Map(), known = new Map()) {
  let s = text.normalize("NFC").replace(/[\u200b-\u200d\ufeff]/g, "").replace(/[’‘`]/g, "'").replace(/[\r\n]+/g, ". ");
  s = s.replace(/https?:\/\//gi, "").replace(/\b(?:[\w.+-]+@)?(?:[a-z0-9-]+\.)+(?:com|vn|org|net|io|edu|gov|co|ai|dev)\b(?:\/[\w/.-]*)?/gi, (x) => x.replace(/\/$/, "").replace(/^www\./i, "§www.").replace(/@/g, " at ").replace(/\./g, " dot ").replace(/\//g, " slash ").replace(/[_+-]/g, " "));
  s = s.replace(/\be\.g\.,?/gi, "for example").replace(/\bi\.e\.,?/gi, "that is").replace(/\betc\b\.?/gi, "et cetera").replace(/(?<=\d\s?)([ap])\.?m\b\.?/gi, (_, a) => ` §${a.toLowerCase()}m `);
  s = s.replace(/\b([A-Z][a-z]+) St\b\.?/g, "$1 Street").replace(/\b(Mrs?|Ms|Dr|Prof|Gen|Capt|Lt|Sgt|St|vs|Jr|Sr)\b\.?/g, (_, a) => EN_TITLE[a]);
  s = s.replace(/(?<![A-Za-z.])(?:[A-Z]\.){2,}[A-Z]?(?![A-Za-z])/g, (x) => x.replace(/\./g, "") + (/\.$/.test(x) ? " " : ""));

  // Dates and times
  s = s.replace(/\b(\d{4})-(\d{2})-(\d{2})\b/g, (x, y, m, d) => (+m >= 1 && +m <= 12 && +d <= 31 ? `${MONTHS[m - 1]} ${enOrdinal(d)}, ${enYear(y)}` : x));
  s = s.replace(/\b(\d{1,2})\/(\d{1,2})\/(\d{4})\b/g, (x, a, b, y) => {
    const [m, d] = +a > 12 ? [b, a] : [a, b];
    return +m >= 1 && +m <= 12 && +d >= 1 && +d <= 31 ? `${MONTHS[m - 1]} ${enOrdinal(d)}, ${enYear(y)}` : x;
  });
  s = s.replace(new RegExp(`\\b(${MONTHS.join("|")})\\s+(\\d{1,2})(?:st|nd|rd|th)?(?![\\d:.,]*\\d)`, "g"), (x, m, d) => `${m} ${enOrdinal(d)}`);
  s = s.replace(new RegExp(`\\b(${MONTHS.join("|")})\\s+(\\d{1,2})(?:st|nd|rd|th)?,?\\s+(?=\\d{4}\\b)`, "g"), (x, m, d) => `${m} ${enOrdinal(d)}, `);
  s = s.replace(/\b(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)(\s?§[ap]m)?/g, (x, h, m, c, p) =>
    +h < 25 && +m < 60 ? `${enInteger(h)} ${m === "00" ? (p ? "" : "o'clock") : m[0] === "0" ? `oh ${EN_ONES[+m]}` : enInteger(m)}${c ? ` and ${enInteger(c)} seconds` : ""}${p || ""}` : x);

  // Ordinals, decades, money, ranges, fractions
  s = s.replace(/\b(\d+)(?:st|nd|rd|th)\b/gi, (_, n) => enOrdinal(n));
  s = s.replace(/(?<![\d.,])'?(\d{2}|1[1-9]\d0|20\d0)'?s\b/g, (_, n) => (n.length === 4 ? enYear(n) : enInteger(n)).replace(/y$/, "ie") + "s");
  s = s.replace(new RegExp(`([$€£])\\s?(${EN_NUM})(?:\\s?(thousand|million|billion|trillion|k|m|bn)\\b)?`, "gi"), (_, c, n, k) => {
    const [one, sub] = { $: ["dollar", "cent"], "€": ["euro", "cent"], "£": ["pound", "penny"] }[c];
    if (k) return `${enNumber(n)} ${{ k: "thousand", m: "million", bn: "billion" }[k.toLowerCase()] || k} ${one}s`;
    const [a, b] = n.replace(/,/g, "").split(".");
    const w = `${enInteger(a)} ${one}${+a === 1 ? "" : "s"}`;
    return b && b.length === 2 && +b ? `${+a ? w + " and " : ""}${enInteger(b)} ${+b === 1 ? sub : sub === "penny" ? "pence" : sub + "s"}` : b && +b ? `${enNumber(n)} ${one}s` : w;
  });
  s = s.replace(/\b1\/2\b/g, " a half ").replace(/\b1\/4\b/g, " a quarter ").replace(/\b3\/4\b/g, " three quarters ");
  s = s.replace(/(?<![\d.])\d+(?:-\d+){2,}(?![\d.,])/g, (x) => x.split("-").map(enDigits).join(", "));
  s = s.replace(/(\d)\s?[-–—]\s?(?=\d)/g, "$1 to ").replace(/(^|[\s(])[-−](?=\d)/g, "$1minus ");

  // Numbers with units, years, the rest
  const unit = Object.keys(EN_UNIT).sort((a, b) => b.length - a.length).join("|");
  s = s.replace(new RegExp(`(?<![\\d.,])(${EN_NUM})\\s?(${unit})(?![\\p{L}\\d])`, "giu"), (_, n, u) => ` ${enNumber(n)} ${n === "1" ? EN_UNIT[u.toLowerCase()] : enPlural(EN_UNIT[u.toLowerCase()])} `);
  s = s.replace(/(?<=\p{L})(?=\d)|(?<=\d)(?=\p{L})/gu, " ");
  s = s.replace(/(?<![\d.,])(1[1-9]\d\d|20\d\d)(?!\d|[.,]\d)/g, (y) => ` ${enYear(y)} `);
  s = s.replace(new RegExp(EN_NUM, "g"), (n) => ` ${enNumber(n)} `);

  // Symbols and punctuation; apostrophes stay inside words
  s = s.replace(/[*_]+/g, " ").replace(/[&+=@~≈><×÷#%/]/g, (c) => EN_SYMBOL[c]).replace(/\s[-–—]+\s|—/g, ", ").replace(/[-–−]/g, " ");
  s = s.replace(/…|\.{2,}/g, ".").replace(/[;:()[\]{}]/g, ",").replace(/(?<!\p{L})'|'(?!\p{L})/gu, " ").replace(/[^\p{L}\p{M}\s,.?!§']/gu, " ");
  s = s.replace(/(?<=\p{Ll})(?=\p{Lu})/gu, " ");

  // Capitals: letter names, unless it is a word or the whole text is in capitals
  const shout = !/\p{Ll}/u.test(text) && /\p{Lu}{2,}\s+\p{Lu}{2,}/u.test(text), small = new RegExp(`^(?:${EN_SMALL})$`);
  s = s.replace(/(?<![\p{L}§'])\p{Lu}{2,}(?![\p{L}'])/gu, (w) => {
    const low = w.toLowerCase();
    if (shout || !/^[A-Z]+$/.test(w)) return low;
    if (w === "US" || w === "IT") return "§" + low;
    return small.test(low) || caps.get(w) === "=" || (w.length > 3 && known.has(low)) ? low : "§" + low;
  });
  s = s.toLowerCase().replace(/(?<![\p{L}§'])[b-hj-z](?![\p{L}'])/gu, "§$&");
  return tidy(s);
}

// Sounds that only occur in English readings ("ây" is əɪ, so a bare ɪ after ə does not count).
const EN_SOUND = /[æɚɑʌʒθðɾɡʊᵻɐd]|(?<!t)ʃ|[iuɔɜ]ː|aɪ|eɪ|ɔɪ|(?<!ə)ɪ/;
const VI_MARK = /[\u0300\u0301\u0302\u0303\u0306\u0309\u031b\u0323đ]/;
const WORD = /§[a-z]+|[\p{L}\p{M}]+(?:'\p{L}+)*|[,.?!]/gu;
const SYLLABLE = /^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?[aeiouy]{1,3}(ch|nh|ng|[cmnpt])?$/;
const LETTERS = "\0abcdefghijklmnopqrstuvwxyz'";
const plainLetters = (w) => w.normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/g, "d");

export class G2P {
  /** lexicon: the unpacked text of lexicon.txt.gz. ort, letters: ONNX Runtime and a session of letters.onnx, for unlisted words. */
  constructor(lexicon, ort = null, letters = null) {
    const [words, caps, sounds, cost, two] = lexicon.split("\n\n");
    this.words = new Map(words.split("\n").map((l) => { const [w, ...p] = l.split("\t"); return [w, p]; }));
    this.caps = new Map(caps.trim().split("\n").map((l) => l.split("\t")));
    this.sounds = [...(sounds || "").trimEnd()];
    // Cost of each Vietnamese word, "học sinh" as well as "học"; English words with two readings and the weights that choose.
    const rows = (s) => (s ? s.trim().split("\n").map((l) => l.split("\t")) : []);
    this.cost = new Map(rows(cost).map(([w, c]) => [w, +c]));
    this.two = new Map(rows(two).filter((r) => r.length === 4).map(([w, a, b, s]) => [w, [a, b, +s]]));
    this.weight = new Map(rows(two).filter((r) => r.length === 2).map(([k, v]) => [k, +v]));
    Object.assign(this, { ort, letters, learned: new Map() });
  }

  /** Text -> sentences; "Dr. Smith" and "TP. Huế" are not split. */
  sentences(text) {
    return text.split(/(?<=[.!?…])(?<!(?<!\p{L})(?:Mrs?|Ms|Dr|Prof|Gen|Capt|Lt|Sgt|St|vs|TP|GS|PGS|TS|Th\.?S|BS|Q|P)\.)\s+|\n+/u).filter((s) => /[\p{L}\d]/u.test(s));
  }

  isEnglish(text) {
    const w = text.normalize("NFC").replace(/[’‘]/g, "'").replace(/(?<=\p{Ll})(?=\p{Lu})/gu, " ").toLowerCase().match(/[\p{L}\p{M}]+(?:'\p{L}+)*/gu) || [];
    if (w.filter((x) => VI_MARK.test(x.normalize("NFD"))).length > w.length / 10) return false;
    const n = w.filter((x) => { const e = this.words.get(x); return x.includes("'") || (e ? !!e[1] || EN_SOUND.test(e[0]) : x.length > 2); }).length;
    return n > 1 && n >= 0.6 * w.length;
  }

  normalize(text) {
    return this.sentences(text).map((s) => (this.isEnglish(s) ? normalizeEnglish : normalize)(s, this.caps, this.words)).join(" ");
  }

  /** [phonemes, is it an English sentence] of every sentence. A single word like "Hello!" goes with the English sentence next to it. */
  styled(text) {
    const s = this.sentences(text), en = s.map((x) => this.isEnglish(x));
    const one = s.map((x) => x.trim().split(/\s+/).length === 1 && !VI_MARK.test(x.normalize("NFD")));
    return s.map((x, i) => [this.phonemize(x), en[i] || (one[i] && en.slice(Math.max(i - 1, 0), i + 2).some(Boolean))]).filter(([p]) => /[^\s,.?!]/.test(p));
  }

  /** Dictionary entry [sounds, sounds between English words], possessives and learned words included. */
  entry(w) {
    const e = this.words.get(w) || this.learned.get(w);
    if (e || !/'s$/.test(w)) return e;
    const b = this.entry(w.slice(0, -2)), p = b && (b[1] || b[0]);
    return p && [p + (/(?:[szʃʒ])$/.test(p) ? "ᵻz" : /[ptkfθ]$/.test(p) ? "s" : "z")];
  }

  /** Ask the letters model about words that are in no list. Without a model they are pieced together by guess(). */
  async learn(text) {
    if (!this.letters) return;
    for (const s of this.sentences(text)) {
      const en = this.isEnglish(s);
      for (const w of this.normalize(s).match(WORD) || []) {
        const x = plainLetters(w).replace(/'s$/, ""), key = w.replace(/'s$/, "");
        if (this.entry(w) || !/^[a-z'’]{2,30}$/.test(x) || (!en && !/^[a-z]{4,}$/.test(key))) continue;
        const ids = BigInt64Array.from([...x], (c) => BigInt(LETTERS.indexOf(c)));
        const { data, dims } = (await this.letters.run({ letters: new this.ort.Tensor("int64", ids, [1, ids.length]) })).sounds;
        let out = "", last = 0;
        for (let t = 0, k = dims[2]; t < dims[1]; t++) {
          let best = 0;
          for (let c = 1; c < k; c++) if (data[t * k + c] > data[t * k + best]) best = c;
          if (best && best !== last) out += this.sounds[best - 1];
          last = best;
        }
        if (out) this.learned.set(key, [out]);
      }
    }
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

  /** "I read it yesterday": the sounds of a word with two readings, chosen by its neighbours. */
  reading(tok, i) {
    const w = tok[i], f = [], at = (k) => this.weight.get(k) || 0;
    let [first, second, score] = this.two.get(w);
    for (const [name, j] of [["a", i - 1], ["b", i - 2], ["c", i - 3], ["x", i + 1], ["y", i + 2], ["z", i + 3]]) {
      const v = j >= 0 && j < tok.length ? tok[j].replace(/^§/, "") : "^";
      f.push(name + v);
      if (v.length > 4 && "abxy".includes(name)) f.push(`${name}~${v.slice(-2)}`);
    }
    for (const k of f) score += at(`${w}:${k}`) + (w === "read" || w === "content" ? 0 : at(k));
    for (const v of new Set(tok)) score += at(`${w}:*${v}`);
    return score > 0 ? second : first;
  }

  /** For each token: does it continue the Vietnamese word before it ("học" -> "sinh")? Cheapest split into known words. */
  joined(tok) {
    const out = tok.map(() => false);
    for (let i = 0, j; i < tok.length; i = j + 1) {
      for (j = i; j < tok.length && !/^[,.?!]$/.test(tok[j]); ) j++;
      const best = [[0, 0]];
      for (let e = 1; e <= j - i; e++)
        for (let k = 1; k <= Math.min(4, e); k++) {
          const c = this.cost.get(tok.slice(i + e - k, i + e).join(" ")) ?? (k === 1 ? 40 : null);
          if (c !== null && (!best[e] || best[e - k][0] + c < best[e][0])) best[e] = [best[e - k][0] + c, k];
        }
      for (let e = j - i; e > 0; e -= best[e][1]) for (let k = 1; k < best[e][1]; k++) out[i + e - k] = true;
    }
    return out;
  }

  /** One sentence -> phonemes. */
  phonemize(text) {
    const english = this.isEnglish(text), tok = (english ? normalizeEnglish : normalize)(text, this.caps, this.words).match(WORD) || [];
    const entry = tok.map((w) => this.entry(w)), join = english ? tok.map(() => false) : this.joined(tok);
    const compound = join.map((a, i) => a || !!join[i + 1]); // "máy in": not the English "in"
    // Words spelled alike in both languages ("a", "do", "can") are read as English next to an English word.
    const en = tok.map((w, i) => english || w[0] === "§" || w.includes("'") || (entry[i] ? EN_SOUND.test(entry[i][0]) || (/^[a-z]+$/.test(w) && !SYLLABLE.test(w)) : /^[a-z]{4,}$/.test(w)));
    for (const [from, step] of [[0, 1], [tok.length - 1, -1]])
      for (let i = from; i >= 0 && i < tok.length; i += step) if (!en[i] && !compound[i] && entry[i] && entry[i][1] && en[i - step]) en[i] = true;
    let out = "";
    tok.forEach((w, i) => {
      if (/^[,.?!]$/.test(w)) return void (out += w);
      const e = entry[i];
      const p = w[0] === "§" ? [...w.slice(1)].map((c) => EN_LETTER[c]).join(" ") : en[i] && this.two.has(w) ? this.reading(tok, i) : e ? (en[i] && e[1]) || e[0] : this.guess(plainLetters(w) === w || !english ? w : plainLetters(w));
      if (p) out += (out ? " " : "") + p;
    });
    return out;
  }
}

export async function loadG2P(url, ort = null, lettersUrl = null) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`lexicon: HTTP ${r.status}`);
  const b = new Uint8Array(await r.arrayBuffer());
  // Some hosts already unpack .gz files on the way
  const text = b[0] === 0x1f && b[1] === 0x8b ? await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).text() : new TextDecoder().decode(b);
  const m = ort && lettersUrl && (await fetch(lettersUrl));
  return new G2P(text, ort, m && m.ok ? await ort.InferenceSession.create(new Uint8Array(await m.arrayBuffer()), { executionProviders: ["wasm"] }) : null);
}
