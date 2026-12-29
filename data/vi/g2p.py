"""Vietnamese and English text -> phonemes for VietTiny-TTS, without the 68 MB sea-g2p library.

The lexicon (lexicon.txt.gz) is read off sea-g2p (Apache 2.0) and the Vietnamese number and symbol rules imitate it.
web/g2p.js is the same program in JavaScript: change both, then run data/vi/test_g2p.py.
"""
import gzip
import unicodedata
from functools import lru_cache
from pathlib import Path

import regex


@lru_cache(None)
def R(pattern, flags=""):
    r"""Compile a JavaScript regular expression: there \b, \w and \d know ASCII only."""
    out, cls, i = "", False, 0
    while i < len(pattern):
        c = pattern[i : i + 2]
        if c[0] == "\\":
            out += {r"\w": "a-zA-Z0-9_" if cls else "[a-zA-Z0-9_]", r"\d": "0-9" if cls else "[0-9]", r"\/": "/",
                    r"\b": "(?:(?<![a-zA-Z0-9_])(?=[a-zA-Z0-9_])|(?<=[a-zA-Z0-9_])(?![a-zA-Z0-9_]))"}.get(c, c)
            i += 2
            continue
        cls = c[0] == "[" or (cls and c[0] != "]")
        out += r"\[" if c[0] == "[" and out.endswith("[") else c[0]
        i += 1
    return regex.compile(out, regex.V0 | (regex.I if "i" in flags else 0))


def sub(p, to, s, flags=""):
    return R(p, flags).sub(to, s)


DIGIT = "không một hai ba bốn năm sáu bảy tám chín".split()
LETTER = {
    "a": "a", "b": "bê", "c": "xê", "d": "đê", "đ": "đê", "e": "e", "f": "ép", "g": "gờ", "h": "hát", "i": "i", "j": "giây", "k": "ca", "l": "lờ", "m": "mờ", "n": "nờ",
    "o": "ô", "p": "phê", "q": "qui", "r": "rờ", "s": "ét", "t": "tê", "u": "u", "v": "vê", "w": "vê kép", "x": "ích", "y": "y", "z": "dét",
}
EN_LETTER = {
    "a": "ˈeɪ", "b": "bˈiː", "c": "sˈiː", "d": "dˈiː", "e": "ˈiː", "f": "ˈɛf", "g": "dʒˈiː", "h": "ˈeɪtʃ", "i": "ˈaɪ", "j": "dʒˈeɪ", "k": "kˈeɪ", "l": "ˈɛl", "m": "ˈɛm",
    "n": "ˈɛn", "o": "ˈoʊ", "p": "pˈiː", "q": "kjˈuː", "r": "ˈɑːɹ", "s": "ˈɛs", "t": "tˈiː", "u": "jˈuː", "v": "vˈiː", "w": "dˈʌbəljˌuː", "x": "ˈɛks", "y": "wˈaɪ",
    "z": "zˈiː",
}
UNIT = {
    "km": "ki lô mét", "m": "mét", "cm": "xen ti mét", "mm": "mi li mét", "kg": "ki lô gam", "g": "gam", "mg": "mi li gam", "l": "lít", "ml": "mi li lít", "ha": "héc ta",
    "km/h": "ki lô mét trên giờ", "m/s": "mét trên giây", "m2": "mét vuông", "m²": "mét vuông", "km2": "ki lô mét vuông", "km²": "ki lô mét vuông", "m3": "mét khối",
    "m³": "mét khối", "%": "phần trăm", "°c": "độ xê", "°f": "độ ép", "°": "độ", "đ": "đồng", "₫": "đồng", "vnd": "việt nam đồng", "vnđ": "việt nam đồng", "$": "§usd",
    "usd": "§usd", "€": "euro", "eur": "euro", "k": "nghìn", "tr": "triệu", "h": "giờ", "p": "phút", "s": "giây", "gb": "gigabyte", "mb": "megabyte", "kb": "kilobyte",
    "tb": "terabyte", "v": "vê", "w": "oát", "kw": "ki lô oát", "kwh": "ki lô oát giờ", "hz": "héc", "mbps": "megabits per second",
}
SYMBOL = {
    "&": " và ", "+": " cộng ", "=": " bằng ", "@": " a còng ", "~": " khoảng ", "≈": " khoảng ", "≥": " lớn hơn hoặc bằng ", "≤": " nhỏ hơn hoặc bằng ", ">": " lớn hơn ",
    "<": " nhỏ hơn ", "×": " nhân ", "÷": " chia ", "²": " bình phương", "#": " thăng ", "%": " phần trăm ",
}
EN_ORD = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}
EN_TITLE = {
    "Mr": "mister", "Mrs": "missus", "Ms": "miss", "Dr": "doctor", "Prof": "professor", "Gen": "general", "Capt": "captain", "Lt": "lieutenant", "Sgt": "sergeant",
    "St": "saint", "vs": "versus", "Jr": "junior", "Sr": "senior",
}
EN_UNIT = {
    "km/h": "kilometer per hour", "mph": "mile per hour", "km": "kilometer", "cm": "centimeter", "mm": "millimeter", "m": "meter", "kg": "kilogram", "g": "gram",
    "mg": "milligram", "lb": "pound", "lbs": "pound", "ft": "foot", "ml": "milliliter", "l": "liter", "gb": "gigabyte", "mb": "megabyte", "kb": "kilobyte",
    "tb": "terabyte", "hz": "hertz", "mhz": "megahertz", "ghz": "gigahertz", "kw": "kilowatt", "hrs": "hour", "hr": "hour", "min": "minute", "sec": "second",
    "°c": "degree celsius", "°f": "degree fahrenheit", "°": "degree", "%": "percent",
}
EN_SYMBOL = {
    "&": " and ", "+": " plus ", "=": " equals ", "@": " at ", "~": " about ", "≈": " about ", ">": " greater than ", "<": " less than ", "×": " times ",
    "÷": " divided by ", "#": " number ", "%": " percent ", "/": " slash ",
}
SPELL = {"LAN": "lan", "NLP": "en eo pi", "OEM": "âu i em", "UI": "iu ai"}
ABBR = [
    (R(r'''\bTP\.?\s*HCM\b''', 'i'), 'thành phố hồ chí minh'),
    (R(r'''\bTP\.\s*(?=\p{Lu})''', ''), 'thành phố '),
    (R(r'''\bTPHCM\b''', ''), 'thành phố hồ chí minh'),
    (R(r'''\bv\.v\.?''', 'i'), 'vân vân'),
    (R(r'''\bGS\.\s*TS\.?''', ''), 'giáo sư tiến sĩ '),
    (R(r'''\bPGS\.\s*TS\.?''', ''), 'phó giáo sư tiến sĩ '),
    (R(r'''\bTh\.?S\b\.?''', ''), 'thạc sĩ'),
    (R(r'''\bTS\.\s*(?=\p{Lu})''', ''), 'tiến sĩ '),
    (R(r'''\bBS\.\s*(?=\p{Lu})''', ''), 'bác sĩ '),
    (R(r'''\bQ\.\s*(?=\d)''', ''), 'quận '),
    (R(r'''\bP\.\s*(?=\d)''', ''), 'phường '),
    (R(r'''\bSĐT\b''', ''), 'số điện thoại'),
    (R(r'''\bzalo\b''', 'i'), 'da lô'),
    (R(r'''(?<=\p{Ll})(?=\p{Lu})''', ''), ' '),
    (R(r'''(nghìn|ngàn|triệu|tỷ|tỉ)\s?(?:\$|usd\b)''', 'i'), '\\g<1> đô la'),
    (R(r'''(nghìn|ngàn|triệu|tỷ|tỉ)\s?(?:₫|đ(?!\p{L})|vnđ\b|vnd\b)''', 'i'), '\\g<1> đồng'),
]
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


def digits(s):
    return " ".join(DIGIT[int(c)] for c in s)


def below1000(n, full):
    h, t, u, out = n // 100, n // 10 % 10, n % 10, []
    if h or full:
        out += [DIGIT[h], "trăm"]
    if t > 1:
        out += [DIGIT[t], "mươi"]
    elif t == 1:
        out.append("mười")
    elif u and (h or full):
        out.append("lẻ")
    if u:
        out.append("mốt" if u == 1 and t > 1 else "lăm" if u == 5 and t else DIGIT[u])
    return " ".join(out)


def integer(s):
    """Digit string -> words: 2026 -> "hai nghìn không trăm hai mươi sáu"."""
    if len(s) > 15:
        return digits(s)
    n = int(s)
    if not n:
        return DIGIT[0]
    g = []
    while n:
        g.append(n % 1000)
        n //= 1000
    out = []
    for i in range(len(g) - 1, -1, -1):
        if g[i]:
            out += [below1000(g[i], i < len(g) - 1), ["", "nghìn", "triệu", "tỷ", "nghìn tỷ"][i]]
    return " ".join(x for x in out if x)


def plain(s):
    """A bare run of digits: phone numbers and codes are read digit by digit."""
    return digits(s) if (len(s) > 1 and s[0] == "0") or (len(s) > 6 and not s.endswith("000")) else integer(s)


NUM = r"\d+(?:\.\d{3})+(?:,\d+)?(?![\d])|\d+(?:,\d{3}){2,}(?!\d)|\d+,000(?!\d)|\d+[.,]\d+|\d+"


def number(s):
    if R(r"^\d+(\.\d{3})+(,\d+)?$").search(s) and not R(r"^0\d").search(s):
        a, _, b = s.partition(",")
        return integer(a.replace(".", "")) + (" phẩy " + digits(b) if b else "")
    if R(r"^\d+(,\d{3}){2,}$").search(s) or R(r"^[1-9]\d*,000$").search(s):
        return integer(s.replace(",", ""))
    m = R(r"^(\d+)([.,])(\d+)$").search(s)
    if m:
        return f"{plain(m[1])} {'phẩy' if m[2] == ',' else 'chấm'} {digits(m[3])}"
    return digits(s.replace(".", "")) if "." in s else plain(s)


def ok_date(d, m):
    return 1 <= int(d) <= 31 and 1 <= int(m) <= 12


def roman(s):
    v = [ROMAN[c] for c in s]
    return sum(-a if a < b else a for a, b in zip(v, v[1:] + [0]))


def tidy(s):
    s = sub(r"([,.?!])(?=[^\s,.?!])", r"\1 ", sub(r"\s+([,.?!])", r"\1", sub(r"\s+", " ", s)))
    s = sub(r"([,.?!])(?:\s*[,.?!])+", lambda m: next((c for c in "?!." if c in m[0]), ","), s)
    return sub(r"^[\s,.?!]+|[\s,]+$", "", s)


def clean(text):
    return sub(r"[\r\n]+", ". ", sub(r"[’‘`]", "'", sub(r"[\u200b-\u200d\ufeff]", "", unicodedata.normalize("NFC", text))))


def is_shout(text):
    return not R(r"\p{Ll}").search(text) and bool(R(r"\p{Lu}{2,}\s+\p{Lu}{2,}").search(text))


def normalize(text, caps, known):
    """Written Vietnamese -> words and , . ? ! only. "§usd" marks English letter names."""
    s = sub(r"https?:\/\/", "", clean(text), "i")
    s = sub(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+", lambda m: sub(r"[_+-]", " ", m[0].replace("@", " a còng ", 1).replace(".", " chấm ")), s)
    s = sub(r"\b(?:[a-z0-9-]+\.)+(?:com|vn|org|net|io|edu|gov|co)\b(\/[\w\/.-]*)?",
            lambda m: sub(r"\/$", "", m[0]).replace(".", " chấm ").replace("/", " trên ").replace("-", " "), s, "i")
    for p, to in ABBR:
        s = p.sub(to, s)
    # Our own name: spelled in Vietnamese syllables, because the English ones run together
    s = sub(r"\bviet\s?tiny(?:([\s-]?tts)\b|\b)", lambda m: "việt tai ni, ti ti ét" if m[1] else "việt tai ni", s, "i")
    # Letters that run together when read in English: a short pause before the "TTS" of a name, and Vietnamese syllables
    s = sub(r"(?<=\p{L})-tts\b", ", TTS", s, "i")
    s = sub(r"(?<=[^\s.!?:]\s+)(\p{Lu}\p{L}*\p{Ll}) TTS\b", lambda m: m[1] + ", TTS", s)
    s = sub(r"\b(?:LAN|NLP|OEM|UI)\b", lambda m: SPELL[m[0]], s)
    s = sub(r"\bVN-?(?=\d)", "§vn ", s)  # flight VN-215, not the country

    # Dates
    full = lambda x, d, m, y: f"ngày {integer(d)} tháng {integer(m)} năm {integer(y)}" if ok_date(d, m) else x
    s = sub(r"(ngày\s+)?\b(\d{1,2})([\/.-])(\d{1,2})\3(\d{4})\b", lambda m: full(m[0], m[2], m[4], m[5]), s, "i")
    s = sub(r"(ngày\s+)?\b(\d{4})-(\d{1,2})-(\d{1,2})\b", lambda m: full(m[0], m[4], m[3], m[2]), s, "i")
    s = sub(r"(tháng\s+|quý\s+)?(?<![\d\/])(\d{1,2})\/(\d{4})\b",
            lambda m: f"{m[1] or 'tháng '}{integer(m[2])} năm {integer(m[3])}" if 1 <= int(m[2]) <= 12 else m[0], s, "i")

    def day_month(m):
        x, p, d, mo = m[0], m[1], m[2], m[3]
        if ok_date(d, mo) and x != "24/7" and (p or (int(d) > 12 and not (d == "24" and mo == "7"))):
            return f"{p or ''}{integer(d)} tháng {integer(mo)}"
        return f"{p or ''}{plain(d)} trên {plain(mo)}"

    s = sub(r"((?:ngày|mùng|hôm nay|hôm qua|ngày mai|sáng|trưa|chiều|tối|đêm|sáng nay|chiều nay|tối nay|rằm|lễ|từ|đến|trước|sau|chủ nhật|thứ (?:hai|ba|tư|năm|sáu|bảy|\d)),?\s+|\()?(?<![\d\/.,])(\d{1,2})\/(\d{1,2})(?![\d\/])",
            day_month, s, "i")

    # Times
    s = sub(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b", lambda m: f"{integer(m[1])} giờ {integer(m[2])} phút" + (f" {integer(m[3])} giây" if m[3] else "")
            if int(m[1]) < 25 and int(m[2]) < 60 else m[0], s)
    s = sub(r"\b(\d{1,2})\s?[hg](\d{2})(?:\s?(?:p|ph|phút))?(?![\p{L}\d])", lambda m: f"{integer(m[1])} giờ {integer(m[2])} phút", s, "i")

    # A.R.G.U.S. -> ARGUS; groups like 505-127-5223 are numbers to dial, not ranges
    s = sub(r"(?<![\p{L}.])(?:\p{Lu}\.){2,}\p{Lu}?(?!\p{L})", lambda m: m[0].replace(".", "") + (" " if m[0].endswith(".") else ""), s)
    s = sub(r"(?<![\d.,])\d+(?:-\d+){2,}(?![\d.,])", lambda m: ", ".join(map(digits, m[0].split("-"))), s)

    # Money before the number, ranges, minus, metres written 1m75
    s = sub(rf"([$€])\s?({NUM})(\s?(?:nghìn|ngàn|triệu|tỷ|tỉ))?",
            lambda m: f"{m[2]}{m[3]} {'đô la' if m[1] == '$' else 'euro'}" if m[3] else f"{m[2]} {m[1]}", s)
    s = sub(r"\b(\d)m(\d{1,2})\b(?!\s?[²2])", lambda m: m[0] if m[2] in "23" else f"{DIGIT[int(m[1])]} mét {DIGIT[int(m[2])] if len(m[2]) == 1 else integer(m[2])}", s)
    s = sub(r"(?<![\d.])(\d{4})[ -](\d{4})(?![\d.])", lambda m: f"{digits(m[1])} {digits(m[2])}" if m[1] in ("1800", "1900") and not 1899 < int(m[2]) < 2101 else m[0], s)
    s = sub(r"(?<![\d.])(0\d{2,3})[ .-](\d{3})[ .-](\d{3,4})(?![\d.])", lambda m: ", ".join(map(digits, m.groups())), s)
    s = sub(r"(\d)\s[-−]\s(?=\d[\d.,]*\s?=)", r"\1 trừ ", s)
    s = sub(r"(\d(?:[\d.,]*\d)?\s?(?:%|h|k|km|kg|g|m|cm|đ|tr|triệu|tỷ)?)\s?[-–—]\s?(?=\d)", r"\1 đến ", s)
    s = sub(r"\+(?=\d{8})", " cộng ", sub(r"(^|[\s(])[-−](?=\d)", r"\1âm ", s))

    # Numbers with units, then the rest
    def with_unit(m):
        n, gap, u = m[1], m[2], m[3]
        # "5 K" or "2 s" with a space is more often a letter than a unit
        if gap and len(u) == 1 and R("[a-z]", "i").search(u) and u not in "mgl":
            return f"{number(n)} {u}"
        return f" {number(n)} {UNIT[u.lower()]} "

    s = sub(rf"({NUM})(\s?)({UNITS})(?![\p{{L}}\d²³])", with_unit, s, "i")
    s = sub(r"(?<!\p{L})([Tt]hứ|[Tt]hế kỷ|[Cc]hương|[Pp]hần|[Tt]ập|[Kk]hóa|[Hh]ạng|[Cc]ấp|[Qq]uý|[Kk]ỳ|[Ll]ần|[Vv]ua|[Đđ]ời|[Ll]oại|[Đđ]iều)\s+([IVXL]+)(?!\p{L})",
            lambda m: f"{m[1]} {integer(str(roman(m[2])))}", s)
    s = sub(r"(?<=\p{L})(?=\d)|(?<=\d)(?=\p{L})", " ", s)
    s = sub(NUM, lambda m: f" {number(m[0])} ", s)

    # Symbols and punctuation
    s = sub(r"[ \t]x[ \t](?=(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)(?![a-zA-Z0-9_]))", " nhân ", sub(r"(?<=\p{L})\/(?=\p{L})", " ", s))
    s = sub(r"[&+=@~≈≥≤><×÷²#%]", lambda m: SYMBOL.get(m[0], "undefined"), sub(r"\*+|_+", " ", s)).replace("/", " trên ")
    s = sub(r"(?<!\p{L})'|'(?!\p{L})", " ", sub(r"[-–—]", " ", sub(r"\s[-–—]+\s", ", ", s)))
    s = sub(r"[^\p{L}\p{M}\s,.?!§']", " ", sub(r"[;:()[\]{}]", ",", sub(r"…|\.{2,}", ".", s)))

    # Capitals: abbreviations unless the whole text is in capitals
    shout = is_shout(text)

    def capital(m):
        w, low = m[0], m[0].lower()
        c = caps.get(w)
        if shout or not R("^[A-ZĐ]+$").search(w):
            return low
        if c == "*":
            return "§" + low
        if c and c != "=":
            return c
        if c == "=" or (len(w) > 3 and low in known):
            return low
        return " ".join(LETTER[x] for x in low)

    s = sub(r"(?<![\p{L}§])\p{Lu}{2,}(?!\p{L})", capital, s).lower()
    return tidy(sub(r"(?<![\p{L}§'])[bcdfghjklmnpqrstvwxzđ](?![\p{L}'])", lambda m: LETTER[m[0]], s))


# ---- English sentences ----
EN_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
MONTHS = "January February March April May June July August September October November December".split()
EN_SMALL = set("in on at to of is it be we he me my by do go if no or so up us an as am the and not you all new now for but are was has had can get out see who why how yes oh ok".split())
UNITS, EN_UNITS = ("|".join(regex.sub(r"([$/])", r"\\\1", u) for u in sorted(d, key=len, reverse=True)) for d in (UNIT, EN_UNIT))
EN_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+"


def en_digits(s):
    return " ".join(EN_ONES[int(c)] for c in s)


def en_integer(s):
    if len(s) > 15:
        return en_digits(s)
    n = int(s)
    if not n:
        return "zero"
    g = []
    while n:
        g.append(n % 1000)
        n //= 1000
    out = []
    for i in range(len(g) - 1, -1, -1):
        h, r = divmod(g[i], 100)
        if not g[i]:
            continue
        if h:
            out += [EN_ONES[h], "hundred"]
        if r >= 20:
            out.append(EN_TENS[r // 10])
        if r and (r < 20 or r % 10):
            out.append(EN_ONES[r if r < 20 else r % 10])
        out.append(["", "thousand", "million", "billion", "trillion"][i])
    return " ".join(x for x in out if x)


def en_ordinal(s):
    a, _, w = en_integer(s).rpartition(" ")
    return (a + " " + (EN_ORD.get(w) or (w[:-1] + "ieth" if w[-1] == "y" else w + "th"))).strip()


def en_year(s):
    a, b = int(s[:2]), int(s[2:])
    if a == 20 and b < 10:
        return en_integer(s)
    return f"{en_integer(str(a))} {'hundred' if b == 0 else 'oh ' + EN_ONES[b] if b < 10 else en_integer(str(b))}"


def en_plural(w):
    if w.endswith("foot"):
        return w[:-4] + "feet"
    a, sp, b = w.partition(" ")
    return w if w.endswith(("hertz", "percent")) else a + "s" + sp + b


def en_number(s):
    a, _, b = s.replace(",", "").partition(".")
    i = en_digits(a) if (len(a) > 1 and a[0] == "0") or (len(a) > 6 and s == a) else en_integer(a)
    return f"{i} point {en_digits(b)}" if b else i


def normalize_english(text, caps, known):
    """English text -> words, "§abc" (letter names) and , . ? ! only."""
    s = sub(r"https?:\/\/", "", clean(text), "i")
    s = sub(r"\b(?:[\w.+-]+@)?(?:[a-z0-9-]+\.)+(?:com|vn|org|net|io|edu|gov|co|ai|dev)\b(?:\/[\w\/.-]*)?",
            lambda m: sub(r"[_+-]", " ", sub(r"^www\.", "§www.", sub(r"\/$", "", m[0]), "i").replace("@", " at ").replace(".", " dot ").replace("/", " slash ")), s, "i")
    s = sub(r"\betc\b\.?", "et cetera", sub(r"\bi\.e\.,?", "that is", sub(r"\be\.g\.,?", "for example", s, "i"), "i"), "i")
    s = sub(r"(?<=\d\s?)([ap])\.?m\b\.?", lambda m: f" §{m[1].lower()}m ", s, "i")
    s = sub(r"\b(Mrs?|Ms|Dr|Prof|Gen|Capt|Lt|Sgt|St|vs|Jr|Sr)\b\.?", lambda m: EN_TITLE[m[1]], sub(r"\b([A-Z][a-z]+) St\b\.?", r"\1 Street", s))
    s = sub(r"(?<![A-Za-z.])(?:[A-Z]\.){2,}[A-Z]?(?![A-Za-z])", lambda m: m[0].replace(".", "") + (" " if m[0].endswith(".") else ""), s)

    # Dates and times
    s = sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", lambda m: f"{MONTHS[int(m[2]) - 1]} {en_ordinal(m[3])}, {en_year(m[1])}" if 1 <= int(m[2]) <= 12 and int(m[3]) <= 31 else m[0], s)

    def slashes(x):
        m, d = (x[2], x[1]) if int(x[1]) > 12 else (x[1], x[2])
        return f"{MONTHS[int(m) - 1]} {en_ordinal(d)}, {en_year(x[3])}" if ok_date(d, m) else x[0]

    s = sub(r"\b(\d{1,2})\/(\d{1,2})\/(\d{4})\b", slashes, s)
    month = "|".join(MONTHS)
    s = sub(rf"\b({month})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?![\d:.,]*\d)", lambda m: f"{m[1]} {en_ordinal(m[2])}", s)
    s = sub(rf"\b({month})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?=\d{{4}}\b)", lambda m: f"{m[1]} {en_ordinal(m[2])}, ", s)

    def clock(x):
        h, m, c, p = x.groups()
        if int(h) > 24 or int(m) > 59:
            return x[0]
        minutes = ("" if p else "o'clock") if m == "00" else f"oh {EN_ONES[int(m)]}" if m[0] == "0" else en_integer(m)
        return f"{en_integer(h)} {minutes}{f' and {en_integer(c)} seconds' if c else ''}{p or ''}"

    s = sub(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)(\s?§[ap]m)?", clock, s)

    # Ordinals, decades, money, ranges, fractions
    s = sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: en_ordinal(m[1]), s, "i")
    s = sub(r"(?<![\d.,])'?(\d{2}|1[1-9]\d0|20\d0)'?s\b", lambda m: sub("y$", "ie", en_year(m[1]) if len(m[1]) == 4 else en_integer(m[1])) + "s", s)

    def money(m):
        n, k = m[2], m[3]
        one, cent = {"$": ("dollar", "cent"), "€": ("euro", "cent"), "£": ("pound", "penny")}[m[1]]
        if k:
            return f"{en_number(n)} { {'k': 'thousand', 'm': 'million', 'bn': 'billion'}.get(k.lower(), k)} {one}s"
        a, _, b = n.replace(",", "").partition(".")
        w = f"{en_integer(a)} {one}{'' if int(a) == 1 else 's'}"
        if len(b) == 2 and int(b):
            return f"{w + ' and ' if int(a) else ''}{en_integer(b)} {cent if int(b) == 1 else 'pence' if cent == 'penny' else cent + 's'}"
        return f"{en_number(n)} {one}s" if b and int(b) else w

    s = sub(rf"([$€£])\s?({EN_NUM})(?:\s?(thousand|million|billion|trillion|k|m|bn)\b)?", money, s, "i")
    s = sub(r"\b3\/4\b", " three quarters ", sub(r"\b1\/4\b", " a quarter ", sub(r"\b1\/2\b", " a half ", s)))
    s = sub(r"(?<![\d.])\d+(?:-\d+){2,}(?![\d.,])", lambda m: ", ".join(map(en_digits, m[0].split("-"))), s)
    s = sub(r"(^|[\s(])[-−](?=\d)", r"\1minus ", sub(r"(\d)\s?[-–—]\s?(?=\d)", r"\1 to ", s))

    # Numbers with units, years, the rest
    s = sub(rf"(?<![\d.,])({EN_NUM})\s?({EN_UNITS})(?![\p{{L}}\d])",
            lambda m: f" {en_number(m[1])} {EN_UNIT[m[2].lower()] if m[1] == '1' else en_plural(EN_UNIT[m[2].lower()])} ", s, "i")
    s = sub(r"(?<=\p{L})(?=\d)|(?<=\d)(?=\p{L})", " ", s)
    s = sub(r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?!\d|[.,]\d)", lambda m: f" {en_year(m[0])} ", s)
    s = sub(EN_NUM, lambda m: f" {en_number(m[0])} ", s)

    # Symbols and punctuation; apostrophes stay inside words
    s = sub(r"[&+=@~≈><×÷#%\/]", lambda m: EN_SYMBOL[m[0]], sub(r"[*_]+", " ", s))
    s = sub(r"[;:()[\]{}]", ",", sub(r"…|\.{2,}", ".", sub(r"[-–−]", " ", sub(r"\s[-–—]+\s|—", ", ", s))))
    s = sub(r"[^\p{L}\p{M}\s,.?!§']", " ", sub(r"(?<!\p{L})'|'(?!\p{L})", " ", s))
    s = sub(r"(?<=\p{Ll})(?=\p{Lu})", " ", s)

    # Capitals: letter names, unless it is a word or the whole text is in capitals
    shout = is_shout(text)

    def capital(m):
        w, low = m[0], m[0].lower()
        if shout or not R("^[A-Z]+$").search(w):
            return low
        if w in ("US", "IT"):
            return "§" + low
        return low if low in EN_SMALL or caps.get(w) == "=" or (len(w) > 3 and low in known) else "§" + low

    s = sub(r"(?<![\p{L}§'])\p{Lu}{2,}(?![\p{L}'])", capital, s).lower()
    return tidy(sub(r"(?<![\p{L}§'])[b-hj-z](?![\p{L}'])", r"§\g<0>", s))


# Sounds that only occur in English readings ("ây" is əɪ, so a bare ɪ after ə does not count).
EN_SOUND = R(r"[æɚɑʌʒθðɾɡʊᵻɐd]|(?<!t)ʃ|[iuɔɜ]ː|aɪ|eɪ|ɔɪ|(?<!ə)ɪ")
VI_MARK = R(r"[\u0300\u0301\u0302\u0303\u0306\u0309\u031b\u0323đ]")
WORD = R(r"§[a-z]+|[\p{L}\p{M}]+(?:'\p{L}+)*|[,.?!]")
END = R(r"(?<=[.!?…])(?<!(?<!\p{L})(?:Mrs?|Ms|Dr|Prof|Gen|Capt|Lt|Sgt|St|vs|TP|GS|PGS|TS|Th\.?S|BS|Q|P)\.)\s+|\n+")
SYLLABLE = R(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?[aeiouy]{1,3}(ch|nh|ng|[cmnpt])?$")
LETTERS = "\0abcdefghijklmnopqrstuvwxyz'"


def plain_letters(w):
    return sub(r"\p{M}", "", unicodedata.normalize("NFD", w)).replace("đ", "d")


class G2P:
    """folder: where lexicon.txt.gz and letters.onnx (sounds of words that are in no list) are."""

    def __init__(self, folder):
        words, caps, sounds, *more = gzip.open(Path(folder) / "lexicon.txt.gz", "rt", encoding="utf-8").read().split("\n\n")
        self.words = {w: p for w, *p in (x.split("\t") for x in words.split("\n"))}
        self.caps = dict(x.split("\t") for x in caps.strip().split("\n"))
        self.sounds, self.learned, self.letters = sounds.rstrip(), {}, None
        # Cost of each Vietnamese word, "học sinh" as well as "học"; English words with two readings and the weights that choose.
        self.cost = {w: int(c) for w, c in (x.split("\t") for x in more[0].strip().split("\n"))} if more else {}
        rows = [x.split("\t") for x in more[1].strip().split("\n")] if more[1:] else []
        self.two = {r[0]: (r[1], r[2], int(r[3])) for r in rows if len(r) == 4}
        self.weight = {r[0]: int(r[1]) for r in rows if len(r) == 2}
        if (Path(folder) / "letters.onnx").exists():
            import onnxruntime

            opt = onnxruntime.SessionOptions()
            opt.intra_op_num_threads = 1
            self.letters = onnxruntime.InferenceSession(str(Path(folder) / "letters.onnx"), opt, providers=["CPUExecutionProvider"])

    def sentences(self, text):
        """Text -> sentences; "Dr. Smith" and "TP. Huế" are not split."""
        return [s for s in END.split(text) if R(r"[\p{L}\d]").search(s)]

    def is_english(self, text):
        s = sub(r"(?<=\p{Ll})(?=\p{Lu})", " ", sub("[’‘]", "'", unicodedata.normalize("NFC", text))).lower()
        w = R(r"[\p{L}\p{M}]+(?:'\p{L}+)*").findall(s)
        if sum(bool(VI_MARK.search(unicodedata.normalize("NFD", x))) for x in w) > len(w) / 10:
            return False
        n = 0
        for x in w:
            e = self.words.get(x)
            n += "'" in x or (bool(e[1:]) or bool(EN_SOUND.search(e[0])) if e else len(x) > 2)
        return n > 1 and n >= 0.6 * len(w)

    def _normal(self, s):
        return (normalize_english if self.is_english(s) else normalize)(s, self.caps, self.words)

    def normalize(self, text):
        return " ".join(map(self._normal, self.sentences(text)))

    def entry(self, w):
        """Dictionary entry [sounds, sounds between English words], possessives and learned words included."""
        e = self.words.get(w) or self.learned.get(w)
        if e or not w.endswith("'s"):
            return e
        b = self.entry(w[:-2])
        p = b and b[-1]
        return p and [p + ("ᵻz" if p[-1] in "szʃʒ" else "s" if p[-1] in "ptkfθ" else "z")]

    def learn(self, w, english):
        """Ask the letters model about a word that is in no list. Without a model it is pieced together by guess()."""
        key = w.removesuffix("'s")
        x = plain_letters(key)
        if self.letters is None or self.entry(w) or not R("^[a-z']{2,30}$").search(x) or not (english or R("^[a-z]{4,}$").search(key)):
            return
        best = self.letters.run(None, {"letters": [[LETTERS.index(c) for c in x]]})[0][0].argmax(-1).tolist()
        out = "".join(self.sounds[a - 1] for a, b in zip(best, [0] + best[:-1]) if a and a != b)
        if out:
            self.learned[key] = [out]

    def guess(self, w):
        """A word that is not in the lexicon: the fewest known pieces, longest first; single letters by name."""
        n = len(w)
        best = [None] * n + [(0, [])]
        for i in range(n - 1, -1, -1):
            for j in range(n, i, -1):
                part = w[i:j]
                e = self.words.get(part) if j - i > 1 else None
                if best[j] is None or (j - i > 1 and not e):
                    continue
                cost = best[j][0] + (1 + 1 / (j - i) if e else 2.2)
                if best[i] is None or cost < best[i][0]:
                    p = e[-1] if e else " ".join((self.words.get(x) or [""])[0] for x in LETTER.get(part, "").split(" "))
                    best[i] = (cost, [p, *best[j][1]])
        return " ".join(x for x in best[0][1] if x)

    def reading(self, tok, i):
        """"I read it yesterday": the sounds of a word with two readings, chosen by its neighbours."""
        w = tok[i]
        first, second, score = self.two[w]
        f = []
        for name, j in (("a", i - 1), ("b", i - 2), ("c", i - 3), ("x", i + 1), ("y", i + 2), ("z", i + 3)):
            v = tok[j].lstrip("§") if 0 <= j < len(tok) else "^"
            f.append(name + v)
            if len(v) > 4 and name in "abxy":
                f.append(name + "~" + v[-2:])
        for k in f:
            score += self.weight.get(f"{w}:{k}", 0) + (self.weight.get(k, 0) if w not in ("read", "content") else 0)
        score += sum(self.weight.get(f"{w}:*{v}", 0) for v in set(tok))
        return second if score > 0 else first

    def joined(self, tok):
        """For each token: does it continue the Vietnamese word before it ("học" -> "sinh")? Cheapest split into known words."""
        out, i = [False] * len(tok), 0
        while i < len(tok):
            j = i
            while j < len(tok) and tok[j] not in ",.?!":
                j += 1
            best = [(0, 0)] + [None] * (j - i)
            for e in range(1, j - i + 1):
                for k in range(1, min(4, e) + 1):
                    c = self.cost.get(" ".join(tok[i + e - k : i + e]), 40 if k == 1 else None)
                    if c is not None and (best[e] is None or best[e - k][0] + c < best[e][0]):
                        best[e] = (best[e - k][0] + c, k)
            e = j - i
            while e > 0:
                for k in range(1, best[e][1]):
                    out[i + e - k] = True
                e -= best[e][1]
            i = j + 1
        return out

    def phonemize(self, text):
        """One sentence -> phonemes."""
        english = self.is_english(text)
        tok = WORD.findall(self._normal(text))
        for w in tok:
            self.learn(w, english)
        entry = [self.entry(w) for w in tok]
        join = [False] * len(tok) if english else self.joined(tok)
        compound = [a or b for a, b in zip(join, join[1:] + [False])]  # "máy in": not the English "in"
        # Words spelled alike in both languages ("a", "do", "can") are read as English next to an English word.
        en = [english or w[0] == "§" or "'" in w or bool(EN_SOUND.search(e[0]) or (R("^[a-z]+$").search(w) and not SYLLABLE.search(w)) if e else R("^[a-z]{4,}$").search(w))
              for w, e in zip(tok, entry)]
        for order, step in ((range(len(tok)), 1), (range(len(tok) - 1, -1, -1), -1)):
            for i in order:
                if not en[i] and not compound[i] and entry[i] and entry[i][1:] and 0 <= i - step < len(tok) and en[i - step]:
                    en[i] = True
        out = ""
        for i, (w, e, x) in enumerate(zip(tok, entry, en)):
            if w in ",.?!":
                out += w
                continue
            if w[0] == "§":
                p = " ".join(EN_LETTER[c] for c in w[1:])
            elif x and w in self.two:
                p = self.reading(tok, i)
            else:
                p = (e[-1] if x else e[0]) if e else self.guess(plain_letters(w) if english else w)
            if p:
                out += (" " if out else "") + p
        return out

    def styled(self, text):
        """[(phonemes, is it an English sentence)]. A single word like "Hello!" goes with the English sentence next to it."""
        s = self.sentences(text)
        en = [self.is_english(x) for x in s]
        one = [len(x.split()) == 1 and not VI_MARK.search(unicodedata.normalize("NFD", x)) for x in s]
        en = [e or (o and any(en[max(i - 1, 0) : i + 2])) for i, (e, o) in enumerate(zip(en, one))]
        return [(p, e) for x, e in zip(s, en) if R(r"[^\s,.?!]").search(p := self.phonemize(x))]

    def __call__(self, text):
        return [p for p in map(self.phonemize, self.sentences(text)) if R(r"[^\s,.?!]").search(p)]
