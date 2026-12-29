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
    "tb": "terabyte", "v": "vôn", "cm²": "xen ti mét vuông", "cm2": "xen ti mét vuông", "mm²": "mi li mét vuông", "mm2": "mi li mét vuông", "cm³": "xen ti mét khối", "cm3": "xen ti mét khối", "dm": "đề xi mét", "cm/s": "xen ti mét trên giây", "km/s": "ki lô mét trên giây", "m/phút": "mét trên phút", "mg/ml": "mi li gam trên mi li lít", "mg/l": "mi li gam trên lít", "g/l": "gam trên lít", "mg/kg": "mi li gam trên ki lô gam", "kg/m³": "ki lô gam trên mét khối", "kg/m3": "ki lô gam trên mét khối", "g/cm³": "gam trên xen ti mét khối", "kcal": "ki lô ca lo", "kv": "ki lô vôn", "mmol/l": "mi li mol trên lít", "db": "đề xi ben", "¥": "yên", "₹": "ru pi", "₩": "uôn", "฿": "bạt", "w": "oát", "kw": "ki lô oát", "kwh": "ki lô oát giờ", "hz": "héc", "mhz": "mê ga héc", "ghz": "gi ga héc", "hp": "mã lực", "£": "bảng anh", "mbps": "megabits per second",
}
SYMBOL = {
    "&": " và ", "+": " cộng ", "=": " bằng ", "@": " a còng ", "~": " khoảng ", "≈": " khoảng ", "≥": " lớn hơn hoặc bằng ", "≤": " nhỏ hơn hoặc bằng ", ">": " lớn hơn ",
    "<": " nhỏ hơn ", "×": " nhân ", "÷": " chia ", "²": " bình phương", "#": " thăng ", "%": " phần trăm ", "±": " cộng trừ ",
}
EN_ORD = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}
EN_TITLE = {
    "Mr": "mister", "Mrs": "missus", "Ms": "miss", "Dr": "doctor", "Prof": "professor", "Capt": "captain", "Lt": "lieutenant", "Sgt": "sergeant",
    "St": "saint", "vs": "versus", "Jr": "junior", "Sr": "senior",
}
EN_UNIT = {
    "km/h": "kilometer per hour", "mph": "mile per hour", "km": "kilometer", "cm": "centimeter", "mm": "millimeter", "m": "meter", "kg": "kilogram", "g": "gram",
    "mg": "milligram", "lb": "pound", "lbs": "pound", "ft": "foot", "ml": "milliliter", "l": "liter", "gb": "gigabyte", "mb": "megabyte", "kb": "kilobyte",
    "tb": "terabyte", "hz": "hertz", "mhz": "megahertz", "ghz": "gigahertz", "kw": "kilowatt", "hrs": "hour", "hr": "hour", "min": "minute", "sec": "second",
    "nm": "nanometer", "µm": "micrometer", "μm": "micrometer", "kpa": "kilopascal", "mpa": "megapascal", "hpa": "hectopascal", "kv": "kilovolt", "mv": "millivolt", "ma": "milliamp", "gw": "gigawatt", "cal": "calorie", "kcal": "kilocalorie", "mmol/l": "millimole per liter", "ppm": "part per million", "g/cm³": "gram per cubic centimeter", "g/cm3": "gram per cubic centimeter", "kg/m³": "kilogram per cubic meter", "kg/m3": "kilogram per cubic meter", "mg/l": "milligram per liter", "m/s²": "meter per second squared", "cm³": "cubic centimeter", "cm3": "cubic centimeter", "cm2": "square centimeter", "mg/kg": "milligram per kilogram", "l/min": "liter per minute", 
    "h": "hour", "ms": "millisecond", "kwh": "kilowatt hour", "wh": "watt hour", "mah": "milliamp hour", "w": "watt", "mw": "megawatt", "v": "volt", "db": "decibel", "ha": "hectare",
    "oz": "ounce", "yd": "yard", "mi": "mile", "tsp": "teaspoon", "tbsp": "tablespoon", "hp": "horsepower", "rpm": "revolution per minute", "fps": "frame per second", "mbps": "megabit per second",
    "gbps": "gigabit per second", "m²": "square meter", "m2": "square meter", "km²": "square kilometer", "km2": "square kilometer", "cm²": "square centimeter", "sq ft": "square foot",
    "m³": "cubic meter", "m3": "cubic meter", "m/s": "meter per second",
    "°c": "degree celsius", "°f": "degree fahrenheit", "°": "degree", "%": "percent",
}
EN_SYMBOL = {
    "&": " and ", "+": " plus ", "=": " equals ", "@": " at ", "~": " about ", "≈": " about ", ">": " greater than ", "<": " less than ", "×": " times ",
    "÷": " divided by ", "#": " number ", "%": " percent ", "/": " slash ", "±": " plus or minus ",
    "≥": " greater than or equal to ", "≤": " less than or equal to ", "²": " squared ", "³": " cubed ",
}
# Written short forms: the second group only when the sentence goes on ("max. 5", not "I met Max.")
EN_SHORT = {"rm": "room", "approx": "approximately", "dept": "department", "ave": "avenue", "blvd": "boulevard", "rd": "road", "ln": "lane", "govt": "government"}
EN_SHORT_MID = {
    "max": "maximum", "min": "minimum", "est": "estimated", "ref": "reference", "vol": "volume", "tel": "telephone", "ext": "extension", "fig": "figure", "incl": "including",
    "avg": "average", "qty": "quantity", "misc": "miscellaneous", "etc": "et cetera", "vs": "versus", "fl": "floor", "inc": "incorporated", "ltd": "limited", "corp": "corporation",
}
EN_NAME = {"Mt": "Mount", "Ft": "Fort", "Rev": "Reverend", "Gov": "Governor", "Sen": "Senator", "Gen": "General", "Pres": "President"}
EN_WEEK = {"Sat": "Saturday", "Sun": "Sunday"}
EN_DAY = {"Mon": "Monday", "Tue": "Tuesday", "Tues": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday", "Thur": "Thursday", "Thurs": "Thursday", "Fri": "Friday"}
EN_FRACTION = {"½": "a half", "⅓": "one third", "⅔": "two thirds", "¼": "a quarter", "¾": "three quarters", "⅛": "one eighth", "1/2": "a half", "1/3": "one third",
               "2/3": "two thirds", "1/4": "a quarter", "3/4": "three quarters"}
VI_FRACTION = {"½": "một phần hai", "⅓": "một phần ba", "⅔": "hai phần ba", "¼": "một phần tư", "¾": "ba phần tư", "⅛": "một phần tám", "1/2": "một phần hai",
               "1/3": "một phần ba", "2/3": "hai phần ba", "1/4": "một phần tư", "3/4": "ba phần tư"}
EN_FILE = {
    "pdf": "§pdf", "png": "§png", "jpg": "jay peg", "jpeg": "jay peg", "gif": "gif", "zip": "zip", "txt": "text", "csv": "§csv", "docx": "dock §x", "doc": "dock", "xlsx": "§xlsx",
    "xls": "§xls", "pptx": "§pptx", "exe": "§exe", "mp3": "§mp three", "mp4": "§mp four", "wav": "wave", "html": "§html", "json": "jason", "xml": "§xml", "js": "§js", "py": "§py",
    "conf": "conf", "md": "§md",
}
FILE = rf"([\w@\/-]*\w)\.({'|'.join(sorted(EN_FILE, key=len, reverse=True))})(?![\w\/])"
VI_ROMAN = "[Tt]hế kỷ|[Tt]hế kỉ|[Cc]hương|[Pp]hần|[Tt]ập|[Kk]hóa|[Hh]ạng|[Cc]ấp|[Qq]uý|[Kk]ỳ|[Kk]ì|[Ll]ần|[Vv]ua|[Đđ]ời|[Ll]oại|[Đđ]iều|[Kk]hoản|[Đđ]oạn|[Pp]hụ lục|[Tt]hứ|[Mm]ục"
KINGS = "King|Queen|Pope|Henry|Elizabeth|Louis|Charles|George|Edward|James|William|Richard|Philip|Napoleon|John|Paul|Benedict|Pius|Catherine|Francis|Leo|Frederick|Nicholas|Peter"
# A lone word with numbers ("Confirmed: 14:30") that Vietnamese writers do not use this way
EN_ALONE = set("due paid noted ready balance score gate open yes room arrives departs departure arrival".split())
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
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
IS_ROMAN = r"(?=[IVXLCDM])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
# Chemical formulas: "CO₂", "H2SO4"
FORMULA = r"(?<![\w§-])(?=[A-Za-z]*\d)(?:(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ca|Fe|Cu|Zn|Br|Ag|Au|Hg|Pb|Mn|Cr|Ni|Ti|Ba|Sn|H|B|C|N|O|F|P|S|K|I)\d{0,2}){2,}(?![\w-])"
# Plain replacements, the same list in web/g2p.js; $1 is the first group
VI_RULES = [
    (r"(?<!\p{L})([Qq]uý) ([IVX]+|\d)\/((?:19|20)\d\d)(?!\d)", "$1 $2 năm $3"),
    (r"(\d)\s?o\s?C(?!\p{L})", "$1°C"),
    (r"\bNa\s?Cl\b", "nờ a xê lờ"),
    (r"(\d+)\/((?:19|20)\d\d)\/(?=\p{Lu}{2})", "$1, $2, "),
    (r"NĐ-CP(?!\p{L})", "nghị định chính phủ"),
    (r"QĐ-T\s?Tg(?!\p{L})", "quyết định thủ tướng"),
    (r"TT-(?=\p{Lu}{2})", "thông tư "),
    (r"NQ-(?=\p{Lu}{2})", "nghị quyết "),
    (r"(?<!\p{L})([Nn]gày) (\d{1,2})\s?[-–]\s?(?=\d{1,2}\/\d{1,2}(?!\d))", "$1 $2 đến "),
    (r"(?<![\d\/.,])(3[01]|[12]\d|0?[1-9])\/(1[0-2]|0?[1-9])\s?[-–]\s?(3[01]|[12]\d|0?[1-9])\/(1[0-2]|0?[1-9])(?![\d\/]|[.,]\d)", "$1 tháng $2 đến $3 tháng $4"),
    (r"(?<!\p{L})([Qq]uốc khánh|[Dd]ịp|[Đđ]ường|[Nn]ghỉ lễ|[Nn]ghỉ|[Kk]ỷ niệm|[Hh]ôm) (3[01]|[12]\d|0?[1-9])\/(1[0-2]|0?[1-9])(?![\d\/]|[.,]\d)", "$1 $2 tháng $3"),
    (r"-NQ\/(?=\p{Lu}{2})", " nghị quyết "),
    (r"(?<!\p{L})([Pp]hút (?:thứ )?\d+(?:\+\d+)?)'", "$1"),
    (r"(?<!\p{L})([Kk]ết thúc|[Dd]ẫn(?: trước)?)\s+(\d)\s?[-–]\s?(\d)(?!\d)", "$1 $2 $3"),
    (r"(?<![\w-])(\d\d)\s?-?([A-Z]{1,2}\d?)-(\d)(\d)(\d)\.(\d)(\d)(?!\d)", "$1 $2, $3 $4 $5 $6 $7"),
    (r"(?<!\p{L})([Tt]hứ) 1(?![\d\/.,:]*\d)", "$1 nhất"),
    (r"(?<!\p{L})([Tt]hứ) 4(?![\d\/.,:]*\d)", "$1 tư"),
    (r"(?<!\p{L})([Tt]háng \d{1,2}) ((?:19|20)\d\d)(?!\d)", "$1 năm $2"),
    (r"(\d)tr(\d)(?![\p{L}\d])", "$1 triệu $2 trăm nghìn"),
    (r"(\d)tr(\d{3})(?![\p{L}\d])", "$1 triệu $2 nghìn"),
    (r"(nghìn|triệu|tỷ) (?:VND|VNĐ|vnd|vnđ)(?!\p{L})", "$1 đồng"),
    (r"(?<![\d.,:])0(\d)(?=\s?h(?![\p{L}\d]))", "$1"),
    (r"(\d:\d\d):00(?!\d)", "$1"),
    (r"(?<![\d.,])0?(\d{1,2})p0?(\d{1,2})s(?![\p{L}\d])", "$1 phút $2 giây"),
    (r"(?<!'[^']*)(\d)'(?![\d\p{L}'])", "$1 phút"),
    (r"(\d)\s?oC(?!\p{L})", "$1°C"),
    (r"(\d)\s?°\s?K(?!\p{L})", "$1 độ ca"),
    (r"(\d[\d.,]*)\s?(\$|€|đ|₫|k|K|tr|[MGk]?[hH]z|cm|mm|kg|g|km|l|ml|m|°C|USD|VNĐ|VND)\s?[-–]\s?(?=\d[\d.,]*\s?\2(?![\p{L}\d]))", "$1$2 đến "),
    (r"(\d|\d\s?[cmk]?m)\s?[x×]\s?(?=\d)", "$1 nhân "),
    (r"\(\+(\d{1,3})\)\s?", "+$1 "),
    (r"(?<!\p{L})([Gg]ọi) (1)(1)([1-9])(?![\d.,]*\d|\s\d)", "$1 1 1 $4"),
    (r"#(?=\p{L})", "hashtag "),
    (r"√\s?", "căn bậc hai của "),
    (r"π", " pi "),
    (r"≠", " khác "),
    (r"∞", " vô cực "),
]
EN_RULES = [
    (r"(\d\.\d+)\s?s\b", "$1 seconds"),
    (r"#(?=[A-Z]{2,}(?![A-Z\d-]))", "hashtag "),
    (r"#(?=[A-Za-z][a-z]|\d+[A-Z][a-z])", "hashtag "),
    (r"\bSARS-?\s?Co\s?V-?(?=\d)", "sars cov "),
    (r"\b([A-Z])\.(\d+)\.(\d+)\.(\d+)\b", "$1 $2 point $3 point $4"),
    (r"\b([A-Z]{2,})-(?=\d+\.\d)", "$1 "),
    (r"°\s?N(?![A-Za-z])", "° north"),
    (r"°\s?S(?![A-Za-z])", "° south"),
    (r"°\s?E(?![A-Za-z])", "° east"),
    (r"°\s?W(?![A-Za-z])", "° west"),
    (r"\bv(?=\d+\.\d)", "version "),
    (r"¥\s?(\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|billion|trillion))?)", "$1 yen"),
    (r"₹\s?(\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|billion|trillion))?)", "$1 rupees"),
    (r"₩\s?(\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|billion|trillion))?)", "$1 won"),
    (r"₫\s?(\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|billion|trillion))?)", "$1 dong"),
    (r"√\s?", "square root of "),
    (r"π", " pi "),
    (r"[Δ∆]\s?", "delta "),
    (r"≠", " is not equal to "),
    (r"∞", " infinity "),
    (r"A♯", "§a sharp"),
    (r"A♭", "§a flat"),
    (r"♯", " sharp "),
    (r"♭", " flat "),
    (r"\b(\d{4})\/(\d{2})\/(\d{2})\b", "$1-$2-$3"),
    (r"(?<![\d-])(\d{1,2})-(\d{1,2})-((?:1[6-9]|20)\d\d)(?![\d-])", "$1/$2/$3"),
    (r"(?<![\d\/])(\d{1,2}\/\d{1,2})\/([0-3]\d)(?![\d\/])", "$1/20$2"),
    (r"(?<![\d\/])(\d{1,2}\/\d{1,2})\/([4-9]\d)(?![\d\/])", "$1/19$2"),
    (r"\b12:00 noon\b", "12 noon"),
    (r"(\d:\d\d):00(?!\d)", "$1"),
    (r"(\d\.\d+):(\d+)", "$1 to $2"),
    (r"\b([Dd]ial|[Cc]all|[Tt]ext) (9)(1)(1)(?!\d)", "$1 nine one one"),
    (r"\b([Dd]ial|[Cc]all) 112(?!\d)", "$1 one one two"),
    (r"\b([Dd]ial|[Cc]all) 999(?!\d)", "$1 nine nine nine"),
    (r"& Co\b\.?", "and Company"),
    (r"\bApt\b\.?(?=\s?#?\d)", "Apartment"),
    (r"\bBldg\b\.?(?=\s?#?\d)", "Building"),
    (r"\bRm\b\.?(?=\s?#?\d)", "Room"),
    (r"\bSte\b\.?(?=\s?#?\d)", "Suite"),
    (r"(\d)\s?×\s?(\d[\d,.]*\d|\d)(?= (?:is|equals|gives|makes)\b)", "$1 times $2"),
    (r"\bNa\s?Cl\b", "§nacl"),
    (r"\bHCl\b", "§hcl"),
    (r"\bNa\s?OH\b", "§naoh"),
]



def apply(rules, s):
    for p, to in rules:
        s = R(p).sub(regex.sub(r"\$(\d)", r"\\g<\1>", to), s)
    return s


def low_digits(s):
    """H₂O -> H2O; a written § would be taken for our own mark."""
    return regex.sub("[₀-₉]", lambda m: str(ord(m[0]) - 0x2080), s)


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


def vietnamese_forms(s):
    """Fractions, codes, phone numbers, versions, scores, Roman numbers -> forms the rules below read well."""
    s = apply(VI_RULES, s)
    s = sub(r"(đ|₫|k|K|\$|€|VND|VNĐ|đồng|nghìn|ngàn|triệu|tr|USD)\/(kg|g|h|giờ|km|m²|m2|lít|l|người|tháng|ngày|năm|tuần|đêm|cái|chiếc|hộp|ly|suất|lượt|buổi|khóa|tiếng|phút|gói|chai|con|cuốn|vé|phần|bộ|đôi|căn|phòng)(?!\p{L})", lambda m: f"{m[1]} một {UNIT.get(m[2], m[2])}", s)
    s = sub(rf"(?<!\p{{L}})({VI_ROMAN})\s+({IS_ROMAN})(?![\p{{L}}\d])", lambda m: m[0] if m[2] in ("L", "C", "D", "M") else f"{m[1]} {integer(str(roman(m[2])))}", s)
    s = sub(rf"(?<!\p{{L}})({VI_ROMAN})\s+(?!(?:vi|xi)(?!\p{{L}}))([ivx]{{2,}})(?![\p{{L}}\d])", lambda m: f"{m[1]} {integer(str(roman(m[2].upper())))}", s)
    s = sub(r"(?<!\p{L})([Nn]ăm) (M[MDCLXVI]*)(?![\p{L}\d])", lambda m: f"{m[1]} {integer(str(roman(m[2])))}" if len(m[2]) > 1 else m[0], s)
    part = lambda a, b: f"{number(a)} phần {'tư' if b == '4' else integer(b)}"
    s = sub(r"(?<![\d\/.,]|\d )([1-9])\/([2-9]|10)\s?(kg|g|m|l|cm|km|lít|tấn|cốc|chén|muỗng|thìa|gói|quả|trái|ổ|ly|giờ|tiếng|số|dân số|diện tích|chặng|quãng)(?!\p{L})",
            lambda m: f"{part(m[1], m[2])} {UNIT.get(m[3], m[3])}" if int(m[1]) < int(m[2]) else m[0], s)
    s = sub(r"(?<![\d\/.,])(\d+) ([1-9])\/([2-9])(?![\d\/])", lambda m: f"{m[1]} và {part(m[2], m[3])}" if int(m[2]) < int(m[3]) else m[0], s)
    s = sub(r"(?<!\p{L})([Nn]gày|[Mm]ùng) (\d{1,2})-(\d{1,2})(?![\d\/-])", lambda m: f"{m[1]} {integer(m[2])} tháng {integer(m[3])}" if int(m[2]) > int(m[3]) and ok_date(m[2], m[3]) else m[0], s)
    s = sub(r"(?<![\d.,+-])0\d+(?:[.-]\d+)+(?![.,-]?\d)", lambda m: ", ".join(map(digits, regex.split("[.-]", m[0]))) if len(regex.sub("[.-]", "", m[0])) > 7 and not R(r"^\d\d[.-]\d\d[.-]\d{4}$").search(m[0]) else m[0], s)
    s = sub(r"(?<!\p{L})((?:OTP|PIN|[Mm]ã(?: \p{L}+)?|[Mm]ật khẩu|STK|[Tt]ài khoản|CCCD|CMND)(?: số)?(?: của (?:bạn|anh|chị|em|mình|tôi|quý khách))?(?: là|:)? ?)(\d{4,})(?![.,-]?\d)", lambda m: m[1] + digits(m[2]), s)
    s = sub(r"(\d)\s?½", r"\1 rưỡi", s)
    s = sub(r"(\d+)?\s?([½⅓⅔¼¾⅛])", lambda m: f"{m[1]} và {VI_FRACTION[m[2]]}" if m[1] else " " + VI_FRACTION[m[2]], s)
    s = sub(r"(?<!\p{L})([Kk]hoảng|[Gg]ần|[Hh]ơn|[Cc]hiếm|[Bb]ằng|[Cc]òn|[Đđ]ược|[Mm]ất|[Gg]iảm|[Tt]ăng|[Hh]ết|[Tt]hêm|[Cc]hỉ|[Dd]ùng)\s+([1-9])\/([2-8])(?![\d\/])",
            lambda m: f"{m[1]} {part(m[2], m[3])}" if int(m[2]) < int(m[3]) else m[0], s)
    s = sub(r"\b([2-6])G\b", r"\1 gờ", s)
    s = sub(r"(?<!\d)(\d{1,2}(?::\d\d|\s?h(?:\d\d)?))\s?[-–—]\s?(?=\d{1,2}(?::\d\d|\s?h))", r"\1 đến ", s)
    s = sub(r"(?<![\d:.])(\d+):(\d)(?![\d:])", r"\1 \2", s)
    s = sub(r"(?<!\p{L})([Tt][ỉỷ] số(?: là)?|[Tt]hắng|[Tt]hua|[Hh]òa)\s+(\d{1,2})\s?[-–]\s?(?=\d{1,2}(?!\d))", r"\1 \2 ", s)

    # Codes: "INV-2026-144", "TK-30977"; but "A1-A5" is a range
    s = sub(r"\b([A-Z])(\d+)\s?[-–]\s?\1(\d+)\b", r"\1\2 đến \1\3", s)

    def code(m):
        return " ".join(x if not x[0].isdigit() or R(r"^(?:19|20)\d\d$|^[1-9]\d?$|^[1-9]\d*00$").search(x) else digits(x) for x in R(r"[A-Z]+|\d+").findall(m[0]))

    s = sub(r"(?<![\p{L}\w§-])(?=[A-Z\d-]*[A-Z])(?=[A-Z\d-]*\d)[A-Z\d]+(?:-[A-Z\d]+)+(?![\p{L}\w-]|[.,]\d)", code, s)

    # Versions, "#4471", phone numbers in groups
    s = sub(r"(?<![\d.,])\d+(?:\.\d+){2,}(?![\d,]*\d)", lambda m: m[0] if R(r"^\d{1,3}(?:\.\d{3})+$|^\d{1,2}\.\d{1,2}\.\d{4}$").search(m[0])
            else " " + " chấm ".join(digits(x) if len(x) > 2 or x[0] == "0" else x for x in m[0].split(".")), s)
    s = sub(r"#(\d+(?:-\d+)*)(?!\d)", lambda m: "số " + ", ".join(digits(x) if len(x) > 3 or x[0] == "0" or "-" in m[1] else x for x in m[1].split("-")), s)

    def groups(m):
        g = m[0].lstrip("+").split(" ")
        if sum(map(len, g)) < 8 or m[0][0] not in "0+":
            return m[0]
        return ("cộng " if m[0][0] == "+" else "") + ", ".join(map(digits, g))

    s = sub(r"(?<![\d.,$€£:\/-])\+?\d+(?: \d+)+(?![.,:\/-]?\d|\s?%)", groups, s)
    return sub(rf"\b({KINGS}|[Cc]hiến|[Gg]iai đoạn|[Vv]ùng|[Nn]hóm|[Mm]ục) ([IVX]+)(?![\p{{L}}\d])", lambda m: f"{m[1]} {integer(str(roman(m[2])))}", s)


def normalize(text, caps, known):
    """Written Vietnamese -> words and , . ? ! only. "§usd" marks English letter names."""
    s = sub(r"https?:\/\/", "", low_digits(clean(text)).replace("§", " mục "), "i")
    s = sub(r"(?<=\d)\s?mA(?!\p{L})", " mi li am pe", sub(r"(?<=\d)\s?mV(?!\p{L})", " mi li vôn", s))
    s = sub(FILE, lambda m: sub(r"[_-]", " ", m[1]).replace("@", " a còng ").replace("/", " trên ") + " chấm " + ("§jpg" if m[2][0] in "jJ" and m[2][-1] in "gG" else EN_FILE[m[2].lower()]), s, "i")
    s = sub(r"(?<=\d)\s?mAh\b", " mi li am pe giờ", s)
    s = sub(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+", lambda m: sub(r"[_+-]", " ", m[0].replace("@", " a còng ", 1).replace(".", " chấm ")), s)
    s = sub(r"\b(?:[a-z0-9-]+\.)+(?:com|vn|org|net|io|edu|gov|co)\b(\/[\w\/.-]*)?",
            lambda m: sub(r"\/$", "", m[0]).replace(".", " chấm ").replace("/", " trên ").replace("-", " "), s, "i")
    s = sub(FORMULA, lambda m: " ".join(LETTER[x.lower()] if x.isalpha() else x for x in R(r"[A-Za-z]|\d+").findall(m[0])), s)
    for p, to in ABBR:
        s = p.sub(to, s)
    # Our own name: spelled in Vietnamese syllables, because the English ones run together
    s = sub(r"\bviet\s?tiny(?:([\s-]?tts)\b|\b)", lambda m: "việt tai ni, ti ti ét" if m[1] else "việt tai ni", s, "i")
    # Letters that run together when read in English: a short pause before the "TTS" of a name, and Vietnamese syllables
    s = sub(r"(?<=\p{L})-tts\b", ", TTS", s, "i")
    s = sub(r"(?<=[^\s.!?:]\s+)(\p{Lu}\p{L}*\p{Ll}) TTS\b", lambda m: m[1] + ", TTS", s)
    s = sub(r"\b(?:LAN|NLP|OEM|UI)\b", lambda m: SPELL[m[0]], s)
    s = sub(r"\bVN-?(?=\d)", "§vn ", s)  # flight VN-215, not the country
    s = vietnamese_forms(s)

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
    s = sub(r"(?<![\d.,])\d+(?:-\d+){2,}(?![.,]?\d)", lambda m: ", ".join(map(digits, m[0].split("-"))), s)

    # Money before the number, ranges, minus, metres written 1m75
    s = sub(rf"([$€£])\s?({NUM})(\s?(?:nghìn|ngàn|triệu|tỷ|tỉ))?",
            lambda m: f"{m[2]}{m[3]} {'đô la' if m[1] == '$' else 'euro' if m[1] == '€' else 'bảng anh'}" if m[3] else f"{m[2]} {m[1]}", s)
    s = sub(r"\b(\d)m(\d{1,2})\b(?!\s?[²2])", lambda m: m[0] if m[2] in "23" else f"{DIGIT[int(m[1])]} mét {DIGIT[int(m[2])] if len(m[2]) == 1 else integer(m[2])}", s)
    s = sub(r"(?<![\d.])(\d{4})[ -](\d{4})(?!\.?\d)", lambda m: f"{digits(m[1])} {digits(m[2])}" if m[1] in ("1800", "1900") and not 1899 < int(m[2]) < 2101 else m[0], s)
    s = sub(r"(?<![\d.])(0\d{2,3})[ .-](\d{3})[ .-](\d{3,4})(?!\.?\d)", lambda m: ", ".join(map(digits, m.groups())), s)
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
    s = sub(r"[&+=@~≈≥≤><×÷²#%±]", lambda m: SYMBOL.get(m[0], "undefined"), sub(r"\*+|_+", " ", s)).replace("/", " trên ")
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
EN_SMALL = set("in on at to of is it be we he me my by do go if no or so up us an as am the and not you all new now for but are was has had can get out see who why how yes oh ok pin".split())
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
    if sp and not b.startswith("per ") and a != "degree":
        return w + "s"
    return w if w.endswith(("hertz", "percent", "horsepower")) else a + "s" + sp + b


def en_number(s):
    a, _, b = s.replace(",", "").partition(".")
    i = en_digits(a) if (len(a) > 1 and a[0] == "0") or (len(a) > 6 and s == a) else en_integer(a)
    return f"{i} point {en_digits(b)}" if b else i


def either(d):
    """Regular expression for the keys of d, first letter small or capital."""
    return "|".join(f"[{k[0].upper()}{k[0]}]{k[1:]}" for k in sorted(d, key=len, reverse=True))


def expand_short(s):
    """"Room no. 7", "approx. 20", "Mt. Everest": written out before the text is cut into sentences at the full stops."""
    go = r"(?=\s+[\p{Ll}\d])"
    s = sub(r"\b[Rr]ef\.\s?no\b\.?", "reference number", s)
    s = sub(r"\b([Nn])o(s?)\.\s?(?=\d)", r"\1umber\2 ", s)
    s = sub(r"\bi\.e\.,?", "that is,", sub(r"\be\.g\.,?", "for example,", s, "i"), "i")
    s = sub(r"(\d\s?)([ap])\.m\.(?=\s+(?:[\p{Ll}\d]|[A-Z]{2,4}\b|(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day))", r"\1\2m", s)
    s = sub(r"(\d\s?)in\." + go, r"\1inches", s)
    s = sub(r"(\d\s?)(min|sec|hrs?|ft|lbs?|oz|yd)\." + go, r"\1\2", s)
    s = sub(r"\b[Ee]st\.\s(?=\d{4}\b)", "established ", s)
    s = sub(rf"\b({either(EN_SHORT)})\.{go}", lambda m: EN_SHORT[m[1].lower()], s)
    s = sub(rf"\b({either(EN_SHORT_MID)})\.{go}", lambda m: EN_SHORT_MID[m[1].lower()], s)
    s = sub(rf"\b({'|'.join(EN_NAME)})\.\s+(?=[A-Z][a-z])", lambda m: EN_NAME[m[1]] + " ", s)
    days = {**EN_DAY, **EN_WEEK}
    s = sub(rf"\b({'|'.join(days)})\.?\s?[-–]\s?({'|'.join(days)})\b\.?", lambda m: f"{days[m[1]]} to {days[m[2]]}", s)
    s = sub(rf"\b({'|'.join(EN_DAY)})\.(\s+[\p{{Ll}}\d]|,|\s*$)", lambda m: EN_DAY[m[1]] + (m[2] if m[2].strip() else "."), s)
    s = sub(r"\b([A-Z][a-z]+) v\.\s+(?=[A-Z])", r"\1 versus ", s)
    s = sub(r"\b(Jan|Feb|Aug|Sept?|Oct|Nov|Dec)\.(?=\s*$|,)|(?<=\d(?:st|nd|rd|th)? )(Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\b\.?(?=\s\d{4}|[.,]|\s*$)",
            lambda m: next(x for x in MONTHS if x.startswith((m[1] or m[2])[:3])) + ("." if m[0][-1] == "." else ""), s)
    s = sub(r"\b(Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\b\.?\s+(?=\d)", lambda m: next(x for x in MONTHS if x.startswith(m[1][:3])) + " ", s)
    s = sub(r"\b(?!(?:The|At|In|On|To|From|Of|And|Near|Visit|By|For|With|Like)\b)([A-Z][a-z]+) (St|Dr)\.(?=\s+[A-Z]|\s*$)",
            lambda m: f"{m[1]} {'Street' if m[2] == 'St' else 'Drive'}." if m[2] == "St" or not m.string[m.end():].strip() else m[0], s)
    return sub(rf"(?<![A-Za-z.])((?:[A-Z]\.){{2,}}){go}", lambda m: m[1].replace(".", ""), s)


def en_fraction(x, a, b, of=False):
    if x in EN_FRACTION:
        return EN_FRACTION[x]
    if 0 < int(a) < int(b) == 10 and not of:
        return f"{a} out of 10"
    if a == b and len(a) == 1:
        return f"{a} {b}" if a == "4" else f"{a} out of {b}"
    return f"{en_integer(a)} {en_ordinal(b)}{'' if int(a) == 1 else 's'}" if 0 < int(a) < int(b) and (int(b) < 11 or b in ("12", "16", "20", "32", "64")) and b[0] != "0" else x


def english_forms(s, caps, known):
    """Dates without a year, codes, phone numbers, fractions, sizes, Roman numbers -> forms the rules below read well."""
    s = apply(EN_RULES, s)
    s = sub(FORMULA, lambda m: " ".join("§" + x.lower() if x.isalpha() else x for x in R(r"[A-Za-z]+|\d+").findall(m[0])), s)
    month = "|".join(MONTHS)
    s = sub(rf"(?<![\d:.,$€£/-])([1-9]|[12]\d|3[01]) ({month})\b", lambda m: f"{en_ordinal(m[1])} {m[2]}", s)
    s = sub(r"\b(M[MDCLXVI]{3,})\b", lambda m: en_year(str(roman(m[1]))) if R(f"^{IS_ROMAN}$").search(m[1]) and 1500 <= roman(m[1]) < 2100 else m[0], s)
    s = sub(r"(?<!\p{L})([IVX]+)(?= (?:century|centuries|dynasty)\b)", lambda m: en_ordinal(str(roman(m[1]))), s)
    s = sub(r"(?<![\p{L}-])(?=[IVX]{3})(X{0,3}(?:IX|IV|V?I{0,3}))(?![\p{L}\d'-])", lambda m: m[1] if s[: m.start()].split(" ")[-2:-1] and R(rf"^(?:[A-Z][a-z]+)$").search(s[: m.start()].split(" ")[-2]) else en_integer(str(roman(m[1]))), s)
    s = sub(r"\bUS\$", "$", sub(r"\b([A-Z])\/([A-Z])\b", lambda m: "§" + (m[1] + m[2]).lower(), s))
    s = sub(r"\bCtrl\b", "control", sub(r"\bDel\b", "delete", s)) if "Ctrl" in s else s
    s = sub(r"(\d)'(\d{1,2})\"", r"\1 foot \2", s)
    s = sub(r"(§[ap]m\s+)(ET|PT|CT|MT)\b", lambda m: m[1] + "§" + m[2].lower(), s)
    s = sub(r"(?<![\d.])(\d{1,2})\.([0-5]\d)(?=\s?§[ap]m)", r"\1:\2", s)
    s = sub(r"(^|[\s(])[-−](?=[$€£])", r"\1minus ", s)
    s = sub(r"([$€£])(\d+)\s?[-–]\s?[$€£]?(?=\d)", r"\2 to \1", s)
    # Versions: "6.5.0-14"
    s = sub(r"(?<![\d.,])(\d+(?:\.\d+){2,})(-\d+)?(?![.,-]?\d)", lambda m: m[0] if R(r"^(?:\d{1,2}\.\d{1,2}\.(?:19|20)\d\d|\d{3}\.\d{3}\.\d{4})$").search(m[0])
            else " " + " point ".join(en_digits(x) if len(x) > 2 or x[0] == "0" else en_integer(x) for x in m[1].split(".")) + (" dash " + en_number(m[2][1:]) if m[2] else ""), s)
    s = sub(r"(?<![\d\/])(\d+\.\d)\/(\d{1,2})(?![\d\/])", r"\1 out of \2", s)
    s = sub(r"\b(\d+)\s?¢", lambda m: f"{m[1]} cent{'' if m[1] == '1' else 's'}", s)

    # Fractions and dates such as "due 31/12"
    s = sub(r"(\d+)?\s?([½⅓⅔¼¾⅛])", lambda m: f"{m[1]} and {EN_FRACTION[m[2]]}" if m[1] else " " + EN_FRACTION[m[2]], s)
    s = sub(r"(?<![\d/.,])(\d+) (1\/2|1\/3|2\/3|1\/4|3\/4)(?![\d/])", lambda m: f"{m[1]} and {EN_FRACTION[m[2]]}", s)
    s = sub(r"(?<![\d/.,])(\d)\/(\d{1,2})(?= of\b)", lambda m: en_fraction(*m.group(0, 1, 2), True), s)
    s = sub(r"(?<![\d\/.,])(\d+) ([1-9]\d?)\/([2-9]|16)(?![\d\/])", lambda m: f"{m[1]} and {en_fraction(m[2] + '/' + m[3], m[2], m[3])}" if int(m[2]) < int(m[3]) else m[0], s)

    def day_month(m):
        x, cue, a, b = m[0], m[1] or "", m[2], m[3]
        f = f"{a}/{b}"
        if f in EN_FRACTION and not cue.lower().startswith("on"):
            return cue + EN_FRACTION[f]
        if f in ("24/7", "9/11", "50/50"):
            return f"{cue}{a} {b}"
        if cue or len(b) == 2 and (int(a) > 12 or a[0] == "0" or b[0] == "0"):
            d, mo = (a, b) if int(a) > 12 else (b, a)
            if ok_date(d, mo):
                return f"{cue}{MONTHS[int(mo) - 1]} {en_ordinal(d)}"
        return cue + en_fraction(f, a, b)

    s = sub(r"(\b(?:[Oo]n|[Uu]ntil|[Ff]rom|[Dd]ue|[Aa]rriving|[Dd]ated?:?|[Ss]ince|[Ee]xpires?|[Ee]nds?|[Bb]efore|[Aa]fter|[Dd]elivered|[Ss]hipped:?|[A-Z][a-z]+day,?)\s)?(?<![\d\/.,])(\d{1,2})\/(\d{1,2})(?![\d\/]|\.\d)", day_month, s)
    s = sub(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.((?:19|20)\d\d)(?!\.?\d)", lambda m: f"{MONTHS[int(m[2]) - 1]} {en_ordinal(m[1])}, {m[3]}" if ok_date(m[1], m[2]) else m[0], s)

    # Times: "14:00-16:00", "9 am - 5 pm", "2h 15"; ratios: "16:9"
    s = sub(r"(\d:\d\d|§[ap]m)\s*[-–—]\s*(?=\d)", r"\1 to ", s)
    s = sub(r"(?<![\d.,])(\d{1,2})\s?h\s?(\d{1,2})(?:\s?m(?:in)?)?\b", lambda m: f"{m[1]} hour{'' if m[1] == '1' else 's'} {m[2]} minutes", s)
    s = sub(r"(?<![\d:.])(\d+):(\d{1,3}(?:,\d{3})+|\d(?![\d:]))", r"\1 to \2", s)

    # Codes: "HP-V2-114", "INV-2026-144"
    def code(m):
        out = []
        for x in R(r"[A-Z]+|\d+").findall(m[0]):
            if x[0].isdigit():
                year = R(r"^(?:19|20)[1-9]\d$").search(x)
                out.append(en_year(x) if year else en_digits(x) if x[0] == "0" or (len(x) > 2 and not x.endswith("00")) else en_integer(x))
            else:
                out.append(x.lower() if len(x) > 2 and (caps.get(x) == "=" or (len(x) > 3 and x.lower() in known)) else "§" + x.lower())
        return " ".join(out)

    s = sub(r"\b([A-Z])(\d+)\s?[-–]\s?\1(\d+)\b", r"\1\2 to \1\3", s)
    s = sub(r"(?<![\w§-])(?=[A-Z\d-]*[A-Z])(?=[A-Z\d-]*\d)[A-Z\d]+(?:-[A-Z\d]+)+(?![\w-])", code, s)
    s = sub(r"\b(?=[A-Z\d]*\d)(?=[A-Z\d]*[A-Z])[A-Z\d]{8,}\b|(?<=\b[Ff]light )[A-Z\d]{2}\d{2,4}\b", code, s)
    s = sub(r"\b([2-6])G\b", r"\1 §g", s)
    s = sub(r"\b([AI])(?=\d)", lambda m: f"§{m[1].lower()} ", s)

    # Digits to be read one by one: phone numbers, "#4471", "2026-0417"
    s = sub(r"(?<![\d.,])[1-9]\d{0,2}(?: 000)+(?![\d.,]*\d)", lambda m: m[0].replace(" ", ""), s)
    s = sub(r"(?<!\d)\(?(\d{3})\)?[ .-]\s?(\d{3})[.-](\d{4})(?!\d)", lambda m: ", ".join(map(en_digits, m.groups())), s)

    def groups(m):
        g = m[0].lstrip("+").split(" ")
        if sum(map(len, g)) < 7 or (len(g) < 3 and m[0][0] not in "0+") or all(R(r"^(?:19|20)\d\d$").search(x) for x in g):
            return m[0]
        return ("plus " if m[0][0] == "+" else "") + ", ".join(map(en_digits, g))

    s = sub(r"(?<![\w.,$€£:\/-])\+?\d+(?: \d+)+(?![.,:\/-]?\d|\s?%)", groups, s)
    s = sub(r"(#|\b(?:(?:PIN|ID|[Cc]ode|[Pp]asscode|[Rr]eference)(?: is|:)?|[Nn]umber|(?:ends|ending) (?:in|with))\s)(\d{4,})(?![.,-]?\d)", lambda m: m[1] + en_digits(m[2]), s)

    s = sub(r"\b([Nn]umber|Law) (\d+)-(\d{3,})(?![.,:-]?\d)", lambda m: f"{m[1]} {en_digits(m[2])}, {en_digits(m[3])}", s)

    def pair(m):
        a, b = m[1], m[2]
        years = all(len(x) == 4 and x[:2] in ("18", "19", "20") for x in (a, b))
        return f"{en_digits(a)}, {en_digits(b)}" if (b[0] == "0" and len(b) > 1) or (not years and (min(len(a), len(b)) > 3 or len(b) > 4 or (len(a) == 3 and len(b) == 4) or (len(a) == 4 and len(b) < 4))) else m[0]

    s = sub(r"(?<![\d.,$€£:-])(\d+)-(\d+)(?![.,:-]?\d)", pair, s)

    # Sizes and sums
    s = sub(r"(\d)\s?−\s?(?=\d)|(\d)\s-\s(?=\d[\d.,]*\s?=)", lambda m: (m[1] or m[2]) + " minus ", s)
    if "=" not in s:
        s = sub(r"\s?×\s?(?=\d)|(?<=\d)\s?x\s?(?=\d)", " by ", s)

    # "Henry VIII", "World War II"
    def numeral(m):
        n = str(roman(m[2]))
        return f"{m[1]} the {en_ordinal(n)}" if R(rf"^(?:{KINGS})$").search(m[1]) else f"{m[1]} {en_integer(n)}"

    s = sub(r"\b(War|Part|Chapter|Phase|Type|Volume|Act) I(?=\s+(?:and|or|to|is|was)\b|[,.;:!?)]|$)", r"\1 one", s)
    return sub(r"\b(?!(?:The|An|My|His|Her|This|That|And|With|Her)\b)([A-Z][a-z]+) (?=[IVX]{2}|[IVXL]{3})((?:XL|L)?X{0,3}(?:IX|IV|V?I{0,3}))(?![\w'-])", numeral, s)


def normalize_english(text, caps, known):
    """English text -> words, "§abc" (letter names) and , . ? ! only."""
    s = expand_short(sub(r"https?:\/\/", "", low_digits(clean(text)).replace("§", " section "), "i"))
    s = sub(FILE, lambda m: sub(r"[_-]", " ", m[1]).replace("@", " at ").replace("/", " slash ") + " dot " + EN_FILE[m[2].lower()], s, "i")
    s = sub(r"\b(?:[\w.+-]+@)?(?:[a-z0-9-]+\.)+(?:com|vn|org|net|io|edu|gov|co|ai|dev|sh|app|uk|info|xyz|ly|tv|eu)\b(?:\/[\w\/.-]*)?",
            lambda m: sub(r"[_+-]", " ", sub(r"^www\.", "§www.", sub(r"[\/.]+$", "", m[0]), "i").replace("@", " at ").replace(".", " dot ").replace("/", " slash ")) + ("." if m[0][-1] == "." else ""), s, "i")
    s = sub(r"\betc\b\.?", "et cetera", sub(r"\bi\.e\.,?", "that is", sub(r"\be\.g\.,?", "for example", s, "i"), "i"), "i")
    s = sub(r"(?<=\d)\s?([ap])(\.?)m\b(\.?)", lambda m: f" §{m[1].lower()}m" + (". " if m[3] and (not m[2] or not m.string[m.end():].strip()) else " "), s, "i")
    s = sub(r"\b(Mrs?|Ms|Dr|Prof|Capt|Lt|Sgt|St|vs|Jr|Sr)\b\.?", lambda m: EN_TITLE[m[1]], sub(r"\b([A-Z][a-z]+) St\b(?!\.?\s+[A-Z])\.?", r"\1 Street", s))
    s = sub(r"(?<=\d(?:st|nd|rd|th) )fl\b", "floor", sub(rf"\b(Ave(?! Maria)|Blvd|Rd|Ln|[Dd]ept|[Aa]pprox)\b", lambda m: EN_SHORT[m[1].lower()], s))
    s = sub(r"(?<![A-Za-z.])(?:[A-Z]\.){2,}[A-Z]?(?![A-Za-z])", lambda m: m[0].replace(".", "") + (" " if m[0].endswith(".") else ""), s)
    s = english_forms(s, caps, known)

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
            return f"{en_number(n)} { {'k': 'thousand', 'm': 'million', 'bn': 'billion', 'b': 'billion'}.get(k.lower(), k)} {one}s"
        a, _, b = n.replace(",", "").partition(".")
        w = f"{en_integer(a)} {one}{'' if int(a) == 1 else 's'}"
        if len(b) == 2 and int(b):
            return f"{w + ' and ' if int(a) else ''}{en_integer(b)} {cent if int(b) == 1 else 'pence' if cent == 'penny' else cent + 's'}"
        return f"{en_number(n)} {one}s" if b and int(b) else w

    s = sub(rf"([$€£])\s?({EN_NUM})(?:\s?(thousand|million|billion|trillion|k|m|bn|b)\b)?", money, s, "i")
    s = sub(r"\b3\/4\b", " three quarters ", sub(r"\b1\/4\b", " a quarter ", sub(r"\b1\/2\b", " a half ", s)))
    s = sub(r"(?<![\d.])\d+(?:-\d+){2,}(?![.,]?\d)", lambda m: m[0].replace("-", " ") if R(r"^\d{1,2}(?:-[1-9]?\d)+$").search(m[0]) else ", ".join(map(en_digits, m[0].split("-"))), s)
    s = sub(r"(^|[\s(])[-−](?=\d)", r"\1minus ", sub(r"(\d)\s?[-–—]\s?(?=\d)", r"\1 to ", s))

    # Numbers with units, years, the rest
    s = sub(rf"(?<![\d.,])({EN_NUM})\s?({EN_UNITS})(?![\p{{L}}\d])",
            lambda m: f" {en_number(m[1])} {EN_UNIT[m[2].lower()] if m[1] == '1' else en_plural(EN_UNIT[m[2].lower()])} ", s, "i")
    s = sub(r"(?<=\p{L})(?=\d)|(?<=\d)(?=\p{L})", " ", s)
    s = sub(r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?!\d|[.,]\d)", lambda m: f" {en_year(m[0])} ", s)
    s = sub(EN_NUM, lambda m: f" {en_number(m[0])} ", s)

    # Symbols and punctuation; apostrophes stay inside words
    s = sub(r"[&+=@~≈><×÷#%\/±≥≤²³]", lambda m: EN_SYMBOL[m[0]], sub(r"[*_]+", " ", s))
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
        text = R(r"[^\n]+").sub(lambda m: m[0] if VI_MARK.search(unicodedata.normalize("NFD", m[0])) else expand_short(m[0]), text)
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
        if len(w) == 1 and R(r"\d").search(s) and (w[0] in EN_ALONE or (n and R("^[a-z]{3,}ed$").search(w[0]))):
            return True
        if len(w) < 3 and n == 1 and R(r"\d").search(s) and w[0] in ("it", "it's"):
            return True
        return n > 1 and n >= 0.6 * len(w)

    def languages(self, sentences):
        """For each sentence (is it English, does it take the English style). One word such as "Hello!" or "Total: 42" goes with the English next to it."""
        en = [self.is_english(x) for x in sentences]
        out = []
        for i, x in enumerate(sentences):
            w = R(r"[\p{L}\p{M}]+(?:['’]\p{L}+)*").findall(x)
            near = not en[i] and len(w) < 2 and not VI_MARK.search(unicodedata.normalize("NFD", x)) and (any(en[max(i - 1, 0) : i + 2]) or (i > 0 and out[-1][1]))
            e = self.words.get(w[0].lower()) if near and w else None
            out.append((en[i] or (near and (not e or bool(e[1:]) or bool(EN_SOUND.search(e[0])))), en[i] or near))
        return out

    def _normal(self, s, english=None):
        return (normalize_english if (self.is_english(s) if english is None else english) else normalize)(s, self.caps, self.words)

    def normalize(self, text):
        s = self.sentences(text)
        return " ".join(self._normal(x, e) for x, (e, _) in zip(s, self.languages(s)))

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

    def phonemize(self, text, english=None):
        """One sentence -> phonemes."""
        english = self.is_english(text) if english is None else english
        tok = WORD.findall(self._normal(text, english))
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
        """[(phonemes, does it take the English style)] of every sentence."""
        s = self.sentences(text)
        return [(p, style) for x, (e, style) in zip(s, self.languages(s)) if R(r"[^\s,.?!]").search(p := self.phonemize(x, e))]

    def __call__(self, text):
        return [p for p, _ in self.styled(text)]
