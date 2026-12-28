# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Plain text -> sentences -> phoneme ids. Numbers, money, times and common abbreviations are written out first."""
import ctypes
import html
import re
import threading

# the symbol table of StyleTTS 2 / PL-BERT; its order IS the model's vocabulary (later duplicates win, as upstream)
_SYMBOLS = ("$" + ';:,.!?¡¿—…"«»“” ' + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            + "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ")
VOCAB = {c: i for i, c in enumerate(_SYMBOLS)}
MAX_PHONEMES = 260          # longer sentences are split at a clause; training clips were at most about this long

# ---------------------------------------------------------------- numbers and symbols, written out

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
            "twelve": "twelfth"}
_MONEY = {"$": ("dollar", "cent"), "€": ("euro", "cent"), "£": ("pound", "penny")}
_ABBREVIATIONS = {"Mr": "Mister", "Mrs": "Missus", "Ms": "Miz", "Dr": "Doctor", "Prof": "Professor", "Jr": "Junior",
                  "Sr": "Senior", "vs": "versus", "approx": "approximately", "e.g": "for example", "i.e": "that is"}
_UNITS = {"m/s": "meters per second", "km/h": "kilometers per hour", "mph": "miles per hour", "km": "kilometers", "cm": "centimeters",
          "mm": "millimeters", "kg": "kilograms", "mg": "milligrams", "GB": "gigabytes", "MB": "megabytes",
          "TB": "terabytes", "kHz": "kilohertz", "Hz": "hertz", "°C": "degrees Celsius", "°F": "degrees Fahrenheit",
          "°": "degrees", "%": "percent", "ft": "feet", "mi": "miles", "lbs": "pounds", "lb": "pounds", "oz": "ounces",
          "ml": "milliliters", "ms": "milliseconds", "min": "minutes", "sec": "seconds", "hrs": "hours", "hr": "hours",
          "kWh": "kilowatt hours", "kW": "kilowatts", "m": "meters", "g": "grams", "h": "hours", "s": "seconds"}
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_MONTH = _MONTHS.split("|")
_SHORT_MONTHS = "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec"
_BEFORE_NUMBER = {"Fig": "figure", "Figs": "figures", "p": "page", "pp": "pages", "Vol": "volume", "Ch": "chapter",
                  "Sec": "section", "Eq": "equation", "No": "number"}
_TITLES = {"Gen": "General", "Capt": "Captain", "Lt": "Lieutenant", "Col": "Colonel", "Sgt": "Sergeant",
           "Rev": "Reverend", "Gov": "Governor", "Sen": "Senator", "Mt": "Mount"}
_FRACTIONS = {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅛": "1/8"}
_PARTS = {2: "half", 3: "third", 4: "quarter", 5: "fifth", 6: "sixth", 8: "eighth"}
# before a Roman numeral: these count ("Chapter IV" = four), rulers are ranked ("Henry VIII" = the Eighth)
_COUNTED = ("Chapter|Part|Book|Volume|Act|Scene|Section|Article|Appendix|Phase|Type|Class|Stage|Level|Title|Canto|Episode|"
            "Season|Lesson|Unit|War|Bowl|Mark|Grade|Group|Table|Figure|Schedule|Division|Tier|Step|Round")
_RULERS = ("Henry|Louis|George|Edward|Elizabeth|Charles|James|William|Richard|John|Paul|Pius|Benedict|Napoleon|Catherine|"
           "Philip|Alexander|Nicholas|Frederick|Leo|Gregory|Innocent|Clement|Urban|Ramses|Ramesses|Ptolemy|Mary|Peter|Ivan|"
           "Otto|Leopold|Ferdinand|Francis|Robert|David|Constantine|Cleopatra|Christian|Gustav|Carlos|Felipe|Wilhelm|"
           "Friedrich|Joseph|Margaret|Olaf|Harald|Haakon|Umberto|Julius|Sixtus|Boniface|Darius|Xerxes|Mehmed|Selim")
_ROMAN = r"(?=[IVXLC]+\b)(?:C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"


def number_words(n):
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" and " + number_words(n % 100) if n % 100 else "")
    for size, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return number_words(n // size) + " " + name + (
                (" and " if rest < 100 else " ") + number_words(rest) if rest else "")


def _year(n):
    if 2000 <= n < 2010 or n % 1000 == 0:
        return number_words(n)
    head, tail = divmod(n, 100)
    return number_words(head) + (" hundred" if tail == 0 else f" oh {_ONES[tail]}" if tail < 10 else " " + number_words(tail))


def _ordinal(n):
    w = number_words(n)
    head, sep, last = re.match(r"(.*?)([ -]?)(\w+)$", w).groups()
    last = _ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return head + sep + last


def _number(s):
    s = s.replace(",", "")
    if len(s) > 15:                                         # a serial number, not a quantity: digit by digit
        return " ".join(_ONES[int(c)] if c != "." else "point" for c in s)
    whole, _, part = s.partition(".")
    return number_words(int(whole or 0)) + (" point " + " ".join(_ONES[int(d)] for d in part) if part else "")


def _money(m):
    unit, cent = _MONEY[m["cur"]]
    amount, scale = m["n"].replace(",", ""), m["scale"]
    if scale:
        scale = {"k": "thousand", "m": "million", "bn": "billion", "b": "billion"}.get(scale.strip().lower(), scale.strip())
        return f"{_number(amount)} {scale} {unit}s"
    whole, _, cents = amount.partition(".")
    whole, cents = int(whole or 0), int((cents + "0")[:2]) if cents else 0
    pounds = f"{number_words(whole)} {unit}{'' if whole == 1 else 's'}"
    pence = f"{number_words(cents)} {cent if cents == 1 else 'pence' if cent == 'penny' else cent + 's'}"
    return pounds if not cents else pence if not whole else f"{pounds} and {pence}"


def _clock(m):
    h, mi, half = int(m["h"]), int(m["m"]), (m["half"] or "").replace(".", "").strip().lower()
    if h > 24 or mi > 59:
        return m[0]
    minutes = "" if mi == 0 and half else " o'clock" if mi == 0 and h <= 12 else " hundred" if mi == 0 else (
        f" oh {_ONES[mi]}" if mi < 10 else " " + number_words(mi))
    return number_words(h) + minutes + (f" {half[0].upper()} M" if half else "")


def _roman(s):
    v = [{"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}[c] for c in s]
    return sum(-a if a < b else a for a, b in zip(v, v[1:] + [0]))


def _numerals(t):
    # a lone I is a person unless the line stops there ("Part I: The Sea", not "the part I played"); a lone C or L is a letter
    t = re.sub(rf"\b({_COUNTED}|{_COUNTED.upper()})\s+(I(?=\s*(?:[:.,;)–—-]|$|of\b|and\b))|(?![ILC]\b){_ROMAN})\b(?!')",
               lambda m: f"{m[1]} {number_words(_roman(m[2]))}", t)
    after = r"(?=\s+(?:was|is|had|of|and|reigned|ruled|died|became|in|at|to|who)\b|'s|[,.;:!?)]|$)"
    t = re.sub(rf"\b({_RULERS})\s+(I{after}|(?!I\b){_ROMAN})(?='s|\b)", lambda m: f"{m[1]} the {_ordinal(_roman(m[2])).capitalize()}", t)
    # any other name: only what can't be a word or an initial ("Apollo XI", not "Malcolm X" or "Vitamin C")
    t = re.sub(r"\bWW(II?)\b", lambda m: f"World War {number_words(len(m[1]))}", t)
    t = re.sub(r"\b([A-Z][a-z]+)\s+((?=[IVX]{2,}\b)X{0,3}(?:IX|IV|V?I{0,3}))\b(?!')", lambda m: f"{m[1]} {number_words(_roman(m[2]))}", t)
    return re.sub(rf"^\W*((?=[IVXLC]{{2,}}\W*$){_ROMAN})(?=\W*$)", lambda m: number_words(_roman(m[1])), t)      # a heading


def _date(year, month, day):
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{_MONTH[month - 1]} {_ordinal(day)}, {_year(year)}"


def _slashed_date(m, day_first):
    a, b, year = int(m[1]), int(m[3]), int(m[4])
    month, day = (b, a) if a > 12 or (day_first and b <= 12) else (a, b)
    return _date(year, month, day) or m[0]


def _digits(m):
    """A phone number: digit by digit, a short breath between the groups."""
    return ", ".join(" ".join(_ONES[int(c)] for c in g) for g in re.findall(r"\d+", m[0]))


def _fraction(m):
    whole, a, b = m["whole"], int(m["a"]), int(m["b"])
    if (a, b) in ((24, 7), (9, 11)):
        part = f"{number_words(a)} {number_words(b)}"
    elif b in _PARTS and a < b:
        name = _PARTS[b] if a == 1 else "halves" if b == 2 else _PARTS[b] + "s"
        part = ("a" if whole or b == 2 else "one") + f" {name}" if a == 1 else f"{number_words(a)} {name}"
    elif b in (5, 10, 20, 100) and a <= b:
        part = f"{number_words(a)} out of {number_words(b)}"
    else:
        part = f"{number_words(a)} slash {number_words(b)}"
    return f"{number_words(int(whole))} and {part}" if whole else part


_N = r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"


def normalize(text, day_first=False):
    """Write out what a phonemizer reads badly: money, dates, times, units, Roman numerals, phone numbers, web addresses,
    abbreviations (English). day_first: is 1/2/2026 the first of February?"""
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u00a0", " ").replace("\u2011", "-")
    t = re.sub(r"(?<=\d)([½¼¾⅓⅔⅛])", r" \1", t)
    t = re.sub("[½¼¾⅓⅔⅛]", lambda m: _FRACTIONS[m[0]], t)
    t = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b(?!-)", lambda m: _date(int(m[1]), int(m[2]), int(m[3])) or m[0], t)
    t = re.sub(r"(?<![\d/.])(\d{1,2})([/.])(\d{1,2})\2(\d{4})(?![\d/]|\.\d)", lambda m: _slashed_date(m, day_first), t)
    t = re.sub(r"(?<![\w.])(?:\+?\d{1,3}[-. ])?(?:\(\d{3}\)\s?|\d{3}[-. ])\d{3}[-. ]\d{4}(?![\d-])", _digits, t)
    t = re.sub(r"(?<![\w.])(?:\+\d{1,3}(?:[- ]?\d{2,}){2,}|\d{3}-0\d{3})(?![\d-])", _digits, t)
    t = re.sub(r"(?<![\d.])\d+(?:\.\d+){2,}(?!\d)", lambda m: " point ".join(number_words(int(x)) for x in m[0].split(".")), t)
    t = re.sub(r"(?<![\d/.,])(?:(?P<whole>\d+)\s)?(?P<a>\d{1,3})/(?P<b>\d{1,3})(?![\d/]|[.,]\d)", _fraction, t)
    t = re.sub(r"\band/or\b", "and or", t)
    t = re.sub(r"\b(\d)'\s?(\d{1,2})(?:\"|'')", lambda m: f"{number_words(int(m[1]))} foot {number_words(int(m[2]))}", t)
    t = re.sub(r"(?<!\w)#(?=\d)", "number ", t)
    t = re.sub(r"\b(\d{1,2})\.([0-5]\d)(?=\s?[AaPp]\.?[Mm]\b)", r"\1:\2", t)
    t = re.sub(rf"([$€£])({_N})\s?[-–]\s?\1?(?={_N})", lambda m: f"{_number(m[2])} to {m[1]}", t)
    t = _numerals(t)
    t = re.sub(r"(?<=\w)\s*--+\s*(?=\w)", " — ", t)
    t = re.sub(r"\s[-–]\s", " — ", t)                      # a dash between words is a pause
    t = re.sub(r"\b(?:https?://|www\.)?((?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|ai|app|dev|co|edu|gov|eu|de|uk))((?:/[\w.-]+)*)\b/?",
               lambda m: re.sub(r"\s+", " ", (m[1] + m[2]).replace(".", " dot ").replace("/", " slash ")), t)
    t = re.sub(r"(?<=[A-Za-z0-9])@(?=[A-Za-z0-9])", " at ", t)
    t = re.sub(r"\b(e\.g|i\.e)\.,?", lambda m: _ABBREVIATIONS[m[1]] + ",", t)
    t = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Jr|Sr|vs|approx)\.(?=\s|$|,)", lambda m: _ABBREVIATIONS[m[1]], t)
    t = re.sub(r"\bSt\.\s+(?=[A-Z])", "Saint ", t)
    t = re.sub(r"\betc\.(?=\s+[a-z])", "et cetera", t)
    t = re.sub(r"\betc\.", "et cetera.", t)
    t = re.sub(rf"\b({'|'.join(_BEFORE_NUMBER)})\.\s*(?=\d)", lambda m: _BEFORE_NUMBER[m[1]] + " ", t)
    t = re.sub(rf"\b({'|'.join(_TITLES)})\.\s+(?=[A-Z])", lambda m: _TITLES[m[1]] + " ", t)
    t = re.sub(rf"\b({_SHORT_MONTHS})\.?(?=\s+\d)|(?<=\d )({_SHORT_MONTHS})\b\.?",
               lambda m: next(x for x in _MONTH if x.startswith((m[1] or m[2])[:3])), t)
    t = re.sub(rf"(?P<cur>[$€£])\s?(?P<n>{_N})(?P<scale>\s?(?:thousand|million|billion|trillion)\b|(?:k|K|m|M|bn|b|B)\b)?", _money, t)
    t = re.sub(r"\b(?P<h>\d{1,2}):(?P<m>\d{2})(?!:?\d)(?P<half>\s?[AaPp]\.?[Mm]\b\.?(?=\s+[a-z]|[,;:?!]|$)|\s?[AaPp]\.?[Mm]\b)?", _clock, t)
    t = re.sub(r"\b(\d{1,2})\s?([AaPp])\.?[Mm]\b", lambda m: f"{number_words(int(m[1]))} {m[2].upper()} M", t)
    t = re.sub(rf"\b({_MONTHS})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)", lambda m: f"{m[1]} {_ordinal(int(m[2]))}", t)
    t = re.sub(rf"\b(the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTHS})\b",
               lambda m: f"{m[1] or 'the '}{_ordinal(int(m[2]))} of {m[3]}", t, flags=re.I)
    t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: _ordinal(int(m[1])), t)
    t = re.sub(r"\b(1[1-9]|20)(\d)0s\b", lambda m: f"{number_words(int(m[1]))} " + (
        "hundreds" if m[2] == "0" else "tens" if m[2] == "1" else _TENS[int(m[2])][:-1] + "ies"), t)
    t = re.sub(r"\b([2-9])0s\b", lambda m: _TENS[int(m[1])][:-1] + "ies", t)               # in his thirties
    t = re.sub(rf"(?<![\w.])-(?={_N})", "minus ", t)
    t = re.sub(rf"({_N})\s?[-–]\s?(?=\d)", r"\1 to ", t)
    units = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    t = re.sub(rf"(\b[Aa]n?\s+)?({_N})(?:\s|-(?=[a-z]))?({units})(?![A-Za-z'])",
               lambda m: f"{m[1] or ''}{_number(m[2])} {_unit('1' if m[1] else m[2], m[3])}", t)     # a five kilometer run
    t = re.sub(r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?![\d]|[.,]\d)", lambda m: _year(int(m[1])), t)
    t = re.sub(rf"(?<=\d)x\b", " times", t)
    t = re.sub(_N, lambda m: " " * (m.start() > 0 and t[m.start() - 1].isalpha()) + _number(m[0])
               + " " * (m.end() < len(t) and t[m.end()].isalpha()), t)
    t = t.replace("&", " and ").replace("+", " plus ").replace("=", " equals ")
    return re.sub(r"[ \t]+", " ", re.sub(r"[*_#`~|<>\\^]", " ", t)).strip()


def _unit(n, u):
    w = _UNITS[u]
    return w if n != "1" else "foot" if w == "feet" else re.sub(r"^(kilowatt hour|(?!hertz)[a-z]+?)s\b", r"\1", w)


# ---------------------------------------------------------------- sentences and pauses

_PAUSE = re.compile(r"\[\s*pause\s*(?:[:=]?\s*(\d*\.?\d+)\s*(ms|milliseconds?|m|mins?|minutes?|s|secs?|seconds?)?)?\s*\]", re.I)
_NOT_AN_END = re.compile(r"\b(?:[A-HJ-Z]|(?:[A-Z]\.)+[A-Z]|Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|vs|approx|e\.g|i\.e|"
                         + "|".join(_TITLES) + r")\.$")
_NOT_AN_END_BEFORE_A_NUMBER = re.compile(rf"\b(?:{'|'.join(_BEFORE_NUMBER)}|{_SHORT_MONTHS})\.$")
MAX_PAUSE = 600.0


def _seconds(m):
    if not m[1]:
        return None
    unit = (m[2] or "s").lower()
    seconds = float(m[1]) * (0.001 if unit.startswith(("ms", "mil")) else 60 if unit.startswith("m") else 1)
    if seconds > MAX_PAUSE:
        raise ValueError(f"{m[0]} is too long: a pause can last up to 10 minutes")
    return seconds


def split(text, english=True, day_first=False):
    """-> a list of ("say", sentence), ("pause", seconds or None) and ("paragraph", None)."""
    letters = [c for c in text if c.isalpha()]
    if english and sum(ord(c) > 0x24F for c in letters) > len(letters) / 2:
        raise ValueError("this voice speaks English, and most of this text is in another script")
    out, last = [], 0
    for m in [*_PAUSE.finditer(text), None]:
        for i, para in enumerate(re.split(r"\n\s*\n", text[last:m.start() if m else len(text)])):
            if i and out and out[-1][0] == "say":
                out.append(("paragraph", None))
            for line in para.split("\n") if _is_list(para) else [para.replace("\n", " ")]:
                for sentence in _sentences(re.sub(r"^\s*[-*+•–]\s+", "", line)):
                    if re.search(r"\w", sentence):
                        out.append(("say", normalize(sentence, day_first) if english else sentence))
        if m:
            out.append(("pause", _seconds(m)))
            last = m.end()
    return out


def _sentences(line):
    held = ""
    for piece in re.split(r"(?<=[.!?…])\s+|(?<=[.!?…][\"'”’)\]])\s+", line.strip()):
        goes_on = held and (_NOT_AN_END.search(held) or piece[:1].islower()          # "Dr. Smith", '"Yes?" he said'
                            or re.fullmatch(r"\(?\d{1,3}[.)]", held)                    # "1. First item"
                            or _NOT_AN_END_BEFORE_A_NUMBER.search(held) and piece[:1].isdigit())
        if held and not goes_on:
            yield held
            held = ""
        held = f"{held} {piece}".strip()
    if held:
        yield held


_BULLET = re.compile(r"(?:[-*+•–]|\(?\d{1,3}[.)])\s+")


def _is_list(para):
    """Short lines (headings, bullet points, poems) are read one by one; a paragraph that was wrapped to a narrow column
    is not a list: its lines go on in lower case."""
    lines = [x.strip() for x in para.split("\n") if x.strip()]
    if len(lines) > 1 and sum(bool(_BULLET.match(x)) for x in lines) >= len(lines) / 2:
        return True
    if len(lines) < 2 or sum(len(x) < 60 for x in lines[:-1]) <= len(lines[:-1]) / 2:
        return False
    return sum(x[0].islower() for x in lines[1:]) <= len(lines[1:]) / 4


def from_markdown(text):
    """The words of a Markdown file: no code, addresses, tables' rules, tags or marks."""
    t = re.sub(r"(?s)\A---\n.*?\n---\n", "", text)
    t = re.sub(r"(?ms)^\s*(```|~~~).*?^\s*\1[^\n]*$|<!--.*?-->", "", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", t)
    t = html.unescape(re.sub(r"</?[A-Za-z][^>]*>", " ", t))
    t = re.sub(r"(?m)^[ \t]*\|?[ \t:|-]*-{3,}[ \t:|-]*\n?", "", t)                    # rules and table separators
    t = re.sub(r"(?m)^[ \t]*\|(.*)\|[ \t]*$", lambda m: "- " + ", ".join(c.strip() for c in m[1].split("|") if c.strip()), t)
    t = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+(.*?)[ \t#]*$", r"\n\1\n", t)               # a heading stands alone
    return re.sub(r"(?m)^[ \t]*>+[ \t]*", "", t)


# ---------------------------------------------------------------- phonemes (espeak-ng)

_MARKS = re.compile(r"((?:\s*[;:,.!?¡¿—…\"«»“”(){}\[\]]+\s*)+)")
_lock = threading.Lock()
_espeak = None
_VOICE = {"en-us": "gmw/en-US", "en-gb": "gmw/en", "de": "gmw/de"}       # language -> espeak-ng voice file


def _library():
    global _espeak
    if _espeak is None:
        import espeakng_loader
        lib = ctypes.CDLL(espeakng_loader.get_library_path())
        # AUDIO_OUTPUT_SYNCHRONOUS = 2, espeakINITIALIZE_DONT_EXIT = 0x8000
        if lib.espeak_Initialize(2, 0, str(espeakng_loader.get_data_path()).encode(), 0x8000) <= 0:
            raise RuntimeError("espeak-ng did not start (its data folder could not be read)")
        lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        _espeak = lib
    return _espeak


def _say(text):
    p, out = ctypes.c_char_p(text.encode()), []
    while p.value is not None:
        out.append((_espeak.espeak_TextToPhonemes(ctypes.byref(p), 1, 0x02) or b"").decode())
    return " ".join(out)


def _quotes(marks, first):
    """Penn Treebank quotes, as in training: an opening one is `` (no symbol, so it leaves a gap), a closing one ''."""
    marks = re.sub(r"(^|[\s(\[{])\"" if first else r"([\s(\[{])\"", r"\1 `` ", marks)
    return marks.replace('"', " '' ")


def phonemes(sentence, language="en-us"):
    """IPA with stress marks, punctuation kept and set apart by spaces, as the voices were trained."""
    with _lock:
        lib = _library()
        if lib.espeak_SetVoiceByName(_VOICE.get(language, language).encode()) != 0:
            raise ValueError(f"espeak-ng has no language {language!r}")
        parts = _MARKS.split(sentence.strip())
        parts = [_quotes(p, first=not parts[0] and i == 1) if i % 2 else _say(p) for i, p in enumerate(parts)]
    s = re.sub(r"([;:,!?¡¿—…«»“”]|''|``)", r" \1 ", " ".join(parts))
    s = re.sub(r"\s+\.", ".", s)                            # Penn Treebank spacing: only the last full stop stands apart
    s = re.sub(r"\.(?=[\s'\])}>”»]*$)", " . ", s.replace("...", " ... "))
    return re.sub(r"\s+", " ", s).strip()


def ids(phoneme_text):
    return [0] + [VOCAB[c] for c in phoneme_text if c in VOCAB]


def closed(sentence, mark="."):
    """A line without closing punctuation (a heading, a list item) gets some: without it the last word is rushed."""
    return sentence if re.search(r"[.!?…,;:—][\"'”’»)\]]*$", sentence.rstrip()) else sentence.rstrip() + mark


def with_carrier(short, carrier, language):
    """-> (ids of both, how many of them belong to the short sentence, its closing punctuation included)"""
    x = ids(phonemes(closed(short), language))
    return x + ids(" " + phonemes(carrier, language))[1:], len(x)


def clauses(sentence, language):
    """A sentence as one or more (text, ids) short enough for the model, cut at the clause nearest the middle."""
    x = ids(phonemes(closed(sentence), language))
    if len(x) <= MAX_PHONEMES or " " not in sentence.strip():
        return [(sentence, x[:510])]
    middle = len(sentence) / 2
    for pattern in (r"[;:—]\s+", r",\s+", r"\s+(?=(?:and|but|or|because|which|while|when|that)\b)", r"\s+"):
        cuts = [m.end() for m in re.finditer(pattern, sentence) if len(sentence) * .2 < m.end() < len(sentence) * .8]
        if cuts:
            c = min(cuts, key=lambda k: abs(k - middle))
            return clauses(closed(sentence[:c].strip(), ","), language) + clauses(sentence[c:].strip(), language)
    return [(sentence, x[:510])]


def words(text):
    return frozenset(re.findall(r"[a-z']+", text.lower()))
