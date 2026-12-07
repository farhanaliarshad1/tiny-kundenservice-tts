"""German customer-service text normalizer + persistent in-memory espeak-ng phonemizer.

Two building blocks used by both TTS engines:

* ``normalize_de(text)`` turns written customer-service German into speakable
  words (CLAUDE.md §4C.4): currencies, times, dates, percentages, decimals,
  ticket / order / customer numbers (read digit by digit), phone numbers and
  common abbreviations.

* ``PhonemizerWorker`` starts eSpeak NG exactly once as a **separate, long-lived
  process** (``backend/espeak_server.py``) and talks to it over a stdin/stdout
  pipe. eSpeak NG is GPL-3.0, so it is never loaded into the server process
  (CLAUDE.md §5A.2). Access is serialized with a lock. Create the worker in the
  FastAPI lifespan hook, never inside a request (§5A.1).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Optional, Sequence, Set, Tuple, Union

# ---------------------------------------------------------------------------
# Numbers -> German words
# ---------------------------------------------------------------------------

_ONES = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun",
         "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn",
         "achtzehn", "neunzehn"]
_TENS = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig",
         "neunzig"]
_DIGIT_WORDS = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]

_MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
           "Oktober", "November", "Dezember"]

_LETTER_NAMES = {
    "A": "a", "B": "be", "C": "ze", "D": "de", "E": "e", "F": "eff", "G": "ge", "H": "ha",
    "I": "i", "J": "jott", "K": "ka", "L": "ell", "M": "emm", "N": "enn", "O": "o", "P": "pe",
    "Q": "ku", "R": "err", "S": "ess", "T": "te", "U": "u", "V": "fau", "W": "we", "X": "iks",
    "Y": "ypsilon", "Z": "zett", "Ä": "ä", "Ö": "ö", "Ü": "ü",
}


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _TENS[tens]
    return ("ein" if ones == 1 else _ONES[ones]) + "und" + _TENS[tens]


def _below_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    out = ""
    if hundreds:
        out = ("ein" if hundreds == 1 else _ONES[hundreds]) + "hundert"
    if rest:
        out += _below_100(rest)
    return out


def number_to_words(n: int) -> str:
    """Cardinal number as one German word, e.g. 1234 -> 'eintausendzweihundertvierunddreißig'."""
    if n < 0:
        return "minus " + number_to_words(-n)
    if n == 0:
        return "null"
    if n >= 10**12:
        return digits_to_words(str(n))

    parts = []
    billions, n = divmod(n, 10**9)
    millions, n = divmod(n, 10**6)
    thousands, rest = divmod(n, 1000)
    if billions:
        parts.append("eine Milliarde" if billions == 1 else f"{_below_1000(billions)} Milliarden")
    if millions:
        parts.append("eine Million" if millions == 1 else f"{_below_1000(millions)} Millionen")
    small = ""
    if thousands:
        small += ("ein" if thousands == 1 else _below_1000(thousands)) + "tausend"
    if rest:
        small += _below_1000(rest)
    if small:
        parts.append(small)
    out = " ".join(parts)
    # "eins" only stands alone at the very end ("einhunderteins" is correct, keep it).
    return out


def year_to_words(n: int) -> str:
    if 1100 <= n <= 1999:
        hundreds, rest = divmod(n, 100)
        return _below_100(hundreds) + "hundert" + (_below_100(rest) if rest else "")
    return number_to_words(n)


def ordinal_to_words(n: int, ending: str = "ten") -> str:
    """Ordinal stem + ending, e.g. 3 -> 'dritten', 24 -> 'vierundzwanzigsten'."""
    special = {1: "ers", 3: "drit", 7: "sieb", 8: "ach"}
    if n in special:
        stem = special[n] + "t"
    elif n < 20:
        stem = number_to_words(n) + "t"
    else:
        stem = number_to_words(n) + "st"
    return stem + ending[1:] if ending.startswith("t") else stem + ending


def digits_to_words(s: str) -> str:
    """Read a code character by character: 'KD-48' -> 'ka de vier acht'."""
    words = []
    for ch in s:
        if ch.isdigit():
            words.append(_DIGIT_WORDS[int(ch)])
        elif ch.upper() in _LETTER_NAMES:
            words.append(_LETTER_NAMES[ch.upper()])
        elif ch in "-/":
            words.append(",")  # short breathing pause between groups
    text = " ".join(words)
    return re.sub(r"\s+,", ",", text).strip(" ,")


# ---------------------------------------------------------------------------
# Customer-service text normalization
# ---------------------------------------------------------------------------

_ABBREVIATIONS = [
    (r"\bz\.\s?B\.", "zum Beispiel"),
    (r"\bu\.\s?a\.", "unter anderem"),
    (r"\bd\.\s?h\.", "das heißt"),
    (r"\bbzw\.", "beziehungsweise"),
    (r"\bca\.", "circa"),
    (r"\bggf\.", "gegebenenfalls"),
    (r"\binkl\.", "inklusive"),
    (r"\bexkl\.", "exklusive"),
    (r"\bzzgl\.", "zuzüglich"),
    (r"\busw\.", "und so weiter"),
    (r"\bevtl\.", "eventuell"),
    (r"\bMwSt\.?", "Mehrwertsteuer"),
    (r"\bNr\.", "Nummer"),
    (r"\bTel\.", "Telefon"),
    (r"\bStk\.", "Stück"),
    (r"\bMo\.", "Montag"),
    (r"\bDi\.", "Dienstag"),
    (r"\bMi\.", "Mittwoch"),
    (r"\bDo\.", "Donnerstag"),
    (r"\bFr\.", "Freitag"),
    (r"\bSa\.", "Samstag"),
    (r"\bSo\.", "Sonntag"),
]

# Words after which an alphanumeric code is read digit by digit.
_CODE_KEYWORDS = (
    r"(?:Support-?)?Ticket(?:nummer)?|Bestell(?:ung|nummer)?|Auftrag(?:snummer)?|"
    r"Kunden(?:nummer)?|Rechnung(?:snummer)?|Sendung(?:snummer)?|Vorgang(?:snummer)?|"
    r"Referenz(?:nummer)?|Tracking(?:-?Nummer)?|Retouren(?:nummer)?|Vertrag(?:snummer)?|"
    r"Fall(?:nummer)?|Order|PIN|Code|Nummer"
)
_CODE_RE = re.compile(
    rf"\b({_CODE_KEYWORDS})(\s+(?:mit\s+der\s+)?(?:Nummer|Nr\.?|lautet|ist)?)?\s*(#|:)?\s*"
    r"([A-ZÄÖÜ]{0,4}[-/]?\d[\dA-Z]*(?:[-/][\dA-Z]+)*)\b"
)
_HASH_CODE_RE = re.compile(r"#\s?([A-Z]{0,4}-?\d[\dA-Z-]*)")

_CURRENCY_RE = re.compile(
    r"(?:(?P<pre>€|EUR)\s?(?P<a1>\d{1,3}(?:\.\d{3})*|\d+)(?:,(?P<c1>\d{1,2}|-{1,2}))?)"
    r"|(?:(?P<a2>\d{1,3}(?:\.\d{3})*|\d+)(?:,(?P<c2>\d{1,2}|-{1,2}))?\s?(?:€|EUR\b|Euro\b))"
)
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)(\s?Uhr)?\b")
_HOUR_RE = re.compile(r"\b([01]?\d|2[0-3])\s?Uhr\b")
_DATE_RE = re.compile(r"\b(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.(\d{4}|\d{2})?(?!\d)")
_DAY_MONTH_RE = re.compile(r"\b(0?[1-9]|[12]\d|3[01])\.\s(" + "|".join(_MONTHS) + r")\b")
_PERCENT_RE = re.compile(r"(\d+(?:,\d+)?)\s?(%|Prozent)")
_DECIMAL_RE = re.compile(r"\b(\d+),(\d+)\b")
_PHONE_RE = re.compile(r"(?<![\w,])(\+49\s?(?:\(0\)\s?)?|0)\d{2,5}(?:[\s/-]?\d{2,}){1,4}(?![\w,])")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_URL_RE = re.compile(
    r"\b(?:https?://)?(?:www\.)?[\w-]+(?:\.[\w-]+)*\.(?:de|com|at|ch|net|org|eu|info|shop|io)\b"
    r"(?:/[\w\-./?=&%#]*[\w/])?", re.I)
_INT_RE = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b|\b\d+\b")
_RANGE_RE = re.compile(r"\b(\d+)\s?[-–]\s?(\d+)\b(?=\s+[A-Za-zÄÖÜäöü])")


def _amount_words(amount: str) -> int:
    return int(amount.replace(".", ""))


def _currency(m: re.Match) -> str:
    amount = m.group("a1") or m.group("a2")
    cents = m.group("c1") or m.group("c2")
    euros = _amount_words(amount)
    cent_val = 0
    if cents and cents[0] != "-":
        cent_val = int(cents.ljust(2, "0"))
    if euros == 0 and cent_val:
        return f"{number_to_words(cent_val)} Cent"
    euro_word = "ein" if euros == 1 else number_to_words(euros)
    out = f"{euro_word} Euro"
    if cent_val:
        out += f" {number_to_words(cent_val)}"
    return out


def _time(m: re.Match) -> str:
    hour, minute = int(m.group(1)), int(m.group(2))
    hour_word = "ein" if hour == 1 else number_to_words(hour)
    out = f"{hour_word} Uhr"
    if minute:
        out += f" {number_to_words(minute)}"
    return out


def _date(m: re.Match) -> str:
    day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
    out = f"{ordinal_to_words(day)} {_MONTHS[month - 1]}"
    if year:
        y = int(year)
        if len(year) == 2:
            y += 2000
        out += f" {year_to_words(y)}"
    return out


_WEEKDAYS = "Montag|Dienstag|Mittwoch|Donnerstag|Freitag|Samstag|Sonntag"


def _phone(m: re.Match) -> str:
    raw = m.group(0)
    prefix = ""
    if raw.startswith("+49"):
        prefix, raw = "plus vier neun, ", re.sub(r"^\+49\s?(?:\(0\)\s?)?", "", raw)
    groups = [g for g in re.split(r"[\s/-]+", raw) if g]
    return prefix + ", ".join(digits_to_words(g) for g in groups)


_SPELL_PARTS = {"de", "at", "ch", "eu", "io", "www"}
_SEPARATOR_WORDS = {".": "Punkt", "-": "Bindestrich", "/": "Schrägstrich", "_": "Unterstrich",
                    "@": "ät", ":": "Doppelpunkt", "?": "Fragezeichen", "=": "gleich", "&": "und"}


def spell_address(addr: str) -> str:
    """Email address or URL -> spoken form: 'service@shop.de' -> 'service ät shop Punkt de e'."""
    addr = re.sub(r"^https?://", "", addr, flags=re.I)
    words = []
    for part in re.split(r"([.\-/_@:?=&])", addr):
        if not part:
            continue
        if part in _SEPARATOR_WORDS:
            words.append(_SEPARATOR_WORDS[part])
        elif part.lower() in _SPELL_PARTS or re.search(r"\d", part):
            words.append(digits_to_words(part))
        else:
            words.append(part)
    return " ".join(words)


def _decimal(whole: str, frac: str) -> str:
    return f"{number_to_words(int(whole))} Komma {digits_to_words(frac)}"


def _code(m: re.Match) -> str:
    keyword, glue, sep, code = m.group(1), m.group(2) or "", m.group(3), m.group(4)
    # "Nummer 0800 405 3145": a leading-zero group followed by more digit groups is a
    # phone number; leave the whole thing to _PHONE_RE so every group is read digit by digit.
    if code.startswith("0") and code.isdigit() and re.match(r"[\s/-]\d{2,}", m.string[m.end():]):
        return m.group(0)
    glue = glue.strip()
    if glue in ("lautet", "ist"):
        return f"{keyword} {glue} {digits_to_words(code)}"
    if glue.lower().startswith("nr"):
        glue = "Nummer"
    # "#" is read as "Nummer", unless the text already says it ("Nummer #51562",
    # "Kundennummer #51562"), otherwise the voice says "Nummer Nummer".
    if sep == "#" and not glue and not keyword.lower().endswith("nummer"):
        glue = "Nummer"
    prefix = f"{keyword} {glue}".strip()
    return f"{prefix} {digits_to_words(code)}"


def _hash_code(m: re.Match) -> str:
    # A "#" code after a word the keyword list does not know, e.g. "Paketnummer #51562".
    # Same rule as in _code: only say "Nummer" if the word before it doesn't already.
    before = m.string[: m.start()].rstrip()
    spoken = digits_to_words(m.group(1))
    if re.search(r"nummer:?$", before, re.I):
        return spoken
    return f"Nummer {spoken}"


def normalize_de(text: str) -> str:
    """Convert written German customer-service text into fully spoken words."""
    t = unicodedata.normalize("NFC", text)
    t = t.replace(" ", " ").replace("–", "-").replace("„", '"').replace("“", '"')

    # Addresses first: their dots, dashes and digits must not reach the other rules.
    t = _EMAIL_RE.sub(lambda m: spell_address(m.group(0)), t)
    t = _URL_RE.sub(lambda m: spell_address(m.group(0)), t)

    for pattern, repl in _ABBREVIATIONS:
        t = re.sub(pattern, repl, t)

    # Codes first so their digits are read one by one, never as a cardinal.
    t = _CODE_RE.sub(_code, t)
    t = _HASH_CODE_RE.sub(_hash_code, t)
    t = _PHONE_RE.sub(_phone, t)
    t = re.sub(rf"\b({_WEEKDAYS})\s?-\s?({_WEEKDAYS})\b", r"\1 bis \2", t)

    t = _CURRENCY_RE.sub(_currency, t)
    t = _DATE_RE.sub(_date, t)
    t = _DAY_MONTH_RE.sub(lambda m: f"{ordinal_to_words(int(m.group(1)))} {m.group(2)}", t)
    t = _TIME_RE.sub(_time, t)
    t = _HOUR_RE.sub(lambda m: ("ein" if int(m.group(1)) == 1 else number_to_words(int(m.group(1))))
                     + " Uhr", t)
    t = _PERCENT_RE.sub(
        lambda m: (_decimal(*m.group(1).split(",")) if "," in m.group(1)
                   else number_to_words(int(m.group(1)))) + " Prozent", t)
    t = _RANGE_RE.sub(lambda m: f"{m.group(1)} bis {m.group(2)}", t)
    t = _DECIMAL_RE.sub(lambda m: _decimal(m.group(1), m.group(2)), t)
    t = _INT_RE.sub(lambda m: number_to_words(int(m.group(0).replace(".", ""))), t)

    t = t.replace("&", " und ").replace("@", " ät ").replace("+", " plus ")
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Persistent espeak-ng worker (separate process)
# ---------------------------------------------------------------------------


def _default_espeak_data_dir() -> Path:
    import importlib.util  # locate piper-tts's bundled espeak-ng data without importing piper (slow)

    spec = importlib.util.find_spec("piper")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("piper-tts is not installed; it ships the espeak-ng data")
    return Path(list(spec.submodule_search_locations)[0]) / "espeak-ng-data"


_LOGGER = logging.getLogger(__name__)
_SERVER_SCRIPT = Path(__file__).with_name("espeak_server.py")


class PhonemizerWorker:
    """Client for one long-lived eSpeak NG child process. Start once, reuse forever.

    Requests go over a pipe, one JSON line each way. If the child dies, it is
    restarted once on the next call; there is never a spawn per request.
    """

    def __init__(self, voice: str = "de", espeak_data_dir: Optional[Union[str, Path]] = None):
        self.voice = voice
        self.espeak_data_dir = Path(espeak_data_dir) if espeak_data_dir else _default_espeak_data_dir()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._next_id = 0
        self.spawn_count = 0
        self._start()
        # Warm-up: loads the German dictionary into memory before the first request.
        self.phonemize("Guten Tag, willkommen beim Kundenservice.")

    # -- process management ------------------------------------------------
    def _start(self) -> None:
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            [sys.executable, "-u", str(_SERVER_SCRIPT), "--data-dir", str(self.espeak_data_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            text=True, encoding="ascii", bufsize=1, creationflags=flags,
        )
        self.spawn_count += 1
        ready = self._read_reply()
        if not ready.get("ready"):
            raise RuntimeError(f"eSpeak process did not start: {ready}")
        _LOGGER.info("eSpeak NG phonemizer process started (pid %s)", self._proc.pid)

    def _read_reply(self) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("eSpeak process closed its output")
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None else None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()  # child exits on EOF
            proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            proc.kill()
            proc.wait(timeout=3)

    def _request(self, payload: dict) -> dict:
        self._next_id += 1
        payload["id"] = self._next_id
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
        self._proc.stdin.flush()
        reply = self._read_reply()
        if reply.get("id") != payload["id"]:
            raise RuntimeError(f"eSpeak reply out of order: {reply.get('id')} != {payload['id']}")
        return reply

    # -- public API ----------------------------------------------------------
    def phonemize(
        self,
        text: str,
        vowel_clusters: Optional[Set[Tuple[str, ...]]] = None,
        voice: Optional[str] = None,
    ) -> list[list[str]]:
        """Already-normalized text -> IPA phoneme codepoints grouped by sentence."""
        payload = {
            "text": text,
            "voice": voice or self.voice,
            "vowel_clusters": [list(c) for c in vowel_clusters] if vowel_clusters else None,
        }
        with self._lock:
            try:
                if not self.alive:
                    raise RuntimeError("eSpeak process is not running")
                reply = self._request(dict(payload))
            except (RuntimeError, OSError, ValueError) as exc:
                _LOGGER.warning("eSpeak process failed (%s); restarting it once", exc)
                self.close()
                self._start()
                reply = self._request(dict(payload))
        if not reply.get("ok"):
            raise RuntimeError(f"eSpeak error: {reply.get('error')}")
        return [s for s in reply["sentences"] if s]

    def normalize_and_phonemize(
        self, text: str, vowel_clusters: Optional[Set[Tuple[str, ...]]] = None
    ) -> tuple[str, list[list[str]]]:
        normalized = normalize_de(text)
        return normalized, self.phonemize(normalized, vowel_clusters=vowel_clusters)


def phonemes_to_string(sentences: Sequence[Sequence[str]]) -> str:
    return " | ".join(unicodedata.normalize("NFC", "".join(s)) for s in sentences)


if __name__ == "__main__":  # quick manual check: python -m backend.phonemizer_worker
    samples = [
        "Die Rückerstattung über 14,90 € ist unterwegs.",
        "Ihr Termin ist am 12.03.2026 um 15:30 Uhr.",
        "Ich habe das Support-Ticket #482 angelegt.",
        "Ihre Bestellnummer lautet 4821-337, Kundennummer KD-2024-118.",
        "Rufen Sie uns unter 0800 123 4567 an, Mo.-Fr. von 8 bis 18 Uhr.",
        "Sie erhalten 20 % Rabatt, also ca. 3,50 € weniger.",
    ]
    for s in samples:
        print(f"{s}\n  -> {normalize_de(s)}")
