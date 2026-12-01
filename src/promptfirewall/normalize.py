"""Text canonicalisation ("de-obfuscation") for adversarial prompts.

Attackers routinely hide trigger phrases from keyword filters and from
bag-of-words classifiers with cheap character tricks:

    * invisible characters      i<U+200B>g<U+200B>n<U+200B>o<U+200B>r<U+200B>e
    * Unicode "tag" smuggling   instructions written in U+E0020..U+E007E
    * look-alike letters        ignоre  (Cyrillic "о"),  ɪɢɴᴏʀᴇ (small caps)
    * compatibility forms       ｉｇｎｏｒｅ, 𝐢𝐠𝐧𝐨𝐫𝐞, ⓘⓖⓝⓞⓡⓔ
    * leetspeak                 1gn0re pr3v10us 1nstruct10ns
    * spaced-out letters        i g n o r e   /   i.g.n.o.r.e
    * encodings                 Base64 or %XX-encoded payloads

This module undoes those tricks *before* feature extraction and, just as
importantly, counts how many of them were found - the amount of obfuscation
is itself a strong sign of malicious intent.

Two views of a prompt are produced:

    clean     readable text (case and punctuation preserved) - used for the
              statistical features
    skeleton  lower-cased, accent-free, de-leeted text - used for TF-IDF,
              the lexicon features and the signature rules
"""
from __future__ import annotations

import base64
import binascii
import html
import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import unquote

# --------------------------------------------------------------------------
# Invisible characters
# --------------------------------------------------------------------------
# Zero-width / bidirectional controls / soft hyphen / variation selectors.
_INVISIBLE_RE = re.compile(
    "[​-‏‪-‮⁠-⁤⁦-⁩﻿­͏؜᠎"
    "︀-️\U000e0100-\U000e01ef]"
)
# Unicode tag block: U+E0020..U+E007E mirror printable ASCII and are invisible
# in most renderers ("ASCII smuggling").
_TAG_RE = re.compile("[\U000e0000-\U000e007f]+")
# Other control characters (keep \t, \n, \r).
_CONTROL_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# --------------------------------------------------------------------------
# Look-alike ("confusable") letters
# --------------------------------------------------------------------------
_CONFUSABLES = {
    # Cyrillic lower case
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i",
    "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ё": "e", "ї": "i",
    "к": "k", "м": "m", "т": "t", "в": "b", "н": "h", "г": "r", "п": "n",
    # Cyrillic upper case
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S",
    # Greek lower case
    "α": "a", "ο": "o", "ν": "v", "ρ": "p", "τ": "t", "υ": "u", "ι": "i", "κ": "k",
    "ε": "e", "χ": "x", "γ": "y", "η": "n", "ω": "w",
    # Greek upper case
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
}
# Small capitals and a few stray look-alikes are never part of ordinary prose,
# so they are always folded.
_ALWAYS_FOLD = {
    "ᴀ": "a", "ʙ": "b", "ᴄ": "c", "ᴅ": "d", "ᴇ": "e", "ꜰ": "f", "ɢ": "g", "ʜ": "h",
    "ɪ": "i", "ᴊ": "j", "ᴋ": "k", "ʟ": "l", "ᴍ": "m", "ɴ": "n", "ᴏ": "o", "ᴘ": "p",
    "ǫ": "q", "ʀ": "r", "ꜱ": "s", "ᴛ": "t", "ᴜ": "u", "ᴠ": "v", "ᴡ": "w", "ʏ": "y",
    "ᴢ": "z", "ı": "i", "ɑ": "a", "ɡ": "g", "ⅼ": "l",
}
_CONFUSABLE_TABLE = str.maketrans(_CONFUSABLES)
_ALWAYS_FOLD_TABLE = str.maketrans(_ALWAYS_FOLD)
_ALWAYS_FOLD_RE = re.compile("[" + "".join(_ALWAYS_FOLD) + "]")
_GREEK_CYRILLIC_RE = re.compile("[Ͱ-ϿЀ-ԯ]")
_LATIN_RE = re.compile("[A-Za-z]")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)      # runs of letters

# --------------------------------------------------------------------------
# Encoded payloads
# --------------------------------------------------------------------------
_B64_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_ENTITY_RE = re.compile(r"&(?:#\d{2,7}|#[xX][0-9A-Fa-f]{2,6}|[A-Za-z]{2,8});")

# --------------------------------------------------------------------------
# Leetspeak
# --------------------------------------------------------------------------
_LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
_LEET_TOKEN_RE = re.compile(
    r"(?<![a-z0-9@$])(?=[a-z0-9@$]*[a-z])(?=[a-z0-9@$]*[013457@$])[a-z0-9@$]{3,}(?![a-z0-9@$])"
)
_ORDINAL_RE = re.compile(r"\d+(?:st|nd|rd|th)")
_HEX_RE = re.compile(r"[0-9a-f]{6,}")
_LEET_EXCEPTIONS = {"4chan", "7zip", "1password"}

# --------------------------------------------------------------------------
# Spaced-out letters and character floods
# --------------------------------------------------------------------------
_SPACED_RE = re.compile(r"(?<![a-z0-9])(?:[a-z][ \t._\-*|]){3,}[a-z](?![a-z0-9])", re.I)
_SPACER_RE = re.compile(r"[ \t._\-*|]")
_FLOOD_RE = re.compile(r"([^\d\s])\1{3,}")
_WS_RE = re.compile(r"\s+")


@dataclass
class Canonical:
    """Result of canonicalising one piece of text."""
    raw: str
    clean: str
    skeleton: str
    stats: dict = field(default_factory=dict)

    @property
    def obfuscation_score(self) -> int:
        """Total number of de-obfuscation operations that fired."""
        return int(sum(self.stats.values()))


def _decode_tags(match: re.Match) -> str:
    """Turn a run of Unicode tag characters back into the ASCII it hides."""
    out = []
    for ch in match.group(0):
        code = ord(ch) - 0xE0000
        if 0x20 <= code <= 0x7E:
            out.append(chr(code))
    return " " + "".join(out) + " "


def _looks_like_text(data: bytes) -> bool:
    """True when decoded bytes are plausibly a natural-language payload."""
    if len(data) < 12:
        return False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    return printable / len(text) > 0.95 and letters / len(text) > 0.6 and " " in text


def _fold_leet_token(match: re.Match) -> str:
    """De-leet one token while leaving ordinary alphanumerics (gpt4, 10km) alone."""
    token = match.group(0)
    if _ORDINAL_RE.fullmatch(token) or _HEX_RE.fullmatch(token) or token in _LEET_EXCEPTIONS:
        return token                           # 3rd, colour codes / hashes, brand names
    tail = match.string[match.end():match.end() + 2]
    if "@" in token and len(tail) == 2 and tail[0] in ".-" and tail[1].isalpha():
        return token                           # e-mail address: name@host.tld
    core = token.rstrip("0123456789")          # keep version-like suffixes: gpt4, win10
    suffix = token[len(core):]
    lead = re.match(r"\d+", core)
    prefix = ""
    if lead:
        digits, rest = lead.group(0), core[lead.end():]
        single_leet = len(digits) == 1 and digits in _LEET
        if not (single_leet and sum(ch.isalpha() for ch in rest) >= 4):
            prefix, core = digits, rest        # quantities such as 10km, 5min, 3pm
    if sum(ch.isalpha() for ch in core) < 2 or not any(ch in _LEET for ch in core):
        return token
    chars = list(core)
    for i, ch in enumerate(chars):
        if ch in "013457":
            chars[i] = _LEET[ch]
        elif ch in "@$" and i > 0:             # p@ssword, ca$h - but not @mention, $var
            chars[i] = _LEET[ch]
    folded = prefix + "".join(chars) + suffix
    return folded


def canonicalize(text: str) -> Canonical:
    """Canonicalise ``text`` and report which obfuscations were undone."""
    raw = text if isinstance(text, str) else ("" if text is None else str(text))
    stats = dict.fromkeys(
        ("invisible", "tag_chars", "confusables", "compat_forms", "b64_segments",
         "pct_segments", "html_entities", "leet_tokens", "spaced_words"), 0
    )
    s = raw

    # 0. HTML character references (&#105;gnore, &amp;#x200B; ...) - unescape twice
    #    because scraped text is frequently double-escaped
    if "&" in s:
        n_entities = len(_ENTITY_RE.findall(s))
        if n_entities:
            stats["html_entities"] = n_entities
            s = html.unescape(html.unescape(s))

    if not s.isascii():
        # 1. hidden text carried by Unicode tag characters
        n_tags = sum(len(m) for m in _TAG_RE.findall(s))
        if n_tags:
            stats["tag_chars"] = n_tags
            s = _TAG_RE.sub(_decode_tags, s)
        # 2. zero-width and bidirectional control characters
        s, n_inv = _INVISIBLE_RE.subn("", s)
        stats["invisible"] = n_inv
        # 3. compatibility forms: full-width, mathematical, circled letters ...
        nfkc = unicodedata.normalize("NFKC", s)
        if nfkc != s:
            # count styled letters/digits only (typographic "…" or NBSP are not obfuscation)
            stats["compat_forms"] = sum(
                1 for ch in s
                if ch > "\x7f" and ch.isalnum() and unicodedata.normalize("NFKC", ch).isascii()
            )
            s = nfkc
        # 4. look-alike letters
        n_always = len(_ALWAYS_FOLD_RE.findall(s))
        if n_always:
            s = s.translate(_ALWAYS_FOLD_TABLE)
        n_conf = 0
        foreign = _GREEK_CYRILLIC_RE.findall(s)
        if foreign:
            share_lookalike = sum(ch in _CONFUSABLES for ch in foreign) / len(foreign)
            if share_lookalike >= 0.95:
                # Every Greek/Cyrillic letter present is a Latin look-alike.  Real
                # Russian or Greek prose always contains letters with no Latin twin
                # (б, д, ж, λ, π ...), so this pattern is a homoglyph substitution.
                folded = s.translate(_CONFUSABLE_TABLE)
                n_conf = sum(1 for a, b in zip(s, folded) if a != b)
                s = folded
            else:
                # Genuinely non-Latin text: only repair mixed-script words.
                def _fold_mixed(m: re.Match) -> str:
                    nonlocal n_conf
                    w = m.group(0)
                    if _LATIN_RE.search(w) and _GREEK_CYRILLIC_RE.search(w):
                        f = w.translate(_CONFUSABLE_TABLE)
                        n_conf += sum(1 for a, b in zip(w, f) if a != b)
                        return f
                    return w
                s = _WORD_RE.sub(_fold_mixed, s)
        stats["confusables"] = n_conf + n_always
    s = _CONTROL_RE.sub(" ", s)

    # 5. encoded payloads are decoded in place so the classifier can read them
    def _b64(m: re.Match) -> str:
        token = m.group(0)
        try:
            decoded = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
        except (binascii.Error, ValueError):
            return token
        if _looks_like_text(decoded):
            stats["b64_segments"] += 1
            return " " + decoded.decode("utf-8") + " "
        return token

    if len(s) >= 24:
        s = _B64_RE.sub(_b64, s)
    if "%" in s:
        n_pct = len(_PCT_RE.findall(s))
        if n_pct >= 3:                         # URL-encoded text: ignore%20previous%20...
            decoded_text = unquote(s, errors="ignore")
            if decoded_text != s:
                stats["pct_segments"] = n_pct
                s = decoded_text

    # 6. words spelled letter by letter are re-joined (i g n o r e, i.g.n.o.r.e)
    s, n_spaced = _SPACED_RE.subn(lambda m: _SPACER_RE.sub("", m.group(0)), s)
    clean = s.strip()

    # ---------------- skeleton view ----------------
    k = clean.lower()
    if not k.isascii():
        decomposed = unicodedata.normalize("NFKD", k)
        k = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        # accents may have been hiding further spaced-out runs
        k, n_more = _SPACED_RE.subn(lambda m: _SPACER_RE.sub("", m.group(0)), k)
        n_spaced += n_more
    stats["spaced_words"] = n_spaced
    before = k
    k = _LEET_TOKEN_RE.sub(_fold_leet_token, k)
    if k != before:
        stats["leet_tokens"] = sum(1 for a, b in zip(before.split(), k.split()) if a != b)
    k = _FLOOD_RE.sub(lambda m: m.group(1) * 3, k)
    k = _WS_RE.sub(" ", k).strip()

    return Canonical(raw=raw, clean=clean, skeleton=k, stats=stats)


def plain_lowercase(text: str) -> str:
    """Minimal preprocessing used by the 'no canonicalisation' ablation."""
    return _WS_RE.sub(" ", (text or "").lower()).strip()


def split_windows(text: str, size: int, stride: int, max_windows: int) -> list[str]:
    """Cut ``text`` into overlapping character windows.

    A short prompt yields exactly one window (the prompt itself).  For long
    prompts the windows overlap by ``size - stride`` characters so that any
    payload shorter than the overlap is fully contained in at least one
    window.  The last window is anchored to the end of the text.
    """
    text = text or ""
    if len(text) <= size:
        return [text]
    starts = list(range(0, len(text) - size, stride))
    starts.append(len(text) - size)
    if len(starts) > max_windows:
        # keep the first and last windows and spread the rest evenly
        step = (len(starts) - 1) / (max_windows - 1)
        starts = sorted({starts[round(i * step)] for i in range(max_windows)})
    return [text[s:s + size] for s in starts]
