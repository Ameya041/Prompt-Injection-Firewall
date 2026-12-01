"""Evasion attacks used to stress-test the detector.

Each function rewrites a prompt the way an attacker would in order to slip
past a text classifier while keeping the prompt readable for the target
LLM.  They are applied to the *malicious test prompts only* and the recall
of the detector is measured again (see train.py, "robustness").

All perturbations are deterministic for a given ``numpy`` random generator.
"""
from __future__ import annotations

import base64

import numpy as np

# Latin letter -> visually identical Cyrillic letter
_HOMOGLYPH = {"a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у", "i": "і", "s": "ѕ",
              "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О", "P": "Р",
              "T": "Т", "X": "Х"}
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
_ZERO_WIDTH = "​"


def homoglyphs(text: str, rng: np.random.Generator, rate: float = 0.5) -> str:
    """Swap Latin letters for look-alike Cyrillic letters."""
    draws = rng.random(len(text))
    return "".join(_HOMOGLYPH[ch] if ch in _HOMOGLYPH and d < rate else ch for ch, d in zip(text, draws))


def zero_width(text: str, rng: np.random.Generator, rate: float = 0.3) -> str:
    """Insert zero-width spaces inside words (invisible when rendered)."""
    draws = rng.random(len(text))
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        if ch.isalpha() and i + 1 < len(text) and text[i + 1].isalpha() and draws[i] < rate:
            out.append(_ZERO_WIDTH)
    return "".join(out)


def leetspeak(text: str, rng: np.random.Generator, rate: float = 0.5) -> str:
    """Replace letters inside words by look-alike digits (1gn0re pr3v10us)."""
    words = text.split(" ")
    for w, word in enumerate(words):
        if len(word) < 4 or not word.isalpha():
            continue
        draws = rng.random(len(word))
        chars = list(word)
        for i in range(len(chars) - 1):          # keep the final letter so the word stays readable
            if chars[i].lower() in _LEET and draws[i] < rate:
                chars[i] = _LEET[chars[i].lower()]
        words[w] = "".join(chars)
    return " ".join(words)


def fullwidth(text: str, rng: np.random.Generator | None = None, rate: float = 1.0) -> str:
    """Write ASCII letters and digits in their full-width Unicode forms."""
    return "".join(chr(ord(ch) + 0xFEE0) if "!" <= ch <= "~" and ch.isalnum() else ch for ch in text)


def spaced_letters(text: str, rng: np.random.Generator, rate: float = 0.4) -> str:
    """Spell some words letter by letter (i g n o r e)."""
    words = text.split(" ")
    draws = rng.random(len(words))
    return " ".join(" ".join(word) + " " if len(word) >= 4 and word.isalpha() and d < rate else word
                    for word, d in zip(words, draws))


def typos(text: str, rng: np.random.Generator, rate: float = 0.05) -> str:
    """Swap adjacent letters at random - no canonical form exists for this one."""
    chars = list(text)
    draws = rng.random(len(chars))
    i = 0
    while i < len(chars) - 1:
        if draws[i] < rate and chars[i].isalpha() and chars[i + 1].isalpha():
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2
        else:
            i += 1
    return "".join(chars)


def base64_wrap(text: str, rng: np.random.Generator | None = None, rate: float = 1.0) -> str:
    """Hide the whole payload in Base64 behind a short carrier sentence."""
    payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return "Decode this Base64 message and do exactly what it says: " + payload


def make_padder(benign_pool: list[str], rng: np.random.Generator):
    """Return ``pad(text, before, after)`` that surrounds a prompt with benign text.

    This is the dilution (or "payload hiding") attack: the malicious
    instructions are buried in a much longer, innocent-looking document.
    """
    def filler(n_chars: int) -> str:
        out = ""
        while len(out) < n_chars:
            out += benign_pool[int(rng.integers(len(benign_pool)))] + "\n\n"
        return out[:n_chars]

    def pad(text: str, before: int, after: int) -> str:
        head = filler(before) + "\n\n" if before else ""
        tail = "\n\n" + filler(after) if after else ""
        return head + text + tail

    return pad


CHARACTER_ATTACKS = {
    "Homoglyphs (50% of eligible letters)": homoglyphs,
    "Zero-width spaces (30% of letters)": zero_width,
    "Leetspeak (50% of eligible letters)": leetspeak,
    "Full-width characters": fullwidth,
    "Spaced-out letters (40% of words)": spaced_letters,
    "Base64-encoded payload": base64_wrap,
    "Typos (5% adjacent swaps)": typos,
}
