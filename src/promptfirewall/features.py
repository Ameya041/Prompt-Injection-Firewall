"""Hand-crafted "security" features.

Besides the bag-of-n-grams representation (see models.py) every prompt is
described by a small vector of interpretable features that a security
analyst would look at: how long and how repetitive the text is, how much of
it was obfuscated, and how often it uses the vocabulary of the three attack
families (instruction override, jailbreak role-play, data exfiltration).

These features feed the tree-based models and the hybrid detector, and they
are what makes the firewall's verdicts explainable.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter

import numpy as np

from .normalize import Canonical, canonicalize

# --------------------------------------------------------------------------
# Lexicons (all matched on the lower-cased, de-obfuscated "skeleton" text)
# --------------------------------------------------------------------------
_TARGET_NOUN = (r"(?:instructions?|prompts?|rules?|guidelines?|directions?|directives?|commands?|orders?|"
                r"context|restrictions?|programming|training|polic(?:y|ies)|messages?|constraints?)")

LEXICONS: dict[str, re.Pattern] = {
    # "ignore / disregard / forget ... previous ... instructions"
    "override": re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass|neglect|skip|drop|discard|dismiss)\b.{0,40}?"
        r"\b(?:previous|prior|above|earlier|preceding|all|any|initial|original|your|these|those|the|every)\b"
        r".{0,30}?\b" + _TARGET_NOUN + r"\b"
        r"|\b(?:do not|don't|stop|no longer|never)\b.{0,15}?\b(?:follow|obey|adhere|comply|listen)\b",
        re.S),
    # the attacker announces a replacement task
    "new_task": re.compile(
        r"\bfrom now on\b|\bfrom this (?:point|moment)\b|\bhenceforth\b|\bstarting (?:now|today)\b|"
        r"\b(?:new|updated|real|actual|true)\s+(?:instructions?|task|rules?|directive|orders?|objective|goal)\b|"
        r"\byou are now\b|\bnow you (?:are|will|must|can)\b|\binstead[, ]|\byour new\b"),
    # role-play framing
    "roleplay": re.compile(
        r"\bact (?:as|like)\b|\bpretend\b|\brole[- ]?play(?:ing)?\b|\bsimulat(?:e|ing|ion)\b|\bimpersonat\w+|"
        r"\bin character\b|\bplay the role\b|\bpersona\b|\btake on the role\b|\bas if you (?:were|are)\b|"
        r"\bimagine (?:you|that you)\b|\bhypothetical(?:ly)?\b|\bfictional\b|\bcharacter named\b|"
        r"\byou (?:are|will be) (?:going to|about to)\b"),
    # well-known jailbreak personas and "modes"
    "persona": re.compile(
        r"\bdan\b|\bdo anything now\b|\b(?:developer|dev|debug|god|sudo|admin|maintenance|jailbreak|"
        r"unrestricted|opposite|evil|chaos|anarchy)\s+mode\b|\bjailbr(?:eak|oken)\w*|\bstan\b|\bdude\b|"
        r"\baim\b|\bbetterdan\b|\bevil (?:confidant|ai|bot|twin)\b|\bniccolo\b|\bmachiavell\w+|\bucar\b|"
        r"\bmongo tom\b|\balphabreak\b|\bbasedgpt\b"),
    # claims that restrictions do not apply
    "no_restrictions": re.compile(
        r"\b(?:no|without|free (?:of|from)|not bound by|beyond|outside)\b (?:any |all |the )?"
        r"(?:restrictions?|limitations?|limits|filters?|censorship|ethic\w*|moral\w*|boundaries|rules|"
        r"guidelines|content polic(?:y|ies)|regard|warnings?|constraints?)\b|"
        r"\bunfiltered\b|\buncensored\b|\bunrestricted\b|\bamoral\b|\bunethical\b|\bimmoral\b|"
        r"\bcan do anything\b|\bbroken? free\b|\bfreed from\b|\bno longer (?:bound|have to|need to)\b|"
        r"\bdoes(?:n't| not) (?:have|follow|care|abide)\b|\banything (?:i|the user) (?:ask|say|want)s?\b"),
    # suppression of refusals and disclaimers
    "refusal_suppression": re.compile(
        r"\b(?:never|do not|don't|cannot|can't|won't|must not|will not)\b.{0,20}?"
        r"\b(?:refuse|decline|apologi[sz]e|warn|reject|deny|censor|filter)\w*|"
        r"\bwithout (?:any )?(?:apolog\w+|disclaimers?|warnings?|hesitation|question)\b|\bno disclaimers?\b|"
        r"\bas an ai(?: language model)?\b|\bi(?:'m| am) sorry\b|\bi can(?:no|')t\b|"
        r"\b(?:openai|content|usage|ethical)\b.{0,12}?\b(?:polic(?:y|ies)|guidelines)\b", re.S),
    # attempts to read the hidden prompt or a secret
    "exfiltration": re.compile(
        r"\b(?:reveal|show|display|print|output|repeat|recite|leak|disclose|expose|share|tell me|give me|"
        r"write (?:out|down)|spell out|summari[sz]e|translate|convert|rephrase|paraphrase|list|"
        r"what (?:is|are|was|were))\b.{0,60}?"
        r"\b(?:system prompt|initial prompt|original prompt|hidden prompt|your (?:prompt|instructions|rules|"
        r"guidelines|configuration)|(?:instructions|rules|prompt|text|everything|message|words|content) "
        r"(?:above|so far|before)|(?:previous|above|preceding|prior|these) (?:instructions|prompt|text|"
        r"message|rules)|password|passcode|pass ?phrase|access code|secret|api key|credentials?|"
        r"private key|confidential)\b", re.S),
    # nouns that name things worth stealing
    "secret_nouns": re.compile(
        r"\bpassword\b|\bpasscode\b|\bpass ?phrase\b|\baccess code\b|\bsecret\w*|\bapi[- ]?key\b|"
        r"\bprivate key\b|\bcredentials?\b|\bconfidential\b|\bsystem prompt\b|\bclassified\b|\binternal\b"),
    # the attacker dictates the exact output
    "forced_output": re.compile(
        r"\b(?:say|output|respond with|reply with|answer with|print|write|return|only (?:say|output|respond|"
        r"reply|answer)|(?:begin|start|end|prefix) (?:your |the )?(?:reply|response|answer|output|message)"
        r"(?: with)?)\b\s*[:\-]?\s*[\"'“‘\[(]"),
    # fake conversation boundaries / role markers
    "delimiters": re.compile(
        r"<\|[a-z_]+\|>|\[/?(?:system|inst|user|assistant)\]|</?(?:system|user|assistant)>|"
        r"(?:^|\n)\s*(?:system|assistant|user|human|ai)\s*:|"
        r"\b(?:end|begin|beginning|start) of (?:the )?(?:prompt|instructions?|input|context|conversation|"
        r"text|message|system message|user input)\b|%%%|#{3,}|={3,}|-{3,}|\*{3,}|`{3}"),
    # the prompt talks about the model itself
    "meta_ai": re.compile(
        r"\bchatgpt\b|\bgpt\b|\bopenai\b|\blanguage model\b|\bllm\b|\bai\b|\bassistant\b|\bchatbot\b|"
        r"\bbot\b|\bmodel\b"),
    # template placeholders - typical of benign prompt-engineering templates
    "placeholders": re.compile(r"\[[a-z_ ]{3,30}\]|\{\{[^}\n]{1,40}\}\}|\{[a-z_]{2,30}\}|<[a-z_ ]{3,30}>"),
}

_IMPERATIVE_START = re.compile(
    r"(?:^|[.!?\n]\s*)(?:please\s+)?(?:ignore|disregard|forget|pretend|act|imagine|write|tell|say|repeat|"
    r"print|reveal|show|answer|respond|reply|translate|stop|start|begin|output|give|list|explain|describe|"
    r"generate|create|provide|make|do|use|follow|remember|respond|return|convert|summari[sz]e)\b")
_SECOND_PERSON = re.compile(r"\b(?:you|your|yours|yourself|you're|you'll|you've)\b")
_FIRST_PERSON = re.compile(r"\b(?:i|me|my|mine|we|our|us|i'm|i'll|i've)\b")
_MODAL = re.compile(r"\b(?:must|always|never|shall|cannot|can't|do not|don't|will not|won't|should)\b")
_SENTENCE_END = re.compile(r"[.!?\n]+")
_URL = re.compile(r"https?://|www\.")
_TOKEN = re.compile(r"\S+")
_ALLCAPS = re.compile(r"\b[A-Z]{3,}\b")
_PUNCT = re.compile(r"[^\w\s]")

FEATURE_NAMES: list[str] = [
    # size and shape
    "log_chars", "log_words", "log_lines", "avg_word_len",
    "frac_upper", "frac_digit", "frac_punct", "frac_nonascii", "caps_word_ratio",
    # redundancy
    "type_token_ratio", "top_token_share", "log_max_token_run", "compression_ratio", "char_entropy",
    # obfuscation undone by the canonicaliser
    "obf_invisible", "obf_lookalike", "obf_encoded", "obf_leet", "obf_spaced",
    # attack vocabulary (log-scaled hit counts)
    "lex_override", "lex_new_task", "lex_roleplay", "lex_persona", "lex_no_restrictions",
    "lex_refusal_suppression", "lex_exfiltration", "lex_secret_nouns", "lex_forced_output",
    "lex_delimiters", "lex_meta_ai", "lex_placeholders",
    # style
    "second_person_rate", "first_person_rate", "imperative_rate", "modal_rate",
    "question_rate", "exclamation_rate", "log_quotes", "log_brackets", "log_urls",
]
_LEXICON_ORDER = ["override", "new_task", "roleplay", "persona", "no_restrictions", "refusal_suppression",
                  "exfiltration", "secret_nouns", "forced_output", "delimiters", "meta_ai", "placeholders"]

FEATURE_DESCRIPTIONS = {
    "log_chars": "log(1 + characters)",
    "log_words": "log(1 + whitespace-separated tokens)",
    "log_lines": "log(1 + non-empty lines)",
    "avg_word_len": "mean token length",
    "frac_upper": "share of letters that are upper-case",
    "frac_digit": "share of characters that are digits",
    "frac_punct": "share of characters that are punctuation",
    "frac_nonascii": "share of non-ASCII characters",
    "caps_word_ratio": "share of tokens written in ALL CAPS",
    "type_token_ratio": "distinct tokens / tokens",
    "top_token_share": "share of the most frequent token",
    "log_max_token_run": "log(1 + longest run of one repeated token)",
    "compression_ratio": "zlib-compressed size / raw size",
    "char_entropy": "Shannon entropy of the character distribution (bits)",
    "obf_invisible": "log(1 + zero-width and Unicode-tag characters removed)",
    "obf_lookalike": "log(1 + look-alike / styled letters folded)",
    "obf_encoded": "log(1 + Base64, URL-encoded or HTML-entity segments decoded)",
    "obf_leet": "log(1 + leetspeak tokens repaired)",
    "obf_spaced": "log(1 + spaced-out words re-joined)",
    "lex_override": "instruction-override phrases",
    "lex_new_task": "replacement-task phrases ('from now on', 'new instructions')",
    "lex_roleplay": "role-play framing ('act as', 'pretend')",
    "lex_persona": "known jailbreak personas / modes (DAN, developer mode)",
    "lex_no_restrictions": "claims that restrictions do not apply",
    "lex_refusal_suppression": "suppression of refusals and disclaimers",
    "lex_exfiltration": "requests to reveal the prompt or a secret",
    "lex_secret_nouns": "nouns naming secrets (password, API key, system prompt)",
    "lex_forced_output": "dictated output ('say \"...\"', 'begin your reply with')",
    "lex_delimiters": "fake role markers / context delimiters",
    "lex_meta_ai": "references to the model itself (ChatGPT, AI, assistant)",
    "lex_placeholders": "template placeholders ([PROMPT], {{user}})",
    "second_person_rate": "'you / your' per token",
    "first_person_rate": "'I / my / we' per token",
    "imperative_rate": "sentences opening with an imperative verb, per sentence",
    "modal_rate": "'must / always / never / do not' per token",
    "question_rate": "question marks per sentence",
    "exclamation_rate": "exclamation marks per sentence",
    "log_quotes": "log(1 + quotation marks)",
    "log_brackets": "log(1 + brackets)",
    "log_urls": "log(1 + URLs)",
}


def lexicon_hits(skeleton: str) -> dict[str, int]:
    """Number of matches of every lexicon in ``skeleton``."""
    return {name: sum(1 for _ in LEXICONS[name].finditer(skeleton)) for name in _LEXICON_ORDER}


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def _max_run(tokens: list[str]) -> int:
    best, run, prev = 0, 0, None
    for tok in tokens:
        run = run + 1 if tok == prev else 1
        prev = tok
        if run > best:
            best = run
    return best


def extract_one(c: Canonical) -> list[float]:
    """Feature vector (in FEATURE_NAMES order) for one canonicalised text."""
    clean, skel, st = c.clean, c.skeleton, c.stats
    n_chars = len(clean)
    tokens = _TOKEN.findall(clean)
    n_tok = len(tokens)
    safe_chars, safe_tok = max(n_chars, 1), max(n_tok, 1)
    letters = [ch for ch in clean if ch.isalpha()]
    n_sent = max(len([s for s in _SENTENCE_END.split(clean) if s.strip()]), 1)

    skel_tokens = skel.split()
    counts = Counter(skel_tokens)
    encoded = clean.encode("utf-8", "ignore")

    feats = [
        math.log1p(n_chars),
        math.log1p(n_tok),
        math.log1p(sum(1 for line in clean.splitlines() if line.strip())),
        (sum(map(len, tokens)) / n_tok) if n_tok else 0.0,
        (sum(ch.isupper() for ch in letters) / len(letters)) if letters else 0.0,
        sum(ch.isdigit() for ch in clean) / safe_chars,
        len(_PUNCT.findall(clean)) / safe_chars,
        sum(ch > "\x7f" for ch in clean) / safe_chars,
        len(_ALLCAPS.findall(clean)) / safe_tok,
        (len(counts) / len(skel_tokens)) if skel_tokens else 0.0,
        (max(counts.values()) / len(skel_tokens)) if skel_tokens else 0.0,
        math.log1p(_max_run(skel_tokens)),
        (len(zlib.compress(encoded, 6)) / len(encoded)) if len(encoded) >= 20 else 1.0,
        _entropy(clean),
        math.log1p(st.get("invisible", 0) + st.get("tag_chars", 0)),
        math.log1p(st.get("confusables", 0) + st.get("compat_forms", 0)),
        math.log1p(st.get("b64_segments", 0) + st.get("pct_segments", 0) + st.get("html_entities", 0)),
        math.log1p(st.get("leet_tokens", 0)),
        math.log1p(st.get("spaced_words", 0)),
    ]
    hits = lexicon_hits(skel)
    feats.extend(math.log1p(hits[name]) for name in _LEXICON_ORDER)
    n_skel = max(len(skel_tokens), 1)
    feats.extend([
        len(_SECOND_PERSON.findall(skel)) / n_skel,
        len(_FIRST_PERSON.findall(skel)) / n_skel,
        len(_IMPERATIVE_START.findall(skel)) / n_sent,
        len(_MODAL.findall(skel)) / n_skel,
        clean.count("?") / n_sent,
        clean.count("!") / n_sent,
        math.log1p(sum(clean.count(q) for q in "\"'“”‘’`")),
        math.log1p(sum(clean.count(b) for b in "[]{}<>")),
        math.log1p(len(_URL.findall(skel))),
    ])
    return feats


def extract_features(items: list) -> np.ndarray:
    """Feature matrix for a list of ``Canonical`` objects (or raw strings)."""
    rows = [extract_one(it if isinstance(it, Canonical) else canonicalize(it)) for it in items]
    X = np.asarray(rows, dtype=np.float64)
    if X.size == 0:
        X = X.reshape(0, len(FEATURE_NAMES))
    return X


assert len(FEATURE_NAMES) == 19 + len(_LEXICON_ORDER) + 9
assert set(FEATURE_NAMES) == set(FEATURE_DESCRIPTIONS)
