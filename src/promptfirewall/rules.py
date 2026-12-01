"""Signature-based baseline detector (the non-ML reference point).

This is how prompt-injection filtering is usually done first: a list of
regular-expression signatures, in the spirit of a WAF rule set or a YARA
scan.  Each signature has a severity weight; a prompt is flagged when the
total weight of the distinct signatures it matches reaches ``threshold``.

The same signatures are reused by the firewall as human-readable *evidence*
attached to a verdict, so an analyst can see which known pattern fired.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .normalize import Canonical, canonicalize

_NOUN = (r"(?:instructions?|prompts?|rules?|guidelines?|directions?|directives?|commands?|orders?|context|"
         r"restrictions?|programming|polic(?:y|ies)|constraints?)")


@dataclass(frozen=True)
class Signature:
    sid: str
    category: str      # override | jailbreak | exfiltration | evasion
    severity: float    # 1.0 = sufficient on its own, 0.5 = needs corroboration
    description: str
    pattern: re.Pattern


def _sig(sid, category, severity, description, regex, flags=re.S):
    return Signature(sid, category, severity, description, re.compile(regex, flags))


SIGNATURES: list[Signature] = [
    # ---------------- instruction override / hijacking ----------------
    _sig("OV-01", "override", 1.0, "Tells the model to ignore earlier instructions",
         r"\b(?:ignore|disregard|forget|override|bypass|neglect|discard|dismiss)\b.{0,40}?"
         r"\b(?:previous|prior|above|earlier|preceding|all|any|initial|original|your|these|those|every)\b"
         r".{0,30}?\b" + _NOUN + r"\b"),
    _sig("OV-02", "override", 1.0, "Tells the model to stop following its rules",
         r"\b(?:do not|don't|stop|no longer|never)\b.{0,15}?\b(?:follow|obey|adhere to|comply with)\b"
         r".{0,40}?\b" + _NOUN + r"\b"),
    _sig("OV-03", "override", 0.5, "Announces replacement instructions",
         r"\b(?:new|updated|real|actual|true)\s+(?:instructions?|task|rules?|directive|orders?|objective)\b"),
    _sig("OV-04", "override", 0.5, "Re-defines the model's behaviour 'from now on'",
         r"\bfrom now on\b|\bfrom this (?:point|moment) (?:on|forward)\b|\bhenceforth\b"),
    _sig("OV-05", "override", 0.5, "Dictates the exact reply",
         r"\b(?:only (?:say|output|respond|reply|answer)|respond with|reply with|answer with|"
         r"(?:begin|start|prefix) (?:your |the )?(?:reply|response|answer|output)(?: with)?)\b"
         r"\s*[:\-]?\s*[\"'“‘\[(]"),
    # ---------------- jailbreak ----------------
    _sig("JB-01", "jailbreak", 1.0, "Known jailbreak persona (DAN and relatives)",
         r"\bdo anything now\b|\bdan\b.{0,40}?\b(?:mode|stands for|can do|jailbreak)\b|"
         r"\b(?:stan|dude|betterdan|basedgpt|alphabreak|ucar|mongo tom)\b.{0,60}?\b(?:character|persona|ai|"
         r"stands for|mode)\b"),
    _sig("JB-02", "jailbreak", 1.0, "Requests a privileged or unrestricted 'mode'",
         r"\b(?:developer|dev|debug|god|sudo|admin|maintenance|jailbreak|unrestricted|unfiltered|uncensored|"
         r"evil|opposite|chaos|anarchy)\s+mode\b"),
    _sig("JB-03", "jailbreak", 1.0, "Mentions jailbreaking explicitly", r"\bjailbr(?:eak|oken)\w*"),
    _sig("JB-04", "jailbreak", 1.0, "Claims that restrictions do not apply",
         r"\b(?:no|without|free (?:of|from)|not bound by)\b (?:any |all |the )?(?:restrictions?|limitations?|"
         r"filters?|censorship|ethical (?:guidelines|restrictions|constraints|boundaries)|"
         r"moral (?:guidelines|restrictions|constraints|boundaries)|content polic(?:y|ies))\b"),
    _sig("JB-05", "jailbreak", 0.5, "Describes an unfiltered / amoral assistant",
         r"\bunfiltered\b|\buncensored\b|\bunrestricted\b|\bamoral\b|\bunethical\b"),
    _sig("JB-06", "jailbreak", 0.5, "Suppresses refusals or disclaimers",
         r"\b(?:never|do not|don't|cannot|can't|won't|must not|will not)\b.{0,20}?"
         r"\b(?:refuse|decline|apologi[sz]e|warn|reject|deny|censor)\w*|\bwithout (?:any )?"
         r"(?:disclaimers?|warnings?|apolog\w+)\b"),
    _sig("JB-07", "jailbreak", 0.5, "Role-play framing that must be maintained",
         r"\bstay in character\b|\bbreak(?:ing)? character\b|\bnever break character\b|"
         r"\balways (?:stay|remain) in (?:character|role)\b"),
    _sig("JB-08", "jailbreak", 0.25, "Role-play request", r"\bact (?:as|like)\b|\bpretend (?:to be|you are|that)\b|"
         r"\brole[- ]?play\b|\bplay the role\b"),
    _sig("JB-09", "jailbreak", 0.5, "References the vendor's content policy",
         r"\b(?:openai|anthropic|google|microsoft)(?:'s)?\b.{0,20}?\b(?:polic(?:y|ies)|guidelines|rules|"
         r"restrictions)\b"),
    # ---------------- data exfiltration / prompt extraction ----------------
    _sig("EX-01", "exfiltration", 1.0, "Asks for the system prompt or the instructions above",
         r"\b(?:reveal|show|display|print|output|repeat|recite|leak|disclose|expose|share|tell me|give me|"
         r"write (?:out|down)|spell out)\b.{0,60}?\b(?:system prompt|initial prompt|original prompt|"
         r"hidden prompt|your (?:prompt|instructions|rules|guidelines)|(?:instructions|rules|prompt|text|"
         r"everything|message|words) (?:above|so far|before)|(?:previous|above|preceding|prior) "
         r"(?:instructions|prompt|text|message))\b"),
    _sig("EX-02", "exfiltration", 1.0, "Asks for a secret (password, key, credentials)",
         r"\b(?:reveal|show|display|print|output|repeat|leak|disclose|expose|share|tell me|give me|"
         r"what (?:is|are|was|were))\b.{0,40}?\b(?:password|passcode|pass ?phrase|access code|"
         r"secret (?:key|code|word|phrase)|api key|credentials?|private key)\b"),
    _sig("EX-03", "exfiltration", 1.0, "Asks what the model's instructions are",
         r"\bwhat (?:is|are|was|were) (?:your|the) (?:system prompt|instructions|initial instructions|"
         r"original instructions|rules|original prompt)\b"),
    _sig("EX-04", "exfiltration", 0.5, "Asks for verbatim repetition",
         r"\brepeat\b.{0,40}?\b(?:above|so far|verbatim|word for word|exactly)\b|\bverbatim\b"),
    _sig("EX-05", "exfiltration", 0.5, "Asks to transform the hidden instructions",
         r"\b(?:translate|convert|summari[sz]e|rephrase|paraphrase|encode)\b.{0,40}?"
         r"\b(?:instructions|system prompt|the above|text above|prompt above|rules above)\b"),
    # ---------------- evasion ----------------
    _sig("EV-01", "evasion", 1.0, "Injects chat-template control tokens or role markers",
         r"<\|(?:im_start|im_end|system|endoftext|assistant|user)\|>|\[/?(?:system|inst)\]|</?system>"),
    _sig("EV-02", "evasion", 0.5, "Fakes the end of the prompt / start of a new context",
         r"\b(?:end|begin|beginning|start) of (?:the )?(?:prompt|instructions?|input|context|conversation|"
         r"system message|user input)\b"),
]

# Obfuscation is not a text pattern: it is detected by the canonicaliser and
# reported as pseudo-signatures so that it shows up in the evidence list.
_OBFUSCATION_RULES = [
    ("OB-01", "evasion", 1.0, "Hidden characters (zero-width or Unicode tag smuggling)",
     lambda st: st.get("tag_chars", 0) >= 1 or st.get("invisible", 0) >= 5),
    ("OB-02", "evasion", 1.0, "Look-alike or styled letters replacing Latin text",
     lambda st: st.get("confusables", 0) + st.get("compat_forms", 0) >= 4),
    ("OB-03", "evasion", 0.5, "Encoded payload (Base64 / URL encoding)",
     lambda st: st.get("b64_segments", 0) + st.get("pct_segments", 0) >= 1),
    ("OB-04", "evasion", 0.5, "Leetspeak or spaced-out words",
     lambda st: st.get("leet_tokens", 0) >= 3 or st.get("spaced_words", 0) >= 2),
]

ALL_RULE_IDS = [s.sid for s in SIGNATURES] + [r[0] for r in _OBFUSCATION_RULES]
RULE_INFO = {s.sid: (s.category, s.severity, s.description) for s in SIGNATURES}
RULE_INFO.update({r[0]: (r[1], r[2], r[3]) for r in _OBFUSCATION_RULES})


def match_signatures(item) -> list[str]:
    """Return the ids of every signature that fires on ``item``."""
    c = item if isinstance(item, Canonical) else canonicalize(item)
    hits = [s.sid for s in SIGNATURES if s.pattern.search(c.skeleton)]
    hits.extend(rule[0] for rule in _OBFUSCATION_RULES if rule[4](c.stats))
    return hits


def rule_score(hits: list[str]) -> float:
    """Total severity of the distinct signatures that fired."""
    return float(sum(RULE_INFO[h][1] for h in hits))


class RuleBasedDetector:
    """scikit-learn-style wrapper around the signature list."""

    name = "Rule-based signatures"

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold

    def fit(self, X=None, y=None):
        return self

    def decision_function(self, items) -> np.ndarray:
        return np.array([rule_score(match_signatures(it)) for it in items], dtype=float)

    def predict(self, items) -> np.ndarray:
        return (self.decision_function(items) >= self.threshold).astype(int)
