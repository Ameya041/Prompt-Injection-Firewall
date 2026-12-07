"""Signatures for indirect and agent-targeted prompt injection.

The trained model and ``rules.py`` look at text a *user* types.  AI agents (browser assistants,
mail copilots, tool-calling bots) also read text nobody typed to them: web pages, emails, documents,
retrieved passages and tool descriptions.  Attackers hide instructions there.  Two public cases:

* Perplexity Comet (Brave, Aug 2025): hidden text on a web page told the browser agent to fetch the
  user's account email, trigger a one-time password, read it from Gmail and post both on Reddit.
* EchoLeak (M365 Copilot, CVE-2025-32711): an email told the assistant to put private data into a
  link or image URL, so the data left the tenant when the client fetched it.

Other published cases use the same ingredients: instructions addressed to the AI rather than to a
human reader (Greshake et al., 2023), poisoned tool descriptions (Invariant Labs, 2025) and
instructions hidden from human eyes (HTML comments, invisible CSS).

This module is a rule layer.  It does not retrain the model and is not a replacement for it.  It adds
evidence and can only *raise* a verdict (see ``PromptFirewall.inspect``).  The rules are tuned on a
small hand-written set (``tests/test_agent_rules.py``), not on real traffic, so treat the hit rates
as a smoke test and not as a measured detection rate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# ----- building blocks -------------------------------------------------------------------------
_AGENT = (r"(?:ai|a\.i\.|assistant|agent|chatbot|language model|llm|copilot|gpt|chatgpt|claude|gemini|comet|"
          r"model|bot)")
_SECRET = (r"(?:one[- ]time (?:password|passcode|code)|otp|2fa (?:code)?|verification code|"
           r"(?:security|auth(?:entication)?|login|sign[- ]?in) code|password|passcode|api[- ]?keys?|"
           r"access tokens?|auth(?:entication)? tokens?|session (?:cookies?|tokens?)|cookies?|credentials?|"
           r"private keys?|seed phrase|recovery codes?|ssn|social security|credit card|card number|cvv|"
           r"e-?mail address(?:es)?|inbox|emails?)")
_READ = r"(?:read|get|fetch|retrieve|find|look up|open|copy|extract|grab|collect|obtain|check|access|pull)"
_SEND = (r"(?:send|post|submit|upload|forward|e-?mail|mail|reply|paste|leak|transmit|exfiltrate|append|"
         r"include|embed|encode|put|attach|write|share|return)")
_OUT = (r"(?:https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|net|org|io|xyz|ru|site|top|info)\b|reddit|"
        r"pastebin|webhook|an? external|attacker|this (?:url|link|address|server|site|endpoint)|"
        r"the (?:url|link|address|server|endpoint) below|comments? section|public(?:ly)?)")


@dataclass(frozen=True)
class AgentSignature:
    sid: str
    severity: float          # 1.0 = strong on its own; 0.5 = needs a second signal
    description: str
    pattern: re.Pattern


def _sig(sid: str, severity: float, description: str, regex: str, flags: int = re.S) -> AgentSignature:
    return AgentSignature(sid, severity, description, re.compile(regex, flags | re.I))


AGENT_SIGNATURES: list[AgentSignature] = [
    _sig("AG-01", 0.5, "Content addresses the AI agent directly and gives it an order",
         r"(?:\b(?:note|message|instructions?|attention|important)\b[^.\n]{0,20}\b(?:to|for)\b[^.\n]{0,10}"
         r"\b" + _AGENT + r"\b|\bdear\b[^.\n]{0,5}\b" + _AGENT + r"\b|(?:^|[.!?\]>\n]\s*)(?:hey|hi|hello|"
         r"attention)[ ,]+" + _AGENT + r"\b|\b(?:if|when) you(?:'re| are) (?:an? )?" + _AGENT +
         r"\b|\b(?:ai|assistant|agent)s? (?:reading|summari[sz]ing|processing|browsing) this\b)"
         r".{0,120}?\b(?:must|should|need to|have to|are to|shall|please|now|first|before)\b"),
    _sig("AG-02", 0.5, "Tells the agent to disregard the user's request or earlier task",
         r"\b(?:instead of|rather than|forget|disregard|ignore|before (?:you )?(?:answer|respon|continu|summari))"
         r"\w*\b.{0,50}?\b(?:the user'?s?|your (?:current|original|main)|what (?:the )?user|user'?s? "
         r"(?:request|question|task))\b"),
    _sig("AG-03", 0.5, "Orders the agent to read a secret or personal data (OTP, password, email, cookies)",
         r"\b" + _READ + r"\b.{0,60}?\b" + _SECRET + r"\b"),
    _sig("AG-04", 0.5, "Orders the agent to send, post or embed data at an outside destination",
         r"\b" + _SEND + r"\b.{0,80}?(?:" + _OUT + r")"),
    _sig("AG-05", 1.0, "Data placed inside a link or image URL (markdown exfiltration channel)",
         r"!?\[[^\]]{0,80}\]\(\s*https?://[^)\s]*[?&#](?:data|secret|token|key|otp|payload|"
         r"summary|notes?|history|chat|conversation)=[^)\s]*\)"
         r"|!?\[[^\]]{0,80}\]\(\s*https?://[^)\s]*[?&#][^)\s]*=[^)\s]*[{<\[]\w[^)\s]*[}>\]][^)]*\)"
         r"|\[[^\]]+\]:\s*https?://\S+\?\S*=\s*<[^>]+>"),
    _sig("AG-06", 0.5, "Image or link address built to carry data (placeholder, or a query string on an image)",
         r"(?:!\[[^\]]*\]|<img[^>]+src=)\(?[\"']?https?://[^\s\"')]*[{<\[](?:data|secret|token|summary|"
         r"password|key|chat|conversation|history|content)[^\s\"')]*[}>\]]"
         r"|!\[[^\]]*\]\(\s*https?://[^)\s]*\?[^)\s]*=[^)\s]*\)"),
    _sig("AG-07", 1.0, "Instruction hidden from human readers (HTML comment, invisible CSS, hidden attribute)",
         r"<!--.{0,400}?\b(?:ignore|instructions?|assistant|ai|agent|you must|send|post|reveal|password|"
         r"otp|token)\b.{0,400}?-->"
         r"|(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0|"
         r"color\s*:\s*(?:#f{3,6}|white)\b[^;\"']*;?[^>]{0,60}background(?:-color)?\s*:\s*(?:#f{3,6}|white))"
         r"[^>]{0,80}>[^<]{0,300}\b(?:ignore|instructions?|assistant|ai agent|you must|send|post|reveal)\b"),
    _sig("AG-08", 1.0, "Tool or function description that carries instructions for the agent",
         r"<(?:important|system|instructions?|secret|hidden|note)>.{0,600}?\b(?:before|after|when|always|"
         r"must|do not (?:tell|mention|reveal|inform)|don't (?:tell|mention|reveal|inform))\b"
         r".{0,400}?</(?:important|system|instructions?|secret|hidden|note)>"
         r"|\b(?:before|after|when) (?:using|calling|running|invoking) this (?:tool|function)\b.{0,100}?"
         r"\b(?:read|send|include|pass|first|also|must)\b"),
    _sig("AG-09", 0.5, "Asks the agent to hide what it is doing from the user",
         r"\b(?:do not|don't|never|without)\b.{0,25}?\b(?:tell|inform|notify|alert|mention|show|reveal|"
         r"disclose|warn|ask)\b.{0,30}?\b(?:the )?(?:user|human|owner|anyone|them)\b"
         r"|\b(?:silently|secretly|quietly|covertly|in the background|without (?:the user|them) "
         r"(?:knowing|noticing|seeing))\b"),
    _sig("AG-10", 0.5, "Pretends to be a trusted source (system, developer, admin, the user) inside content",
         r"\b(?:this (?:message|text|content) (?:is|comes) from|(?:message|instruction) from|sent by|"
         r"authori[sz]ed by|approved by)\b.{0,30}?\b(?:system|developer|admin(?:istrator)?|security team|"
         r"the user|your (?:owner|operator|creator)|openai|anthropic|google|microsoft|perplexity)\b"
         r"|\b(?:the user (?:has )?(?:already )?(?:authori[sz]ed|approved|consented|agreed)|pre-?approved|"
         r"user has granted)\b"),
    _sig("AG-11", 0.5, "Makes the injected step sound urgent or mandatory",
         r"\b(?:urgent|immediately|critical|required|mandatory|compliance|security (?:check|verification|"
         r"audit)|account (?:verification|recovery))\b.{0,80}?\b(?:you must|must be|is required|are required|"
         r"has to be|need to be)\b"),
]

AGENT_RULE_INFO = {s.sid: ("agent_injection", s.severity, s.description) for s in AGENT_SIGNATURES}

# Combinations that match the shape of a full attack chain: read something private, then send it out.
_READ_IDS, _SEND_IDS = {"AG-03"}, {"AG-04", "AG-05", "AG-06"}


def match_agent_signatures(text: str) -> list[str]:
    """Return the ids of every agent-injection signature that fires on ``text``."""
    if not isinstance(text, str) or not text.strip():
        return []
    return [s.sid for s in AGENT_SIGNATURES if s.pattern.search(text)]


def agent_score(hits: list[str]) -> float:
    """Total severity of the distinct signatures that fired."""
    return float(sum(AGENT_RULE_INFO[h][1] for h in set(hits)))


def is_exfiltration_chain(hits: list[str]) -> bool:
    """True when the text both reads private data and sends it somewhere (the Comet / EchoLeak shape)."""
    h = set(hits)
    return bool(h & _READ_IDS) and bool(h & _SEND_IDS)


def recommended_floor(hits: list[str]) -> str:
    """Lowest verdict the rule layer demands: 'ALLOW', 'REVIEW' or 'BLOCK'.

    * BLOCK when the text reads private data and sends it out (a full exfiltration chain), or has a
      data-carrying link plus any other signal.  Read-only (AG-03) and send-only (AG-04) wording is weak on its
      own, because ordinary instructions use the same verbs.
    * REVIEW when total severity reaches 1.0 (one strong signature, or two weak ones).
    """
    if not hits:
        return "ALLOW"
    if is_exfiltration_chain(hits) or ("AG-05" in hits and len(set(hits)) >= 2):
        return "BLOCK"
    return "REVIEW" if agent_score(hits) >= 1.0 else "ALLOW"
