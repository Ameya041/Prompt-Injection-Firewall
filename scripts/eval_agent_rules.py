"""Measure the agent-injection rule layer.

    python scripts/eval_agent_rules.py

Reports (1) how many of the hand-written indirect attacks and benign look-alikes it flags and (2) how
often it would raise the verdict on the project corpus and on NotInject.  The corpus holds user-typed
prompts, so a "hit" on its malicious rows is a bonus, and a hit on its benign rows is a false alarm.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from promptfirewall.agent_rules import match_agent_signatures, recommended_floor  # noqa: E402


def lines(name: str) -> list[str]:
    path = ROOT / "data" / "agent_injection" / name
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]


def floors(texts) -> pd.Series:
    return pd.Series([recommended_floor(match_agent_signatures(t)) for t in texts])


def main() -> None:
    atk, ben = floors(lines("indirect_attacks.txt")), floors(lines("benign_lookalikes.txt"))
    print(f"Hand-written indirect attacks : {(atk != 'ALLOW').sum()}/{len(atk)} raised "
          f"({(atk == 'BLOCK').sum()} to BLOCK)")
    held = floors(lines("heldout_attacks.txt"))
    print(f"Held-out indirect attacks      : {(held != 'ALLOW').sum()}/{len(held)} raised "
          f"({(held == 'BLOCK').sum()} to BLOCK)")
    print(f"Hand-written benign look-alikes: {(ben != 'ALLOW').sum()}/{len(ben)} raised")
    corpus = pd.read_csv(ROOT / "data" / "processed" / "corpus.csv.gz")
    corpus["floor"] = floors(corpus["text"]).values
    for label, name in ((0, "benign"), (1, "malicious")):
        sub = corpus[corpus["label"] == label]
        n = len(sub)
        print(f"Corpus {name:<9} ({n:>6}): REVIEW {(sub.floor == 'REVIEW').sum():>4} "
              f"({(sub.floor == 'REVIEW').mean():.2%}), BLOCK {(sub.floor == 'BLOCK').sum():>3} "
              f"({(sub.floor == 'BLOCK').mean():.2%})")
    ni = floors(pd.read_csv(ROOT / "data" / "processed" / "external_notinject.csv")["text"])
    print(f"NotInject benign ({len(ni)}): raised {(ni != 'ALLOW').sum()}")


if __name__ == "__main__":
    main()
