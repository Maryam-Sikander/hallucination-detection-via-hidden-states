"""The runtime guardrail: decide what the user sees, given a risk score per sentence."""

from __future__ import annotations

ABSTAIN_MSG = "I can't answer this reliably from the provided document."


def guard(sentences: list[str], risks: list[float], threshold: float, mode: str = "flag") -> str:
    """mode='flag'    : show every sentence, mark risky ones [unverified]
       mode='remove'  : drop risky sentences
       mode='abstain' : refuse the whole answer if any sentence is risky
    """
    if mode not in {"flag", "remove", "abstain"}:
        raise ValueError(f"unknown mode {mode!r}")
    risky = [r >= threshold for r in risks]
    if mode == "abstain" and any(risky):
        return ABSTAIN_MSG
    shown = []
    for s, bad in zip(sentences, risky):
        if not bad:
            shown.append(s)
        elif mode == "flag":
            shown.append(f"[unverified] {s}")
    return " ".join(shown)
