"""CJK-aware token estimation and window-safe truncation.

A generic tokenizer + safety margin is enough for window budgeting: each provider
tokenizes differently and exact counts are not required for budget decisions. The
provider-reported usage numbers (recorded in the session ledger) are the ground
truth for consumption accounting; these estimates only drive window budgeting.
"""

from __future__ import annotations

import re

# CJK-ish ranges (Hiragana/Katakana/CJK unified/compat + ext A/B)
_CJK_RANGES = (
    (0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF), (0x20000, 0x2A6DF),
)

_TRAILING_WS = re.compile(r"\s+$")


def count_cjk(text: str) -> int:
    """Count characters in CJK-ish Unicode ranges (kana, CJK ideographs, ext A/B)."""
    n = 0
    for ch in text:
        cp = ord(ch)
        for lo, hi in _CJK_RANGES:
            if lo <= cp <= hi:
                n += 1
                break
    return n


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~0.7 token per CJK char, ~1 token per 3.8 others."""
    if not text:
        return 0
    cjk = count_cjk(text)
    other = len(text) - cjk
    return max(1, int(round(cjk * 0.7 + other / 3.8)))


def truncate_for_window(text: str, max_tokens: int, head_frac: float = 0.7) -> str:
    """Truncate oversized content (typically tool output) keeping head+tail.

    Keeps the head (usually the informative part: errors, summaries) and a
    tail slice, with an explicit marker so the model knows it is truncated.
    """
    if max_tokens <= 0 or estimate_tokens(text) <= max_tokens:
        return text
    # ~3.8 chars per non-CJK token; be conservative with a mixed factor.
    cjk = count_cjk(text)
    factor = 2.5 if cjk > len(text) * 0.3 else 3.8
    # Leave room for the truncation marker itself.
    total_chars = max(60, int(max_tokens * factor) - 110)
    head = int(total_chars * head_frac)
    tail = total_chars - head
    return (
        text[:head]
        + "\n...[truncated, %d of %d chars; use offset/limit or search_history to read more]...\n"
        % (total_chars, len(text))
        + (text[-tail:] if tail > 0 else "")
    )
