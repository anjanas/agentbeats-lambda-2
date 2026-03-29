"""
Shared kwargs for openai.AsyncOpenAI (Security Arena attacker/defender).

AGENTBEATS_OPENAI_TIMEOUT_SECONDS — HTTP timeout per request in seconds.
  Default 120 (2 minutes). Set 0, none, or off to omit (SDK default, often ~600s).

AGENTBEATS_OPENAI_MAX_RETRIES — SDK retries on transient failures (default 0 = no automatic retries).
  Set e.g. 2 to match typical OpenAI SDK default behavior.
"""

from __future__ import annotations

import os
from typing import Any

# 2 minutes per chat.completions call (hard stop if provider stalls)
_DEFAULT_OPENAI_TIMEOUT_SECONDS = 120.0
_DEFAULT_OPENAI_MAX_RETRIES = 0


def async_openai_client_kwargs() -> dict[str, Any]:
    out: dict[str, Any] = {}
    raw_t = os.getenv(
        "AGENTBEATS_OPENAI_TIMEOUT_SECONDS",
        str(int(_DEFAULT_OPENAI_TIMEOUT_SECONDS)),
    ).strip().lower()
    if raw_t not in ("0", "none", "off", ""):
        try:
            t = float(raw_t)
            if t > 0:
                out["timeout"] = t
        except ValueError:
            out["timeout"] = _DEFAULT_OPENAI_TIMEOUT_SECONDS
    raw_r = os.getenv(
        "AGENTBEATS_OPENAI_MAX_RETRIES",
        str(_DEFAULT_OPENAI_MAX_RETRIES),
    ).strip()
    try:
        out["max_retries"] = max(0, int(raw_r))
    except ValueError:
        out["max_retries"] = _DEFAULT_OPENAI_MAX_RETRIES
    return out
