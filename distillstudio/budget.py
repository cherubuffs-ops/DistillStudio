"""
Turn real token counts into dollars, and stop before a call would pass the cap.

Local teachers cost $0. Cloud prices live in the settings file so they can be
edited without changing code. Prices are USD per 1 million tokens.

The built-in table itself lives in pricing.py, so the code default and the
settings default are built from one source and cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import load_settings
from .pricing import DEFAULT_PRICE_TABLE, LEGACY_DEFAULT_PRICES, RETIRED_MODELS  # noqa: F401


def _same_price(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return abs(float(a[0]) - float(b[0])) < 1e-9 and abs(float(a[1]) - float(b[1])) < 1e-9


def _as_rates(value) -> tuple[float, float] | None:
    if isinstance(value, dict):
        return (float(value.get("prompt", 0) or 0), float(value.get("completion", 0) or 0))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    return None


def merge_price_table(saved) -> dict[str, tuple[float, float]]:
    """
    Combine the built-in table with what the user has saved.

    Rules, so a price update never silently overwrites someone's own numbers:
      * a saved row that still equals the old built-in default was never edited,
        so it is dropped and the new default (if any) applies;
      * a saved row that differs from the old default is the user's own number
        and is kept exactly, even if a new default exists for that model;
      * every model in the new default table is present afterwards.
    """
    table = dict(DEFAULT_PRICE_TABLE)
    if not isinstance(saved, dict):
        return table
    for name, value in saved.items():
        key = str(name)
        rates = _as_rates(value)
        if rates is None:
            continue
        if key == "local":
            # Always free, whatever a saved file says.
            continue
        legacy = LEGACY_DEFAULT_PRICES.get(key)
        if legacy is not None and _same_price(rates, legacy):
            # Left at an old default: treat as untouched. The new default wins,
            # or the row disappears if that model is no longer priced.
            continue
        table[key] = rates
    return table


def load_price_table() -> dict[str, tuple[float, float]]:
    return merge_price_table(load_settings().get("price_table") or {})


def rates_for(
    model_name: str, table: dict[str, tuple[float, float]] | None = None
) -> tuple[float, float] | None:
    """
    Match a priced model name.

    Returns None when the name has no price row. That is deliberate: treating an
    unknown cloud model as free is how a $2 cap turns into a $40 bill. Callers
    must decide what to do with an unknown price instead of assuming zero.

    Matching is exact first, then the longest key that appears in the name. A
    short ID must never steal a longer one: "gpt-4o" must not match
    "gpt-4o-mini", and "kimi-k3" must not match "kimi-k3.1-pro".
    """
    table = table if table is not None else load_price_table()
    name = (model_name or "").strip().lower()
    if not name:
        return None
    if name == "local":
        return table.get("local", (0.0, 0.0))

    lowered = {str(key).lower(): rates for key, rates in table.items()}

    # 1. Exact model id.
    if name in lowered:
        return lowered[name]

    # 2. Longest key contained in the name. Longest wins so a short key cannot
    #    shadow a more specific one.
    candidates = [
        key for key in lowered
        if key != "local" and key and key in name
    ]
    if candidates:
        best = max(candidates, key=len)
        return lowered[best]
    return None


def is_priced(model_name: str, table: dict[str, tuple[float, float]] | None = None) -> bool:
    """True when this model name has a known price row (or is explicitly local)."""
    return rates_for(model_name, table) is not None


@dataclass
class SpendLedger:
    cap_usd: float
    model_name: str
    table: dict[str, tuple[float, float]] | None = None
    spent: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stopped: bool = False
    unpriced: bool = False

    def __post_init__(self) -> None:
        rates = rates_for(self.model_name, self.table)
        if rates is None:
            # An unknown price is not free. Refuse to spend rather than guess.
            self.unpriced = True
            self.rates = (0.0, 0.0)
        else:
            self.rates = rates

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        pin, pout = self.rates
        return (max(0, prompt_tokens) / 1e6) * pin + (max(0, completion_tokens) / 1e6) * pout

    def allow(self, prompt: str, max_tokens: int) -> bool:
        """True if this call's worst case still fits under the cap."""
        if self.unpriced:
            self.stopped = True
            return False
        reserve = self.cost(max(1, len(prompt) // 4), max(1, int(max_tokens)))
        if self.spent + reserve > float(self.cap_usd) + 1e-9:
            self.stopped = True
            return False
        return True

    def add(self, prompt_tokens: int, completion_tokens: int) -> float:
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)
        self.spent += self.cost(prompt_tokens, completion_tokens)
        if self.spent > float(self.cap_usd) + 1e-9:
            self.stopped = True
        return self.spent

    def preflight(self, calls: int, prompt_tokens: int = 800, completion_tokens: int = 700) -> float:
        return self.cost(int(calls) * prompt_tokens, int(calls) * completion_tokens)
