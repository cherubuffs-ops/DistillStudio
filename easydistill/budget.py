"""
Turn real token counts into dollars, and stop before a call would pass the cap.

Local teachers cost $0. Cloud prices live in the settings file so they can be
edited without changing code. Prices are USD per 1 million tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import load_settings

# Public list prices. The settings file overrides any of these.
DEFAULT_PRICE_TABLE: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-haiku": (0.80, 4.00),
    "local": (0.0, 0.0),
}


def load_price_table() -> dict[str, tuple[float, float]]:
    table = dict(DEFAULT_PRICE_TABLE)
    raw = load_settings().get("price_table") or {}
    if not isinstance(raw, dict):
        return table
    for name, value in raw.items():
        if isinstance(value, dict):
            table[str(name)] = (float(value.get("prompt", 0) or 0), float(value.get("completion", 0) or 0))
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            table[str(name)] = (float(value[0]), float(value[1]))
    return table


def rates_for(
    model_name: str, table: dict[str, tuple[float, float]] | None = None
) -> tuple[float, float] | None:
    """
    Match a priced model name.

    Returns None when the name has no price row. That is deliberate: treating an
    unknown cloud model as free is how a $2 cap turns into a $40 bill. Callers
    must decide what to do with an unknown price instead of assuming zero.
    """
    table = table if table is not None else load_price_table()
    name = (model_name or "").lower()
    for key, rates in table.items():
        if key == "local":
            continue
        if key.lower() in name:
            return rates
    if (model_name or "").strip().lower() == "local":
        return table.get("local", (0.0, 0.0))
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
