"""
Official API list prices, in one place.

Both the code default table (budget.DEFAULT_PRICE_TABLE) and the settings
default table (config.DEFAULT_SETTINGS["price_table"]) are built from this
module, so the two can never drift apart.

Prices are USD per 1 million tokens: (input, output). They are the standard or
base-tier rates for short-context requests, checked Dec 5 2026.

Sources, all checked Dec 5 2026:
  OpenAI    https://developers.openai.com/api/docs/pricing
  Anthropic https://platform.claude.com/docs/en/about-claude/pricing
  Gemini    https://ai.google.dev/gemini-api/docs/pricing
  DeepSeek  https://api-docs.deepseek.com/quick_start/pricing/
  xAI       https://docs.x.ai/developers/pricing
  Mistral   https://docs.mistral.ai/inference/pricing
  Alibaba   https://www.alibabacloud.com/help/en/model-studio/model-pricing
  Moonshot  https://platform.kimi.ai/

Cached-input rates appear in comments only: this app does not bill cache hits
separately, so every request pays the full input price. That makes the cap
slightly pessimistic, which is the safe direction.
"""

from __future__ import annotations

PRICES_CHECKED_ON = "December 5, 2026"

# Where each group of prices came from, for the UI and the README.
PRICE_SOURCES: list[tuple[str, str]] = [
    ("OpenAI", "https://developers.openai.com/api/docs/pricing"),
    ("Anthropic", "https://platform.claude.com/docs/en/about-claude/pricing"),
    ("Google Gemini", "https://ai.google.dev/gemini-api/docs/pricing"),
    ("DeepSeek", "https://api-docs.deepseek.com/quick_start/pricing/"),
    ("xAI Grok", "https://docs.x.ai/developers/pricing"),
    ("Mistral", "https://docs.mistral.ai/inference/pricing"),
    ("Alibaba Model Studio", "https://www.alibabacloud.com/help/en/model-studio/model-pricing"),
    ("Moonshot Kimi", "https://platform.kimi.ai/"),
]

# Official standard-tier list prices: name -> (input, output) per 1M tokens.
DEFAULT_PRICE_TABLE: dict[str, tuple[float, float]] = {
    # --- OpenAI, short context (prompts under 272K; longer context costs more)
    "gpt-6.2-astra": (8.00, 40.00),      # cached input 0.40
    "gpt-6.2-sol": (2.00, 10.00),        # cached input 0.10
    "gpt-6.1-terra": (1.00, 5.00),       # cached input 0.05
    "gpt-6-luna": (0.10, 0.50),          # cached input 0.01
    "gpt-4.1-mini": (0.40, 1.60),        # cached input 0.10
    "gpt-4o": (2.50, 10.00),             # cached input 1.25
    "gpt-4o-mini": (0.15, 0.60),         # cached input 0.075

    # --- Anthropic, standard global
    "claude-opus-5-5": (4.00, 20.00),     # cache hits 0.20
    "claude-sonnet-5-5": (2.00, 10.00),   # cache hits 0.10
    # Base tier for prompts up to 100K tokens. Over 100K is 0.50 / 2.50.
    "claude-haiku-5-5": (0.10, 0.50),     # cache hits 0.01

    # --- Google Gemini API, paid standard tier
    "gemini-4-carbon": (4.00, 20.00),        # cached input 0.20
    "gemini-4-neon": (3.00, 15.00),          # cached input 0.15
    "gemini-4-hydrogen": (1.50, 7.50),       # cached input 0.075
    # These rates run through Dec 31 2026; the official page lists 1.50 / 7.50
    # starting Jan 1 2027. Update this row then.
    "gemini-3.8-flash": (0.75, 3.75),        # cached input 0.075
    "gemini-3.5-flash-lite": (0.30, 2.50),   # cached input 0.03
    # gemini-4-argon is deliberately absent: it is deprecated and now routes to
    # Carbon, which is already priced at Carbon's rates.

    # --- DeepSeek: peak cache-miss input and peak output, so the cap cannot
    # under-estimate. Off-peak is half price. Peak hours are 01:00-04:00 and
    # 06:00-10:00 UTC, Monday-Friday, excluding Chinese public holidays. Edit the
    # row down if you mostly run off-peak.
    "deepseek-flash": (0.30, 1.20),      # off-peak 0.15 / 0.60; peak cache hit 0.006
    "deepseek-v4-flash": (0.30, 1.20),   # legacy alias, billed as Flash
    "deepseek-v4-flash-vision-exp": (0.30, 1.20),  # legacy alias, billed as Flash
    "deepseek-v4-pro": (1.32, 3.96),     # off-peak 0.66 / 1.98; peak cache hit 0.044
    # deepseek-chat is deliberately absent: that ID is gone from the official page.

    # --- xAI Grok, short context (prompts under 200k; at or above 200k every
    # token in the request costs more)
    "grok-4.7": (2.00, 6.00),            # cached input 0.50; long context 4.00 / 12.00
    "grok-4.3": (1.25, 2.50),            # cached input 0.20; long context 2.50 / 5.00
    # The US regional endpoint (us.api.x.ai) bills 1.1x these rates; these are global.

    # --- Mistral
    "mistral-large-4": (0.70, 2.10),      # cached input 0.07
    "mistral-large-4-0": (0.70, 2.10),    # alias
    "mistral-large-latest": (0.70, 2.10), # alias
    "mistral-small-2603": (0.15, 0.60),
    "mistral-small-latest": (0.15, 0.60), # alias

    # --- Alibaba Cloud Model Studio, International (Singapore) list prices.
    # Other regions differ, and these are list prices rather than a limited-time
    # discount, so the cap cannot under-estimate.
    "qwen4-max": (1.50, 4.50),
    "qwen3.7-plus": (0.40, 1.60),        # prompts up to 256K; above is 1.20 / 4.80
    "qwen3.8-flash": (0.15, 0.47),

    # --- Moonshot Kimi
    "kimi-k3.1-pro": (2.00, 10.00),      # cache hit 0.20, cache write 2.00
    "kimi-k3": (3.00, 15.00),            # cache hit 0.30, cache write 3.00

    # A teacher on this PC is free.
    "local": (0.0, 0.0),
}

# Rows that shipped in earlier versions. Used only to tell "the user never
# touched this" (still equals the old default) from "the user set this price".
LEGACY_DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-haiku": (0.80, 4.00),
    "deepseek-chat": (0.27, 1.10),
    "demo-cloud": (1.50, 6.00),
}

# Names that are no longer official and are not priced. Kept here so the settings
# merge can drop them when they were never edited.
RETIRED_MODELS = {"deepseek-chat", "demo-cloud", "claude-3-5-haiku"}

DISCLAIMER = (
    "These are reference prices from around early December 2026. Providers change "
    "prices, and the spend cap is only as accurate as these numbers, so check your "
    "provider's pricing page and correct any row that has moved."
)
