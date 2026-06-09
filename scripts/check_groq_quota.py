"""
Print remaining Groq API quota.

Makes one tiny (1-token) call to the same vision model AeroVision uses,
then reads the `x-ratelimit-*` headers Groq returns to estimate how much
budget is left.

Run:
    python scripts/check_groq_quota.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from groq import Groq  # noqa: E402


def human(seconds_str: str) -> str:
    """Convert Groq's reset string ('1m23s', '15s', '2h') to friendly text."""
    s = (seconds_str or "").strip()
    if not s:
        return "?"
    return s


def main() -> int:
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        print("ERROR: GROQ_API_KEY not set in .env")
        return 1

    print(f"Checking quota for model: {config.GROQ_MODEL}")
    print(f"Using key prefix:         {api_key[:10]}...")
    print("-" * 60)

    client = Groq(api_key=api_key, timeout=15.0)

    # Use `with_raw_response` to get HTTP headers, not just parsed payload.
    raw = client.chat.completions.with_raw_response.create(
        model=config.GROQ_MODEL,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=1,
        temperature=0.0,
    )
    h = raw.headers

    keys_of_interest = [
        ("x-ratelimit-limit-requests",     "Daily request limit"),
        ("x-ratelimit-remaining-requests", "Requests left today"),
        ("x-ratelimit-reset-requests",     "Request budget resets in"),
        ("x-ratelimit-limit-tokens",       "Per-minute token limit"),
        ("x-ratelimit-remaining-tokens",   "Tokens left this minute"),
        ("x-ratelimit-reset-tokens",       "Token budget resets in"),
    ]

    print()
    for key, label in keys_of_interest:
        val = h.get(key, "—")
        print(f"  {label:30s}  {human(val)}")

    print()

    # Practical estimate for AeroVision usage.
    # Each video analysis uses (frames × 3 images) sent to a vision model.
    # Vision frames cost roughly 1000-3000 tokens each (image + prompt + answer).
    # Use a conservative 2500 tokens per FRAME, multiplied by default 6 frames.
    PER_ANALYSIS_TOKENS = 2500 * config.DEFAULT_NUM_FRAMES
    try:
        remaining_reqs = int(h.get("x-ratelimit-remaining-requests", "0"))
    except ValueError:
        remaining_reqs = 0
    try:
        remaining_toks = int(float(h.get("x-ratelimit-remaining-tokens", "0")))
    except ValueError:
        remaining_toks = 0

    print("-" * 60)
    print("Practical estimate for AeroVision:")
    print(f"  Avg tokens per video analysis (~{config.DEFAULT_NUM_FRAMES} frames): ~{PER_ANALYSIS_TOKENS:,}")
    print()

    if remaining_reqs > 0:
        print(f"  By REQUEST budget:  ~{remaining_reqs // max(config.DEFAULT_NUM_FRAMES, 1)} video analyses left today")
        print(f"                      ({remaining_reqs} raw API requests, {config.DEFAULT_NUM_FRAMES} per video)")
    if remaining_toks > 0:
        print(f"  By TOKEN budget:    ~{remaining_toks // max(PER_ANALYSIS_TOKENS, 1)} video analyses possible this minute")

    if remaining_reqs == 0 and remaining_toks == 0:
        print("  Could not read remaining-budget headers — check Groq console at:")
        print("  https://console.groq.com/settings/limits")

    print()
    print("Tip: console.groq.com -> Settings -> Limits shows the full daily picture.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
