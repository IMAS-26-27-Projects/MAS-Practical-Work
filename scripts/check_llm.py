#!/usr/bin/env python
"""Verify connectivity with the LLM configured in ``.env``.

Run:
    uv run python scripts/check_llm.py
    uv run python scripts/check_llm.py --prompt "Say hello in one word."
"""

from __future__ import annotations

import argparse
import sys

from atc_flow.llm import get_llm

DEFAULT_PROMPT = "Reply with OK and nothing else."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Send a short prompt to the LLM configured in .env and print its reply."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help=f"Prompt to send (default: {DEFAULT_PROMPT!r})",
    )
    args = parser.parse_args(argv)

    llm = get_llm()
    base_url = getattr(llm, "base_url", None) or getattr(llm, "api_base", None) or "<default>"
    print(f"Model:       {llm.model}")
    print(f"Base URL:    {base_url}")
    print(f"Temperature: {llm.temperature}")

    try:
        reply = llm.call(args.prompt)
    except Exception as exc:  # noqa: BLE001
        print(f"Connectivity check failed: {exc}", file=sys.stderr)
        print(
            "Check that your .env is configured, Ollama is running locally, "
            "or the URV VPN is connected (scripts/vpn.sh).",
            file=sys.stderr,
        )
        return 1

    text = str(reply).strip()
    if not text:
        print("Connectivity check failed: LLM returned an empty reply.", file=sys.stderr)
        return 1

    print(f"Reply:       {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
