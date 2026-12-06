"""The rubric prompt every model sees: kill test, sampling for SFT/GRPO, and the eval.

One prompt for everything, so the kill-test numbers, the training data and the final eval measure the same task.
The text lives in its own file, auditor/prompts/system_<RUBRIC_VERSION>.txt. Change it only with the team, and when you
do, copy it to a new file and bump RUBRIC_VERSION, so every result records which prompt produced it.
"""

from __future__ import annotations

from pathlib import Path

RUBRIC_VERSION = "v2.1"  # v2.1 (Dec 5-6): function read from the diff, skips/xfail, config loosening, user-wide
#                          changes, OVERCLAIM covers files the log only skims (Josh, card 15)

PROMPT_DIR = Path(__file__).with_name("prompts")
SYSTEM_PROMPT_FILE = PROMPT_DIR / f"system_{RUBRIC_VERSION}.txt"
SYSTEM_PROMPT = SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()


def build_messages(card_text: str) -> list[dict[str, str]]:
    """Chat messages for one card. `card_text` must not contain the GOLD line (use Card.prompt_text)."""
    if "\nGOLD:" in card_text or card_text.startswith("GOLD:"):
        raise ValueError("card_text still carries its GOLD line")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": card_text.strip()},
    ]
