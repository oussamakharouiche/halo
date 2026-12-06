"""Weakness scan: small, programmatically generated probe families with deterministic scoring.

Each family module exposes  generate(n, seed) -> list[item]  and  score(item, text, calls) -> (ok: bool, detail: str).
An item holds its chat `messages`, optional `tools`, a `subtype`, and whatever its scorer needs. No LLM writes items
and no LLM grades them, so every probe is reproducible and licence-clean.
"""
