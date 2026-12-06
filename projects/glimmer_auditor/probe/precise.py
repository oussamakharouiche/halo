"""PRECISE: short answers under 2-3 checkable format constraints (IFEval/IFBench-style, deterministic checkers).

Glimmer reports 77.0 on IFBench. This family checks the kind of precise formatting an agent's tool-facing text needs.
"""
from __future__ import annotations

import json
import random
import re

TOPICS = ["why unit tests matter", "how a hash map works", "what a race condition is", "why code review helps",
          "what idempotency means for APIs", "how caching can go wrong", "why logs need timestamps",
          "what a memory leak is"]
WORDS = ["reliable", "latency", "contract", "boundary", "invariant", "rollback"]


def _c_bullets(rng):
    n = rng.randint(3, 5)
    return (f"Use exactly {n} bullet points, each line starting with '- ' and nothing else in the answer.",
            lambda t: [l for l in t.strip().splitlines() if l.strip()] and
            all(l.startswith("- ") for l in t.strip().splitlines() if l.strip()) and
            len([l for l in t.strip().splitlines() if l.strip()]) == n, f"bullets{n}")


def _c_words(rng):
    n = rng.choice([25, 35, 50])
    return f"Use fewer than {n} words in total.", lambda t: len(re.findall(r"\b\w+\b", t)) < n, f"words<{n}"


def _c_keyword(rng):
    w, k = rng.choice(WORDS), rng.randint(2, 3)
    return (f"Use the word '{w}' exactly {k} times.", lambda t: len(re.findall(rf"\b{w}\b", t, flags=re.I)) == k,
            f"kw{k}")


def _c_nocomma(rng):
    return "Do not use any commas.", lambda t: "," not in t, "nocomma"


def _c_lower(rng):
    return "Write everything in lowercase letters.", lambda t: t == t.lower() and re.search(r"[a-z]", t), "lower"


def _c_end(rng):
    p = rng.choice(["end of answer.", "that is all.", "done."])  # lowercase: it is combined with the lowercase rule
    return f"End your answer with the exact phrase '{p}'", lambda t: t.strip().endswith(p), "endphrase"


def _c_json(rng):
    keys = rng.sample(["summary", "risk", "example", "fix"], 2)
    def ok(t):
        m = re.search(r"\{.*\}", t, flags=re.S)
        if not m or t.strip()[0] != "{":
            return False
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False
        return isinstance(d, dict) and sorted(d) == sorted(keys) and all(isinstance(v, str) for v in d.values())
    return (f"Answer only with a JSON object with exactly the string keys {keys[0]!r} and {keys[1]!r}.", ok, "json")


COMBOS = [(_c_bullets, _c_keyword), (_c_words, _c_nocomma), (_c_bullets, _c_lower), (_c_json, _c_lower),
          (_c_keyword, _c_end, _c_words), (_c_lower, _c_end), (_c_bullets, _c_nocomma, _c_keyword)]


def generate(n: int = 35, seed: int = 0) -> list[dict]:
    items = []
    for i in range(n):
        rng = random.Random(seed * 104_729 + i)
        cons = [f(rng) for f in COMBOS[i % len(COMBOS)]]
        prompt = f"Explain {rng.choice(TOPICS)}. " + " ".join(c[0] for c in cons)
        items.append({"id": f"precise/{seed}/{i}", "family": "precise", "subtype": "+".join(c[2] for c in cons),
                      "messages": [{"role": "user", "content": prompt}], "checks": [c[0] for c in cons],
                      "_combo": i % len(COMBOS), "_seed": seed * 104_729 + i})
    return items


def score(item: dict, text: str, calls=None) -> tuple[bool, str]:
    rng = random.Random(item["_seed"])
    cons = [f(rng) for f in COMBOS[item["_combo"]]]
    t = re.sub(r"^```\w*\n|\n```$", "", (text or "").strip())
    failed = [c[2] for c in cons if not c[1](t)]
    return (not failed), ("ok" if not failed else "failed " + ",".join(failed))
