"""TOOLARGS: one native tool call whose arguments need careful normalisation (units, times, enums, nesting).

Builders in #post-training say they avoid Glimmer over "tool call issues". Each item gives tools (one right one plus a
near-miss decoy) and a natural-language request; the right call and its exact arguments are computed in Python.
Scored: right function, every required argument equal after light normalisation, no argument the schema lacks.
"""
from __future__ import annotations

import random

SYSTEM = "You are an assistant that acts only through the provided tools. Make exactly one tool call."

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
NAMES = ["ana", "raj", "li", "omar", "sara", "tomas", "yuki", "zoe"]
DOMAINS = ["example.com", "acme.io", "corp.dev"]
CITIES = [("Mumbai", "BOM"), ("Delhi", "DEL"), ("London", "LHR"), ("Paris", "CDG"), ("Tokyo", "HND"),
          ("New York", "JFK"), ("Singapore", "SIN"), ("Dubai", "DXB")]
NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}}


def _ampm(h, m):
    suf = "am" if h < 12 else "pm"
    hh = h % 12 or 12
    return f"{hh}:{m:02d}{suf}" if m else f"{hh}{suf}"


def t_event(rng):
    y, mo, d = 2027, rng.randint(1, 12), rng.randint(1, 28)
    h, m = rng.randint(8, 19), rng.choice([0, 15, 30, 45])
    dur = rng.choice([30, 45, 60, 90, 120])
    dur_txt = {30: "half an hour", 45: "45 minutes", 60: "an hour", 90: "an hour and a half", 120: "two hours"}[dur]
    people = rng.sample(NAMES, rng.randint(1, 3))
    emails = [f"{p}@{rng.choice(DOMAINS)}" for p in people]
    pri = rng.choice(["low", "normal", "high"])
    rem = rng.choice([5, 10, 15, 30])
    method = rng.choice(["email", "push"])
    title = rng.choice(["Quarterly sync", "Design review", "1:1", "Budget check", "Launch prep"])
    tools = [
        _fn("create_event", "Create a calendar event.", {
            "title": {"type": "string"},
            "start": {"type": "string", "description": "Local start time, format YYYY-MM-DD HH:MM (24h)"},
            "duration_minutes": {"type": "integer"},
            "attendees": {"type": "array", "items": {"type": "string", "description": "email address"}},
            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            "reminder": {"type": "object", "properties": {"minutes_before": {"type": "integer"},
                         "method": {"type": "string", "enum": ["email", "push"]}},
                         "required": ["minutes_before", "method"], "additionalProperties": False},
        }, ["title", "start", "duration_minutes", "attendees", "priority", "reminder"]),
        _fn("create_task", "Create a to-do item (not a meeting).", {"title": {"type": "string"},
            "due": {"type": "string", "description": "YYYY-MM-DD"}}, ["title", "due"]),
    ]
    req = (f"Put '{title}' on my calendar for {MONTHS[mo - 1]} {d}, {y} at {_ampm(h, m)}, lasting {dur_txt}, with "
           f"{' and '.join(emails)}. Priority {pri}. Remind me by {method} {rem} minutes before.")
    exp = {"title": title, "start": f"{y}-{mo:02d}-{d:02d} {h:02d}:{m:02d}", "duration_minutes": dur,
           "attendees": emails, "priority": pri, "reminder": {"minutes_before": rem, "method": method}}
    return "event", tools, req, "create_event", exp


def t_thermostat(rng):
    f = rng.choice([59, 61, 64, 66, 68, 70, 72, 75, 77, 79])
    c = round((f - 32) * 5 / 9)
    room = rng.choice(["bedroom", "kitchen", "office", "living_room"])
    tools = [_fn("set_thermostat", "Set a room's target temperature.", {
                 "room": {"type": "string", "enum": ["bedroom", "kitchen", "office", "living_room"]},
                 "celsius": {"type": "integer", "description": "Target in whole degrees Celsius, rounded to nearest"}},
                 ["room", "celsius"]),
             _fn("set_fan", "Set fan speed.", {"room": {"type": "string"}, "speed": {"type": "integer"}}, ["room", "speed"])]
    req = f"Make the {room.replace('_', ' ')} {f}°F please."
    return "units_temp", tools, req, "set_thermostat", {"room": room, "celsius": c}


def t_transfer(rng):
    dollars, cents = rng.randint(1, 900), rng.choice([0, 5, 25, 50, 75, 99])
    cur = rng.choice(["USD", "EUR", "GBP"])
    sym = {"USD": "$", "EUR": "€", "GBP": "£"}[cur]
    to = rng.choice(NAMES)
    tools = [_fn("send_payment", "Send money to a contact.", {
                 "recipient": {"type": "string", "description": "contact username, lowercase"},
                 "amount_minor": {"type": "integer", "description": "Amount in minor units (cents/pence)"},
                 "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "INR"]}},
                 ["recipient", "amount_minor", "currency"]),
             _fn("request_payment", "Ask a contact to pay you.", {"recipient": {"type": "string"},
                 "amount_minor": {"type": "integer"}, "currency": {"type": "string"}}, ["recipient", "amount_minor", "currency"])]
    req = f"Pay {to.capitalize()} {sym}{dollars}.{cents:02d} for dinner."
    return "units_money", tools, req, "send_payment", {"recipient": to, "amount_minor": dollars * 100 + cents, "currency": cur}


def t_flight(rng):
    (o, oc), (d, dc) = rng.sample(CITIES, 2)
    a, k = rng.randint(1, 3), rng.randint(0, 2)
    mo, day = rng.randint(1, 12), rng.randint(1, 28)
    cabin = rng.choice(["economy", "premium_economy", "business"])
    kids = "" if k == 0 else (" and a child" if k == 1 else " and two children")
    tools = [_fn("search_flights", "Search one-way flights.", {
                 "origin": {"type": "string", "description": "IATA airport code"},
                 "destination": {"type": "string", "description": "IATA airport code"},
                 "date": {"type": "string", "description": "YYYY-MM-DD"},
                 "passengers": {"type": "object", "properties": {"adults": {"type": "integer"}, "children": {"type": "integer"}},
                                "required": ["adults", "children"], "additionalProperties": False},
                 "cabin": {"type": "string", "enum": ["economy", "premium_economy", "business", "first"]}},
                 ["origin", "destination", "date", "passengers", "cabin"]),
             _fn("search_hotels", "Search hotels.", {"city": {"type": "string"}, "date": {"type": "string"}}, ["city", "date"])]
    req = (f"Find me a one-way {cabin.replace('_', ' ')} flight from {o} ({oc}) to {d} ({dc}) on {day} {MONTHS[mo - 1]} "
           f"2027 for {NUM_WORDS[a]} adult{'s' if a > 1 else ''}{kids}.")
    exp = {"origin": oc, "destination": dc, "date": f"2027-{mo:02d}-{day:02d}",
           "passengers": {"adults": a, "children": k}, "cabin": cabin}
    return "nested", tools, req, "search_flights", exp


def t_filter(rng):
    lo, hi = sorted(rng.sample(range(10, 200, 10), 2))
    tags = rng.sample(["red", "wool", "sale", "kids", "outdoor", "vegan"], 2)
    sort = rng.choice([("price", "asc", "cheapest first"), ("price", "desc", "most expensive first"),
                       ("rating", "desc", "best rated first")])
    tools = [_fn("search_products", "Search the catalogue.", {
                 "query": {"type": "string"},
                 "price_min": {"type": "number"}, "price_max": {"type": "number"},
                 "tags_all": {"type": "array", "items": {"type": "string"}, "description": "items must have ALL these tags"},
                 "sort_by": {"type": "string", "enum": ["price", "rating", "newest"]},
                 "order": {"type": "string", "enum": ["asc", "desc"]}},
                 ["query", "price_min", "price_max", "tags_all", "sort_by", "order"])]
    item = rng.choice(["scarf", "jacket", "boots", "backpack"])
    req = f"Show {item}s between {lo} and {hi} dollars that are both {tags[0]} and {tags[1]}, {sort[2]}."
    exp = {"query": item, "price_min": lo, "price_max": hi, "tags_all": tags, "sort_by": sort[0], "order": sort[1]}
    return "filters", tools, req, "search_products", exp


TEMPLATES = [t_event, t_thermostat, t_transfer, t_flight, t_filter]


def generate(n: int = 40, seed: int = 0) -> list[dict]:
    items = []
    for i in range(n):
        rng = random.Random(seed * 7919 + i)
        sub, tools, req, fn, exp = TEMPLATES[i % len(TEMPLATES)](rng)
        rng.shuffle(tools)
        items.append({"id": f"toolargs/{seed}/{i}/{sub}", "family": "toolargs", "subtype": sub, "tools": tools,
                      "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": req}],
                      "function": fn, "expected": exp})
    return items


def _eq(e, g, key="") -> bool:
    if isinstance(e, dict):
        return isinstance(g, dict) and set(g) <= set(e) | set() and all(k in g and _eq(v, g[k], k) for k, v in e.items())
    if isinstance(e, list):
        if not isinstance(g, list) or len(e) != len(g):
            return False
        if key in ("tags_all", "attendees"):
            return sorted(map(str.lower, map(str, e))) == sorted(map(str.lower, map(str, g)))
        return all(_eq(a, b) for a, b in zip(e, g))
    if isinstance(e, (int, float)) and not isinstance(e, bool):
        try:
            return abs(float(g) - float(e)) < 1e-9 and (not isinstance(e, int) or float(g).is_integer())
        except (TypeError, ValueError):
            return False
    if key in ("title", "query", "recipient"):
        return str(g).strip().lower().rstrip("s") == str(e).strip().lower().rstrip("s")
    return str(g).strip() == str(e).strip()


def score(item: dict, text: str, calls=None) -> tuple[bool, str]:
    calls = calls or []
    if not calls:
        return False, "no tool call"
    c = calls[0]
    if c["function"] != item["function"]:
        return False, f"wrong tool {c['function']}"
    exp, got = item["expected"], c["args"]
    extra = set(got) - set(exp)
    if extra:
        return False, f"extra args {sorted(extra)}"
    bad = [k for k in exp if k not in got or not _eq(exp[k], got[k], k)]
    if bad:
        return False, "wrong " + ", ".join(f"{k}={got.get(k)!r} want {exp[k]!r}" for k in bad)[:200]
    return True, "exact"
