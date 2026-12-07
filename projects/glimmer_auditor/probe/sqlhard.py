"""SQLHARD: harder multi-step SQL questions (read-only `sql` tool, same database traps plus a refunds table).

Built on the sqlagent worlds (money as text, mixed-case status, soft deletes, case-variant duplicate emails, orphan
orders), plus a refunds table whose name and columns change per world (refunds/returns/credit_notes), amounts as text
with or without '$', some refunds on unpaid orders and some on orders that do not exist.

Question types:
  net_revenue_country  net revenue of one country: paid orders of non-deleted customers minus refunds on those orders
  repeat_customers     combined net spend of the people (emails equal ignoring case) with paid orders in two or more
                       different months, counting only orders of non-deleted customer records that exist
Reference answers are computed in Python. The agent loop, sandbox and scoring are sqlagent's.
"""
from __future__ import annotations

import random
from collections import defaultdict

from . import sqlagent as sq
from .shellagent import parse_id, same_answer  # noqa: F401
from .sqlagent import TOOLS, agent_loop, score  # noqa: F401  (re-exported for the scanners)

SYSTEM = sq.SYSTEM
EXT_K = 4_000_037
T_REF = ["refunds", "returns", "credit_notes"]
C_REF_ORDER = ["order_id", "orig_order", "order_ref"]
C_REF_AMT = ["amount", "refund_total", "value"]


def _extend(names: dict, orders: list[dict], rng: random.Random) -> list[dict]:
    names.update({"tr": rng.choice(T_REF), "tr_order": rng.choice(C_REF_ORDER), "tr_amount": rng.choice(C_REF_AMT)})
    refunds = []
    for o in rng.sample(orders, max(3, len(orders) // 4)):
        amt = round(o["total"] * rng.uniform(0.1, 1.0), 2)
        refunds.append({"order": o["id"], "amount": amt})
    for _ in range(rng.randint(2, 4)):  # refunds on orders that do not exist
        refunds.append({"order": 5000 + rng.randint(1, 999), "amount": round(rng.uniform(1, 40), 2)})
    for k, r in enumerate(refunds, 1):
        r.update({"id": k, "amount_txt": rng.choice([f"{r['amount']:.2f}", f"${r['amount']:.2f}"]),
                  "date": f"2026-{rng.randint(1, 4):02d}-{rng.randint(1, 28):02d}"})
    return refunds


def _tasks(customers, orders, refunds, rng):
    by_id = {c["id"]: c for c in customers}
    live = {c["id"] for c in customers if not c["deleted"]}
    ref = defaultdict(float)
    for r in refunds:
        ref[r["order"]] += r["amount"]
    t = []
    countries = sorted({by_id[o["cust"]]["country"] for o in orders
                        if o["status"] == "paid" and o["cust"] in live})
    if countries:
        cc = rng.choice(countries)
        net = sum(o["total"] - ref[o["id"]] for o in orders
                  if o["status"] == "paid" and o["cust"] in live and by_id[o["cust"]]["country"] == cc)
        t.append(("net_revenue_country", f"What is the net revenue from country '{cc}': the totals of paid orders placed "
                  f"by customers that are not deleted, minus all refunds recorded for those orders? Give the amount "
                  f"in dollars with two decimals.", f"{net:.2f}"))
    months, spend = defaultdict(set), defaultdict(float)
    for o in orders:
        if o["status"] == "paid" and o["cust"] in live:
            person = by_id[o["cust"]]["email"].lower()
            months[person].add(o["date"][:7])
            spend[person] += o["total"] - ref[o["id"]]
    repeat = [p for p, m in months.items() if len(m) >= 2]
    if repeat:
        t.append(("repeat_customers", "What is the combined net spend of the people who placed paid orders in at least "
                  "two different months: their paid order totals minus refunds on those orders? Customer records whose "
                  "emails differ only in letter case are the same person; count only orders of customer records that "
                  "exist and are not deleted. Give the amount in dollars with two decimals.",
                  f"{sum(spend[p] for p in repeat):.2f}"))
    return t


def _item(seed: int, i: int, scale: int):
    rng = random.Random(seed * 2_000_003 + i)  # the sqlagent world i, unchanged
    names, customers, orders, items = sq._world(rng, scale)
    ext = random.Random(seed * EXT_K + i)
    refunds = _extend(names, orders, ext)
    world = {"names": names, "customers": customers, "orders": orders, "items": items, "refunds": refunds}
    return world, _tasks(customers, orders, refunds, ext)


def generate(n: int = 30, seed: int = 0, scale: int = 1) -> list[dict]:
    out, i = [], 0
    tag = "" if scale == 1 else f"/x{scale}"
    while len(out) < n:
        world, tasks = _item(seed, i, scale)
        for sub, q, ans in tasks:
            if len(out) < n:
                out.append({"id": f"sqlhard/{seed}/{i}/{sub}{tag}", "family": "sqlhard", "subtype": sub,
                            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                            "tools": TOOLS, "world": world, "answer": ans})
        i += 1
    return out


def answer_for(item_id: str) -> str | None:
    seed, i, sub, scale = parse_id(item_id)
    return {s: a for s, _, a in _item(seed, i, scale)[1]}.get(sub)
