"""SHELLHARD: harder multi-step shell questions that join several sources (read-only `run` tool, same sandbox).

Built on the shellagent worlds (same order exports, logs and events), plus three messy additions:
  project/crm/order_owners.{tsv,csv}   order -> user; ids written as `42` or `ORD-0042`; the header changes per world
  project/var/log/fulfil/shipments.log (+ rotated .1.gz/.2.gz)  mixed text and JSON lines; only `shipped` events count,
                                       `label_printed` lines are noise; some orders ship twice (re-delivery)
  project/events/refunds*.jsonl        refunds as `{"order": "ORD-0042", "amount": "$12.50"}` in one file and
                                       `{"order_id": 42, "amount_cents": 1250}` in a legacy file

Question types:
  reconcile_ids  how many exported orders (summary rows excluded) were never shipped, rotated logs included
  net_by_user    which user has the highest net paid amount: their paid orders minus refunds on those orders
Reference answers are computed in Python. The agent loop, sandbox and scoring are shellagent's.
"""
from __future__ import annotations

import gzip  # noqa: F401  (rotated logs are written by shellagent's materializer from the .gz names)
import json
import random
from collections import defaultdict

from . import shellagent as sa
from .shellagent import TOOLS, agent_loop, parse_id, same_answer, score  # noqa: F401  (re-exported for the scanners)

SYSTEM = sa.SYSTEM
EXT_K = 3_000_017  # extension rng: independent of the base world's draws


def _fmt_id(rng: random.Random, i: int) -> str:
    return rng.choice([str(i), f"ORD-{i:04d}"])


def _extend(files: dict, rows: list[dict], rng: random.Random):
    ids = [int(r["id"]) for r in rows]
    owner = {i: rng.choice(sa.USERS) for i in ids}
    hdr = rng.choice([("order_ref", "customer"), ("order", "user"), ("oid", "account_name")])
    sep, ext = rng.choice([("\t", "tsv"), (",", "csv")])
    lines = [sep.join(hdr)] + [sep.join([_fmt_id(rng, i), owner[i]]) for i in rng.sample(ids, len(ids))]
    files[f"project/crm/order_owners.{ext}"] = "\n".join(lines) + "\n"

    shipped = set(rng.sample(ids, max(1, round(len(ids) * rng.uniform(0.4, 0.7)))))
    unshipped = [i for i in ids if i not in shipped]
    events = [("shipped", i) for i in shipped]
    events += [("shipped", i) for i in rng.sample(sorted(shipped), max(1, len(shipped) // 6))]  # re-deliveries
    events += [("label_printed", i) for i in rng.sample(unshipped, min(len(unshipped), max(1, len(unshipped) // 2)))]
    rng.shuffle(events)
    parts = rng.randint(2, 3)
    for p in range(parts):
        chunk = events[p::parts]
        out = []
        for kind, i in chunk:
            day, hh, mm = rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59)
            if rng.random() < 0.5:
                out.append(f"2026-03-{day:02d} {hh:02d}:{mm:02d} {kind} order={_fmt_id(rng, i)} carrier={rng.choice(['dhl', 'ups', 'fedex'])}")
            else:
                out.append(json.dumps({"ts": f"2026-03-{day:02d}T{hh:02d}:{mm:02d}", "evt": kind, "order_id": i}))
        name = "project/var/log/fulfil/shipments.log" + ("" if p == 0 else f".{p}.gz")
        files[name] = "\n".join(out) + "\n"

    refunds = []  # (order id, amount in dollars)
    for i in rng.sample(ids, max(2, len(ids) // 4)):
        amt = next(int(r["amount"]) for r in rows if int(r["id"]) == i)
        refunds.append((i, round(amt * rng.uniform(0.1, 1.0), 2)))
    new, legacy = [], []
    for i, amt in refunds:
        if rng.random() < 0.6:
            new.append(json.dumps({"event": "refund", "order": _fmt_id(rng, i),
                                   "amount": rng.choice([f"{amt:.2f}", f"${amt:.2f}"])}))
        else:
            legacy.append(json.dumps({"type": "refund", "order_id": i, "amount_cents": int(round(amt * 100))}))
    files["project/events/refunds.jsonl"] = "\n".join(new) + "\n"
    if legacy:
        files["project/events/refunds_legacy.jsonl"] = "\n".join(legacy) + "\n"
    return owner, shipped, refunds


def _tasks(rows, owner, shipped, refunds):
    t = []
    ids = [int(r["id"]) for r in rows]
    t.append(("reconcile_ids", "How many orders in the order exports (ignore summary rows) were never shipped? An order "
              "counts as shipped only if a fulfilment log records a `shipped` event for it; check rotated and "
              "compressed logs too.", str(sum(1 for i in ids if i not in shipped))))
    refund_by_order = defaultdict(float)
    for i, amt in refunds:
        refund_by_order[i] += amt
    net = defaultdict(float)
    for r in rows:
        i = int(r["id"])
        if r["status"] == "paid":
            net[owner[i]] += int(r["amount"]) - refund_by_order[i]
    top = sorted(net.items(), key=lambda kv: -kv[1])
    if top and (len(top) == 1 or top[0][1] - top[1][1] >= 1.0):
        t.append(("net_by_user", "Which user has the highest net paid amount: the total of their orders with payment "
                  "status 'paid' in the order exports, minus every refund recorded for those orders? Order owners are "
                  "listed in the CRM folder. Answer with the user name.", top[0][0]))
    return t


def _item(seed: int, i: int, scale: int):
    rng = random.Random(seed * 1_000_003 + i)  # the shellagent world i, unchanged
    files, records, rows, users = sa._world(rng, scale)
    ext = random.Random(seed * EXT_K + i)
    owner, shipped, refunds = _extend(files, rows, ext)
    return files, _tasks(rows, owner, shipped, refunds)


def generate(n: int = 30, seed: int = 0, scale: int = 1) -> list[dict]:
    items, i = [], 0
    tag = "" if scale == 1 else f"/x{scale}"
    while len(items) < n:
        files, tasks = _item(seed, i, scale)
        for sub, q, ans in tasks:
            if len(items) < n:
                items.append({"id": f"shellhard/{seed}/{i}/{sub}{tag}", "family": "shellhard", "subtype": sub,
                              "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                              "tools": TOOLS, "files": files, "answer": ans})
        i += 1
    return items


def answer_for(item_id: str) -> str | None:
    seed, i, sub, scale = parse_id(item_id)
    return {s: a for s, _, a in _item(seed, i, scale)[1]}.get(sub)
