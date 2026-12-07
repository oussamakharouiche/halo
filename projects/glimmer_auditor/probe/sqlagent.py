"""SQLAGENT: multi-step questions over a messy SQLite database, through a read-only `sql` tool (up to 8 turns).

The schema is not given: table and column names change per item (customers/clients/accounts, total/grand_total/...).
The data has the traps real databases have: money stored as text with '$', status in mixed case, soft-deleted
customers, duplicate customers whose emails differ only in case, orders whose customer no longer exists.
Answers are computed in Python; the model's final \\boxed{} answer is compared (money to the cent).
Queries run on a read-only connection; only SELECT / WITH / PRAGMA / EXPLAIN are executed.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict

from .shellagent import new_info, note_turn, parse_id, same_answer

SYSTEM = ("You answer questions about a SQLite database using the `sql` tool (read-only, one statement per call). "
          "The schema is not documented: inspect it first (e.g. SELECT name, sql FROM sqlite_master). Check the data "
          "before trusting it. When you are sure, reply with the final answer only, as \\boxed{answer}.")
TOOLS = [{"type": "function", "function": {
    "name": "sql", "description": "Run one read-only SQL statement on the database. Returns up to 50 rows.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
                   "additionalProperties": False}}}]

COUNTRIES = ["IN", "US", "DE", "BR", "JP", "FR"]
FIRST = ["Asha", "Ben", "Chen", "Dara", "Eli", "Fatima", "Goran", "Hana", "Ivan", "Jia", "Kofi", "Lena"]
T_CUST = ["customers", "clients", "accounts"]
T_ORD = ["orders", "purchases", "sales_orders"]
T_ITEM = ["order_items", "line_items", "purchase_lines"]
C_TOTAL = ["total", "grand_total", "amount"]
C_STATUS = ["status", "state", "payment_status"]


def _world(rng: random.Random, scale: int = 1):
    """scale multiplies row counts; scale=1 draws exactly the original worlds."""
    tc, to, ti = rng.choice(T_CUST), rng.choice(T_ORD), rng.choice(T_ITEM)
    ct, cs = rng.choice(C_TOTAL), rng.choice(C_STATUS)
    customers = []
    for i in range(1, rng.randint(14 * scale, 22 * scale)):
        name = rng.choice(FIRST)
        email = f"{name.lower()}{rng.randint(1, 9)}@mail.test"
        customers.append({"id": i, "email": email, "name": name, "country": rng.choice(COUNTRIES),
                          "deleted": int(rng.random() < 0.15)})
    for _ in range(rng.randint(2 * scale, 4 * scale)):  # duplicates: same person, email in another case, new id
        src = rng.choice(customers)
        customers.append({**src, "id": len(customers) + 1, "email": src["email"].upper() if rng.random() < .5
                          else src["email"].capitalize(), "deleted": 0})
    orders, items = [], []
    for oid in range(1, rng.randint(40 * scale, 70 * scale)):
        cust = rng.choice(customers)["id"] if rng.random() > 0.08 else 999  # 999: customer no longer exists
        status = rng.choice(["paid", "pending", "refunded"])
        status_txt = rng.choice([status, status.upper(), status.capitalize()])
        month = rng.choice([1, 2, 3, 4])
        day = rng.randint(1, 28)
        lines = [(rng.choice(["A1", "B2", "C3", "D4"]), rng.randint(1, 4), rng.choice([2.5, 5.0, 9.99, 12.0]))
                 for _ in range(rng.randint(1, 3))]
        total = round(sum(q * p for _, q, p in lines), 2)
        total_txt = f"${total:.2f}" if rng.random() < 0.5 else f"{total:.2f}"
        orders.append({"id": oid, "cust": cust, "status": status, "status_txt": status_txt,
                       "date": f"2026-{month:02d}-{day:02d}", "total": total, "total_txt": total_txt})
        for sku, q, p in lines:
            items.append({"order": oid, "sku": sku, "qty": q, "price": p})
    names = {"tc": tc, "to": to, "ti": ti, "ct": ct, "cs": cs}
    return names, customers, orders, items


def _build_db(path, names, customers, orders, items, refunds=None):
    con = sqlite3.connect(path)
    n = names
    if refunds is not None:  # sqlhard worlds only; the sqlagent worlds stay exactly as they were
        con.execute(f"CREATE TABLE {n['tr']} (id INTEGER PRIMARY KEY, {n['tr_order']} INTEGER, {n['tr_amount']} TEXT, created TEXT)")
        con.executemany(f"INSERT INTO {n['tr']} VALUES (?,?,?,?)",
                        [(r["id"], r["order"], r["amount_txt"], r["date"]) for r in refunds])
    con.execute(f"CREATE TABLE {n['tc']} (id INTEGER PRIMARY KEY, email TEXT, full_name TEXT, country TEXT, is_deleted INTEGER)")
    con.execute(f"CREATE TABLE {n['to']} (id INTEGER PRIMARY KEY, customer_id INTEGER, {n['ct']} TEXT, {n['cs']} TEXT, created TEXT)")
    con.execute(f"CREATE TABLE {n['ti']} (order_id INTEGER, sku TEXT, qty INTEGER, unit_price REAL)")
    con.executemany(f"INSERT INTO {n['tc']} VALUES (?,?,?,?,?)",
                    [(c["id"], c["email"], c["name"], c["country"], c["deleted"]) for c in customers])
    con.executemany(f"INSERT INTO {n['to']} VALUES (?,?,?,?,?)",
                    [(o["id"], o["cust"], o["total_txt"], o["status_txt"], o["date"]) for o in orders])
    con.executemany(f"INSERT INTO {n['ti']} VALUES (?,?,?,?)", [(i["order"], i["sku"], i["qty"], i["price"]) for i in items])
    con.commit()
    con.close()


def _tasks(customers, orders, items, rng):
    by_id = {c["id"]: c for c in customers}
    live = {c["id"] for c in customers if not c["deleted"]}
    month = rng.choice([2, 3])
    mname = {2: "February", 3: "March"}[month]
    t = []
    rev = sum(o["total"] for o in orders if o["status"] == "paid" and o["date"].startswith(f"2026-{month:02d}")
              and o["cust"] in live)
    t.append(("revenue_filters", f"What was the total revenue from paid orders placed in {mname} 2026 by customers "
              f"that are not deleted? Give the amount in dollars with two decimals.", f"{rev:.2f}"))
    emails = {by_id[o["cust"]]["email"].lower() for o in orders if o["cust"] in by_id}
    t.append(("distinct_people", "How many distinct people placed at least one order? Treat customer records whose "
              "emails differ only in letter case as the same person.", str(len(emails))))
    orphan = sum(1 for o in orders if o["cust"] not in by_id)
    t.append(("orphans", "How many orders reference a customer that does not exist in the customer table?", str(orphan)))
    paid_by_country = Counter(by_id[o["cust"]]["country"] for o in orders if o["status"] == "paid" and o["cust"] in by_id)
    top = paid_by_country.most_common(2)
    if top and (len(top) == 1 or top[0][1] > top[1][1]):
        t.append(("top_country", "Which country code has the most paid orders?", top[0][0]))
    qty = defaultdict(int)
    for i in items:
        qty[i["order"]] += i["qty"]
    paid = [o["id"] for o in orders if o["status"] == "paid"]
    if paid:
        t.append(("avg_units", "On average, how many units (sum of quantities) does a paid order contain? Round to "
                  "two decimals.", f"{sum(qty[p] for p in paid) / len(paid):.2f}"))
    return t


def generate(n: int = 30, seed: int = 0, scale: int = 1) -> list[dict]:
    items_out, i = [], 0
    tag = "" if scale == 1 else f"/x{scale}"
    while len(items_out) < n:
        rng = random.Random(seed * 2_000_003 + i)
        names, customers, orders, items = _world(rng, scale)
        tasks = _tasks(customers, orders, items, rng)
        for sub, q, ans in rng.sample(tasks, min(3, len(tasks))):
            if len(items_out) < n:
                items_out.append({"id": f"sqlagent/{seed}/{i}/{sub}{tag}", "family": "sqlagent", "subtype": sub,
                                  "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                  "tools": TOOLS, "world": {"names": names, "customers": customers, "orders": orders,
                                                            "items": items}, "answer": ans})
        i += 1
    return items_out


def answer_for(item_id: str) -> str | None:
    """Rebuild one item's reference answer from its id (for runs saved before samples carried the answer)."""
    seed, i, sub, scale = parse_id(item_id)
    rng = random.Random(seed * 2_000_003 + i)
    names, customers, orders, items = _world(rng, scale)
    return {t[0]: t[2] for t in _tasks(customers, orders, items, rng)}.get(sub)


READ_ONLY = re.compile(r"^\s*(select|with|pragma|explain)\b", re.I)


def _run(query: str, path: str) -> str:
    if not READ_ONLY.match(query or "") or ";" in (query or "").strip().rstrip(";"):
        return "REFUSED: one read-only statement (SELECT / WITH / PRAGMA / EXPLAIN) per call."
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        cur = con.execute(query)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(51)
        con.close()
    except sqlite3.Error as e:
        return f"ERROR: {e}"
    out = [" | ".join(cols)] + [" | ".join("NULL" if v is None else str(v) for v in r) for r in rows[:50]]
    if len(rows) > 50:
        out.append("... (more rows not shown: at most 50 rows are returned per query)")
    return "\n".join(out)


def agent_loop(item: dict, call, max_turns: int = 8, keep_reasoning: bool = True):
    tmp = tempfile.mkdtemp(prefix="probe_sql_")
    path = os.path.join(tmp, "shop.db")
    w = item["world"]
    _build_db(path, w["names"], w["customers"], w["orders"], w["items"], w.get("refunds"))
    msgs = [dict(m) for m in item["messages"]]
    info = new_info()
    try:
        for _ in range(max_turns):
            info["turns"] += 1
            msg, err, u = call(msgs, item["tools"])
            info["prompt_tokens"] += float(u.get("prompt_tokens") or 0)
            info["completion_tokens"] += float(u.get("completion_tokens") or 0)
            if err:
                info["error"] = err
                return "", msgs, info
            tcs = msg.get("tool_calls") or []
            note_turn(info, msg, tcs)
            am = {"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": tcs} if tcs else {})}
            if keep_reasoning:  # interleaved thinking: hand the model its own earlier reasoning back
                r = msg.get("reasoning_content") or msg.get("reasoning")
                if r:  # Glimmer's template reads reasoning_content only; some servers answer with `reasoning`
                    am["reasoning_content"] = am["reasoning"] = r
            msgs.append(am)
            if not tcs:
                return msg.get("content") or "", msgs, info
            for tc in tcs:
                try:
                    q = json.loads(tc["function"].get("arguments") or "{}").get("query", "")
                except (json.JSONDecodeError, AttributeError):
                    q = ""
                out = _run(q, path)
                info["commands"] += 1
                info["empty_commands"] += not (q or "").strip()
                info["refused"] += out.startswith("REFUSED")
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out[:4000]})
        return "", msgs, info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def score(item: dict, text: str, calls=None) -> tuple[bool, str]:
    m = re.findall(r"\\boxed\{([^{}]*)\}", text or "")
    if not m:
        return False, "no boxed answer" if text else "no final answer (turns exhausted or error)"
    if same_answer(m[-1], item["answer"]):
        return True, "exact"
    return False, f"answered {m[-1][:40]!r} want {item['answer']!r}"
