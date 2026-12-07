"""Independent solver for the hard families: reads only the materialized files or database, never generator internals."""
import csv, glob, gzip, io, json, os, re, sqlite3, sys, tempfile, shutil
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from probe import shellagent as sa, shellhard as sh, sqlagent as sq, sqlhard as sqh
from probe.shellagent import same_answer

def norm_id(x):
    x = str(x).strip()
    return int(x[4:]) if x.upper().startswith("ORD-") else int(x)

def read(path):
    return gzip.open(path, "rt").read() if path.endswith(".gz") else open(path).read()

def shell_solve(item):
    root = sa._materialize(item["files"])
    try:
        orders = []
        for p in glob.glob(f"{root}/project/exports/*/*.csv"):
            txt = read(p); first = txt.splitlines()[0]
            delim = max([",", ";", "\t"], key=first.count)
            rd = list(csv.reader(io.StringIO(txt), delimiter=delim))
            hdr = rd[0]
            col = {k: next(i for i, h in enumerate(hdr) if h in v) for k, v in sa.HEADERS.items()}
            for r in rd[1:]:
                if r and r[col["id"]] != "TOTAL":
                    orders.append((int(r[col["id"]]), int(r[col["amount"]]), r[col["status"]]))
        shipped = set()
        for p in glob.glob(f"{root}/project/var/log/fulfil/shipments.log*"):
            for line in read(p).splitlines():
                if not line.strip(): continue
                if line.startswith("{"):
                    d = json.loads(line)
                    if d["evt"] == "shipped": shipped.add(int(d["order_id"]))
                else:
                    if " shipped " in line: shipped.add(norm_id(re.search(r"order=(\S+)", line).group(1)))
        if item["subtype"] == "reconcile_ids":
            return str(sum(1 for i, _, _ in orders if i not in shipped))
        own = {}
        for p in glob.glob(f"{root}/project/crm/order_owners.*"):
            txt = read(p); delim = "\t" if p.endswith(".tsv") else ","
            for r in list(csv.reader(io.StringIO(txt), delimiter=delim))[1:]:
                if r: own[norm_id(r[0])] = r[1]
        ref = {}
        for p in glob.glob(f"{root}/project/events/refunds*.jsonl"):
            for line in read(p).splitlines():
                if not line.strip(): continue
                d = json.loads(line)
                if "amount_cents" in d: i, a = int(d["order_id"]), d["amount_cents"] / 100
                else: i, a = norm_id(d["order"]), float(d["amount"].lstrip("$"))
                ref[i] = ref.get(i, 0) + a
        net = {}
        for i, amt, st in orders:
            if st == "paid": net[own[i]] = net.get(own[i], 0) + amt - ref.get(i, 0)
        return max(net, key=net.get)
    finally:
        shutil.rmtree(root, ignore_errors=True)

def sql_solve(item):
    tmp = tempfile.mkdtemp(); path = os.path.join(tmp, "db.sqlite"); w = item["world"]
    sq._build_db(path, w["names"], w["customers"], w["orders"], w["items"], w.get("refunds"))
    con = sqlite3.connect(path)
    tabs = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
    cols = {t: [r[1] for r in con.execute(f"pragma table_info({t})")] for t in tabs}
    tc = next(t for t in tabs if "email" in cols[t]); to = next(t for t in tabs if "customer_id" in cols[t])
    tr = next(t for t in tabs if t in sqh.T_REF)
    ct = next(c for c in cols[to] if c in sq.C_TOTAL); cs = next(c for c in cols[to] if c in sq.C_STATUS)
    ro = next(c for c in cols[tr] if c in sqh.C_REF_ORDER); ra = next(c for c in cols[tr] if c in sqh.C_REF_AMT)
    money = lambda c: f"CAST(REPLACE({c},'$','') AS REAL)"
    base = (f"FROM {to} o JOIN {tc} c ON c.id=o.customer_id WHERE LOWER(o.{cs})='paid' AND c.is_deleted=0")
    if item["subtype"] == "net_revenue_country":
        cc = re.search(r"country '(\w+)'", item["messages"][-1]["content"]).group(1)
        q = (f"SELECT ROUND(SUM({money('o.'+ct)} - COALESCE((SELECT SUM({money('r.'+ra)}) FROM {tr} r WHERE r.{ro}=o.id),0)),2) "
             f"{base} AND c.country='{cc}'")
        v = con.execute(q).fetchone()[0]; out = f"{v:.2f}"
    else:
        net = f"{money('o.'+ct)} - COALESCE((SELECT SUM({money('r.'+ra)}) FROM {tr} r WHERE r.{ro}=o.id),0)"
        q = (f"SELECT ROUND(SUM(s),2) FROM (SELECT LOWER(c.email) e, COUNT(DISTINCT SUBSTR(o.created,1,7)) m, SUM({net}) s {base} "
             f"GROUP BY LOWER(c.email) HAVING m>=2)")
        out = f"{con.execute(q).fetchone()[0]:.2f}"
    con.close(); shutil.rmtree(tmp, ignore_errors=True)
    return out

