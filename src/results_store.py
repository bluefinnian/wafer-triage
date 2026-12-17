"""History of every scored wafer (SQLite, standard library only): the base for trend alerts and audits.
One row per wafer per scoring run. Thread-safe enough for one API process (one connection per call)."""
import sqlite3, json, os, datetime

SCHEMA = """CREATE TABLE IF NOT EXISTS wafers (
  id INTEGER PRIMARY KEY, scored_utc TEXT, start_time TEXT, lot TEXT, wafer TEXT, product TEXT, tester TEXT, source TEXT,
  grid TEXT, n_die INTEGER, n_fail INTEGER, call TEXT, defect_types TEXT, reason TEXT, p_any_defect REAL, novelty REAL,
  model_version TEXT, extra TEXT);
CREATE INDEX IF NOT EXISTS ix_lot ON wafers(lot); CREATE INDEX IF NOT EXISTS ix_time ON wafers(start_time);"""


class Store:
    def __init__(self, path):
        self.path = path; os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with self._c() as c: c.executescript(SCHEMA)

    def _c(self): return sqlite3.connect(self.path, timeout=30)

    def add(self, results, model_version=""):
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        with self._c() as c:
            c.executemany("INSERT INTO wafers (scored_utc,start_time,lot,wafer,product,tester,source,grid,n_die,n_fail,call,defect_types,reason,p_any_defect,novelty,model_version,extra) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          [(now, r.get("start_time") or now, r.get("lot", ""), r.get("wafer", ""), r.get("product", ""), r.get("tester", ""), r.get("source", ""),
                            r.get("grid", ""), r.get("n_die", 0), r.get("n_fail", 0), r.get("predicted", ""), r.get("defect_types", ""), r.get("reason", ""),
                            r.get("p_any_defect"), r.get("novelty"), model_version, json.dumps({"bins": r.get("bin_summary") or {}, "soft_bins": r.get("soft_bin_summary") or {},
                                                                    "sensitivity": r.get("sensitivity", "default"), "bin_note": r.get("bin_note", "")})) for r in results])

    def rows(self, since=None):
        with self._c() as c:
            c.row_factory = sqlite3.Row
            q = "SELECT * FROM wafers" + (" WHERE start_time >= ?" if since else "") + " ORDER BY start_time, id"
            return [dict(r) for r in c.execute(q, (since,) if since else ())]
