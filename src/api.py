"""Web API for the triage tool (FastAPI). Run: uvicorn api:app --host 0.0.0.0 --port 8000 (from src/).
  GET  /health                    liveness, model version
  POST /v1/score                  multipart upload of one STDF / E142 / CSV / .npz file -> JSON results per wafer
       ?e142=true                 also return each wafer's E142 map with the call (as XML text)
  GET  /v1/alerts                 current trend alerts from the history store (see trends.py)
  GET  /v1/history?since=ISO      scored wafers from the history store
Optional API key: set WT_API_KEY and send it as the X-API-Key header. Upload size limit: WT_MAX_UPLOAD_MB (default 200)."""
import os, tempfile, io, secrets
from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Query
import triage_service as ts
from results_store import Store

app = FastAPI(title="Wafer map triage", version="1.0")
MAX = int(os.environ.get("WT_MAX_UPLOAD_MB", "200")) * 1024 * 1024


def _auth(key):
    want = os.environ.get("WT_API_KEY")
    if want and not (key and secrets.compare_digest(key, want)): raise HTTPException(401, "missing or wrong X-API-Key")


@app.get("/health")
def health():
    s = ts.settings(); return {"status": "ok", "model_version": ts.model_version(s), "no_review": s["no_review"], "engine": ts._engine()[1]}


@app.post("/v1/score")
async def score(file: UploadFile = File(...), e142: bool = False, x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)
    data = await file.read(MAX + 1)
    if len(data) > MAX: raise HTTPException(413, "file larger than %d MB" % (MAX // 2 ** 20))
    suffix = os.path.splitext(file.filename or "")[1].lower()[:8]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "upload" + suffix); open(p, "wb").write(data)
        try: wafers, res = ts.score_files([p])
        except ValueError as e: raise HTTPException(422, str(e))
        for r in res: r["source"] = file.filename
        if e142:
            from fab_io import write_e142
            for w, r in zip(wafers, res):
                q = os.path.join(d, "w.xml"); write_e142(q, w, r); r["e142_xml"] = open(q).read()
    return {"wafers": len(res), "called_defective": sum(r["predicted"] not in ("none", "clean") for r in res), "results": res}


@app.get("/v1/alerts")
def alerts(x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)
    from trends import compute_alerts
    from trends import CFG
    s = ts.settings(); pc = ts.product_config(s)
    return compute_alerts(Store(s["db"]).rows(), CFG, lambda p: pc.alert_cfg(p, CFG))


@app.get("/v1/history")
def history(since: str | None = Query(default=None), x_api_key: str | None = Header(default=None)):
    _auth(x_api_key)
    return Store(ts.settings()["db"]).rows(since)
