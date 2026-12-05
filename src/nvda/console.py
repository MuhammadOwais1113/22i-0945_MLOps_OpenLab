"""Optional web form that starts a replay agent from values typed in a browser.

The graded path stays `.env` + `docker compose up`. This is a separate process: it does not change the
API service. The instructor token is held in memory only; it is never written to disk or logged.
"""
import hmac
import logging
import os
import threading

from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from .agent import Agent
from .client import MarketClient
from .config import load_config
from .metrics import Metrics

MIN_CODE = 12


class Start(BaseModel):
    market_url: str
    session_id: str
    token: str


def _default_agent(cfg, client):
    return Agent(cfg, Metrics(), client)


def create_console(env=None, make_client=MarketClient, make_agent=_default_agent):
    env = dict(os.environ if env is None else env)
    code = env.get("CONSOLE_CODE", "")
    allow_http = env.get("CONSOLE_ALLOW_HTTP") == "1"  # local mock testing only
    run = {"agent": None, "thread": None}
    lock = threading.Lock()
    app = FastAPI(title="NVDA replay console", docs_url=None, redoc_url=None, openapi_url=None)

    def error(status, message):
        return JSONResponse({"message": message}, status)

    def denied(given):
        if len(code) < MIN_CODE:
            return error(503, f"Set CONSOLE_CODE (at least {MIN_CODE} characters) on the server.")
        if not hmac.compare_digest((given or "").encode(), code.encode()):
            return error(401, "Wrong access code.")
        return None

    def running():
        return bool(run["thread"] and run["thread"].is_alive())

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    @app.post("/api/start")
    def start(body: Start, x_access_code: str = Header(default="")):
        if (bad := denied(x_access_code)):
            return bad
        url = body.market_url.strip().rstrip("/")
        if not (url.startswith("https://") or (allow_http and url.startswith("http://"))):
            return error(422, "The URL must start with https://")
        if url.endswith("/v1"):
            return error(422, "Enter the URL without /v1")
        with lock:
            if running():
                return error(409, "A replay is already running. Stop it first.")
            try:
                cfg = load_config({**env, "DATA_MODE": "replay", "MARKET_API_URL": url,
                                   "MARKET_API_TOKEN": body.token, "SESSION_ID": body.session_id})
                client = make_client(cfg.market_url, cfg.token)
                session = client.session()
            except ValueError as exc:
                return error(422, str(exc)[:200])
            except Exception as exc:  # noqa: BLE001 - never echo the request, it carries the token
                status = getattr(getattr(exc, "response", None), "status_code", None)
                reason = f"HTTP {status}" if status else type(exc).__name__
                return error(502, f"Could not read the session from that URL ({reason}).")
            if session.get("session_id") != cfg.session_id or session.get("symbol") != "NVDA":
                return error(422, "The server's session ID or symbol does not match.")
            agent = make_agent(cfg, client)
            thread = threading.Thread(target=agent.run, daemon=True, name="console-agent")
            thread.start()
            run.update(agent=agent, thread=thread)
        return {"message": "Replay started.", "phase": session.get("phase")}

    @app.post("/api/stop")
    def stop(x_access_code: str = Header(default="")):
        if (bad := denied(x_access_code)):
            return bad
        with lock:
            if run["agent"]:
                run["agent"].stop.set()
                run["thread"].join(timeout=15)
        return {"message": "Still stopping." if running() else "Stopped."}

    @app.get("/api/status")
    def status(x_access_code: str = Header(default="")):
        if (bad := denied(x_access_code)):
            return bad
        agent = run["agent"]
        if not agent:
            return {"running": False}
        keys = ("state", "last_event_id", "last_action", "drift_detected", "active_alerts",
                "last_receipt_id", "latest_prediction")
        return {"running": running(), "session_id": agent.cfg.session_id,
                "model_version": agent.registry.read()["active"],
                **{k: agent.memory.get(k) for k in keys}}

    return app


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NVDA Lab Setup</title><style>
body{font-family:system-ui,sans-serif;background:#f4f6f5;color:#12261f;max-width:640px;margin:2rem auto;padding:0 1rem}
section{background:#fff;border:1px solid #d5ddd9;border-radius:12px;padding:1.5rem;margin-bottom:1rem}
label{display:block;font-weight:600;margin:1rem 0 .3rem}
input{width:100%;box-sizing:border-box;padding:.7rem;border:1px solid #889;border-radius:8px;font-size:1rem}
button{margin-top:1rem;margin-right:.5rem;padding:.7rem 1.2rem;border:0;border-radius:8px;background:#14523d;color:#fff;font-size:1rem}
dt{font-weight:600;margin-top:.5rem}dd{margin:0;overflow-wrap:anywhere}small{color:#566}
</style></head><body>
<h1>NVDA Market Intelligence</h1>
<section><p>Start replay only when your instructor opens the session.</p>
<form id="f" autocomplete="off">
<label for="code">Access code</label><input id="code" type="password" required>
<label for="url">Market API base URL</label><input id="url" type="url" placeholder="https://market.example.com" required>
<small>Use the instructor's HTTPS URL without /v1.</small>
<label for="sid">Session ID</label><input id="sid" required>
<label for="tok">Replay token</label><input id="tok" type="password" required>
<button type="submit">Start replay</button><button type="button" id="stop">Stop</button>
</form><p id="msg" role="status"></p></section>
<section><h2>Status</h2><dl id="out"><dd>Enter the access code to see status.</dd></dl>
<small>Research simulation. Not investment advice.</small></section>
<script>
const $=id=>document.getElementById(id);
async function call(path,method,body){
  const r=await fetch(path,{method,headers:{"X-Access-Code":$("code").value,"Content-Type":"application/json"},
    body:body?JSON.stringify(body):undefined});
  return [r.ok,await r.json()];
}
$("f").onsubmit=async e=>{e.preventDefault();$("msg").textContent="Connecting...";
  const [ok,d]=await call("api/start","POST",{market_url:$("url").value,session_id:$("sid").value,token:$("tok").value});
  $("msg").textContent=d.message||"Check the fields.";if(ok)$("tok").value="";refresh();};
$("stop").onclick=async()=>{const [,d]=await call("api/stop","POST");$("msg").textContent=d.message;refresh();};
function row(k,v){const t=document.createElement("dt"),d=document.createElement("dd");t.textContent=k;
  d.textContent=v===null||v===undefined?"-":v;$("out").append(t,d);}
async function refresh(){
  if(!$("code").value)return;
  const [ok,d]=await call("api/status","GET");$("out").textContent="";
  if(!ok){row("Error",d.message);return;}
  row("Replay running",d.running?"yes":"no");
  if(d.session_id===undefined)return;
  const p=d.latest_prediction||{};
  [["Session",d.session_id],["Agent state",d.state],["Last event",d.last_event_id],["Last action",d.last_action],
   ["Serving model",d.model_version],["Drift detected",d.drift_detected?"yes":"no"],
   ["Active alerts",(d.active_alerts||[]).join(", ")||"none"],["Prediction status",p.status],
   ["Direction",p.direction],["Probability up",p.probability_up],["Reason",p.reason_code],
   ["Target date",p.target_date],["Receipt",d.last_receipt_id]].forEach(([k,v])=>row(k,v));
}
setInterval(refresh,3000);
</script></body></html>"""


def main():
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(create_console(), host="0.0.0.0", port=8080, log_level="warning")


if __name__ == "__main__":
    main()
