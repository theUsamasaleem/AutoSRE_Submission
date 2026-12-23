"""A small local web page for the demo.

    python -m autosre web          then open http://localhost:8000

The page does the same things as the command line, with buttons:
reset production, break it with one of the faults, paste a customer email
(or let the monitor raise an alert email), and then shows the agent's
harness trace, the pull request, the incident report, the reply email and
the Git history of the config repository.

Only the Python standard library is used. The server listens on 127.0.0.1,
so nobody else on the network can reach it.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .config import FAULTS, LAB_DIR, SAMPLES_DIR

WATCHED = ("pull_requests", "reports", "mail/inbox", "mail/outbox")
LAST = {"output": "", "new_files": []}      # last result, so a page refresh keeps showing it


class FormReviewer:
    """The approval decision is chosen on the web page before the agent runs."""

    def __init__(self, approve: bool) -> None:
        self.approve = approve
        self.name = "on-call engineer (web page)"

    def review(self, pr) -> tuple:
        if self.approve:
            return True, "approved on the web page by the on-call engineer"
        return False, "rejected on the web page by the on-call engineer"


def _lab_files() -> set:
    out = set()
    for d in WATCHED:
        folder = LAB_DIR / d
        if folder.exists():
            out |= {str(p.relative_to(LAB_DIR)) for p in folder.iterdir() if p.is_file()}
    return out


def _run(fn, *a, **kw) -> dict:
    """Run a CLI function, capture what it prints and which lab files it created."""
    before = _lab_files()
    buf = io.StringIO()
    ok = True
    with contextlib.redirect_stdout(buf):
        try:
            fn(*a, **kw)
        except SystemExit as e:
            print(e)
            ok = False
        except Exception:
            traceback.print_exc(file=buf)
            ok = False
    new = sorted(_lab_files() - before)
    new = [f for f in new if not f.endswith(".json")]
    return {"ok": ok, "output": buf.getvalue(), "new_files": new}


def _status() -> str:
    from .__main__ import show_status
    from .lab import Lab
    if not (LAB_DIR / "production.json").exists():
        return "No lab yet. Press 'Reset production' first."
    lab = Lab.open(LAB_DIR)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        show_status(lab)
    inj = lab.state.get("injected")
    return buf.getvalue() + (f"\n (injected fault, hidden from the agent: {inj['fault']})" if inj else "")


def _git_log() -> str:
    from .lab import Lab
    if not (LAB_DIR / "production.json").exists():
        return ""
    return Lab.open(LAB_DIR).repo.log()


# ---------------------------------------------------------------- actions
def act_reset(body):
    from .__main__ import cmd_reset
    return _run(cmd_reset, argparse.Namespace(seed=1))


def act_inject(body):
    from .__main__ import cmd_inject
    fault = body.get("fault")
    if fault not in FAULTS:
        return {"ok": False, "output": f"unknown fault {fault!r}", "new_files": []}
    return _run(cmd_inject, argparse.Namespace(fault=fault, severity=None, no_wait=False))


def act_email(body):
    from . import mail
    from .__main__ import handle_email_text
    from .lab import Lab
    text = (body.get("text") or "").strip()
    if not text:
        return {"ok": False, "output": "The email box is empty. Paste an email first.", "new_files": []}
    if not (LAB_DIR / "production.json").exists():
        return {"ok": False, "output": "No lab yet. Press 'Reset production' first.", "new_files": []}

    def go():
        lab = Lab.open(LAB_DIR)
        name = f"web-{lab.state['next_incident']:04d}.eml"
        mail.save(lab.inbox, name, text + "\n")
        print(f"Email saved to {lab.inbox / name}")
        handle_email_text(lab, text, argparse.Namespace(), name,
                          reviewer=FormReviewer(body.get("decision") != "reject"))
    return _run(go)


def act_watch(body):
    from . import __main__ as cli
    original = cli.reviewer_from
    cli.reviewer_from = lambda args: FormReviewer(body.get("decision") != "reject")
    try:
        return _run(cli.cmd_watch, argparse.Namespace(max_steps=200))
    finally:
        cli.reviewer_from = original


def act_setup(body):
    """Prepare one test scenario: reset, inject its fault, hand back its email."""
    from .scenarios import SCENARIOS
    sc = next((x for x in SCENARIOS if x[0] == int(body.get("n", 0))), None)
    if sc is None:
        return {"ok": False, "output": "unknown scenario", "new_files": []}
    n, fault, mail_file, dec, exp, note = sc
    r = act_reset({})
    if fault:
        r2 = act_inject({"fault": fault})
        r["output"] += "\n" + r2["output"]
    r["output"] = (f"SCENARIO {n} is ready.\n  injected : {fault or 'nothing (healthy system)'}\n"
                   f"  email    : {mail_file} (loaded in the box)\n  approval : {dec}\n"
                   f"  expected : {exp.upper()}\n  why      : {note}\n\n"
                   f"Now press 'Send email to the agent'.\n\n" + r["output"])
    r["email"] = (SAMPLES_DIR / "emails" / mail_file).read_text()
    r["decision"] = dec
    r["new_files"] = []
    return r


def act_scenarios(body):
    from .__main__ import load_model
    from .scenarios import run_all
    return _run(lambda: run_all(load_model()))


ACTIONS = {"reset": act_reset, "inject": act_inject, "email": act_email, "watch": act_watch,
           "setup": act_setup, "scenarios": act_scenarios}


# ---------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, data, ctype="application/json"):
        raw = data if isinstance(data, bytes) else (
            json.dumps(data).encode() if ctype == "application/json" else data.encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        from urllib.parse import parse_qs, urlparse
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            return self._send(200, PAGE, "text/html")
        if u.path == "/api/state":
            from .scenarios import SCENARIOS
            return self._send(200, {"status": _status(), "git": _git_log(), "last": LAST,
                                    "samples": sorted(p.name for p in (SAMPLES_DIR / "emails").iterdir()),
                                    "scenarios": [{"n": n, "fault": f, "email": e, "decision": d,
                                                   "expected": x, "note": t}
                                                  for n, f, e, d, x, t in SCENARIOS]})
        if u.path == "/api/sample":
            p = (SAMPLES_DIR / "emails" / q.get("name", [""])[0]).resolve()
            if p.parent != (SAMPLES_DIR / "emails").resolve() or not p.is_file():
                return self._send(404, {"error": "no such sample"})
            return self._send(200, {"text": p.read_text()})
        if u.path == "/api/file":
            p = (LAB_DIR / q.get("path", [""])[0]).resolve()
            if LAB_DIR.resolve() not in p.parents or not p.is_file():
                return self._send(404, {"error": "no such file"})
            return self._send(200, {"text": p.read_text()})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        name = self.path.rsplit("/", 1)[-1]
        if not self.path.startswith("/api/") or name not in ACTIONS:
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        result = ACTIONS[name](body)
        LAST.update(output=result.get("output", ""), new_files=result.get("new_files", []))
        self._send(200, result)


def serve(port: int = 8000) -> None:
    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"AutoSRE web page running at  http://localhost:{port}")
    print("Open that address in a browser. Press Ctrl-C here to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoSRE Console</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--ink:#1d2330;--mut:#5f6b7a;--line:#d9dee5;--acc:#1f5fbf;--ok:#1d7a46;--bad:#b3261e;--pre:#10151f;--preink:#e6edf3}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
header{background:#14213d;color:#fff;padding:14px 20px}header h1{margin:0;font-size:20px}header p{margin:2px 0 0;color:#c7d0e0;font-size:13px}
main{max-width:1300px;margin:0 auto;padding:16px;display:grid;grid-template-columns:420px minmax(0,1fr);gap:16px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:16px}
h2{font-size:15px;margin:0 0 10px}.step{display:inline-block;background:var(--acc);color:#fff;border-radius:50%;width:22px;height:22px;text-align:center;line-height:22px;font-size:12px;margin-right:6px}
button{background:var(--acc);color:#fff;border:0;border-radius:6px;padding:8px 12px;font-size:14px;cursor:pointer;margin:2px 4px 2px 0}
button.sec{background:#e8edf5;color:var(--ink)}button:disabled{opacity:.5;cursor:wait}
select,textarea{width:100%;font:inherit;border:1px solid var(--line);border-radius:6px;padding:8px}
textarea{height:190px;font-family:ui-monospace,Consolas,monospace;font-size:13px}
pre{background:var(--pre);color:var(--preink);padding:12px;border-radius:6px;overflow:auto;font-size:12.5px;white-space:pre;margin:0;max-height:520px}
.mut{color:var(--mut);font-size:13px}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
table{width:100%;border-collapse:collapse;font-size:13px}td{border-top:1px solid var(--line);padding:5px 4px;vertical-align:top}
td button{padding:4px 8px;font-size:12px;white-space:nowrap}td:last-child{width:70px;text-align:right}td:first-child{width:24px}.exp{font-weight:600}
.tabs button{background:#e8edf5;color:var(--ink);font-size:12.5px}.tabs button.on{background:var(--acc);color:#fff}
label{font-size:14px;margin-right:12px}
</style></head><body>
<header><h1>AutoSRE Console</h1><p>Email in, diagnosis from telemetry, fix as a Git pull request, verified recovery</p></header>
<main>
<div>
 <div class="card"><h2>Quick test scenarios</h2>
  <p class="mut" style="margin-top:0">Press <b>Set up</b>: production is reset, the fault is injected and the email is loaded. Then press <b>Send email to the agent</b> below.</p>
  <div id="scen" style="max-height:330px;overflow:auto"></div>
  <button class="sec" style="margin-top:8px" onclick="act('scenarios')">Run all 16 scenarios automatically</button></div>
 <div class="card"><h2><span class="step">1</span>Start with a healthy system</h2>
  <button onclick="act('reset')">Reset production</button>
  <p class="mut">Creates a fresh simulated service (gateway, orders, database) and a fresh Git config repo.</p></div>
 <div class="card"><h2><span class="step">2</span>Break production</h2>
  <div class="row"><select id="fault" style="flex:1">
   <option value="missing_config">missing_config (orders loses its db_url)</option>
   <option value="traffic_overload">traffic_overload (traffic spike on gateway)</option>
   <option value="disk_full">disk_full (database disk fills up)</option></select>
  <button onclick="act('inject',{fault:val('fault')})">Inject fault</button></div>
  <p class="mut">The agent is never told which fault this is. It has to find out from metrics and logs.</p></div>
 <div class="card"><h2><span class="step">3</span>Trigger the agent</h2>
  <div class="row" style="margin-bottom:6px"><span class="mut">Load a sample email:</span>
   <select id="samples" style="flex:1" onchange="loadSample(this.value)"><option value="">choose ...</option></select></div>
  <textarea id="email" placeholder="Paste a customer email or a single sentence, e.g.&#10;checkout is throwing errors, please fix"></textarea>
  <div style="margin:8px 0"><span class="mut">If the fix needs approval:</span><br>
   <label><input type="radio" name="dec" value="approve" checked> Approve</label>
   <label><input type="radio" name="dec" value="reject"> Reject</label></div>
  <button onclick="act('email',{text:val('email'),decision:dec()})">Send email to the agent</button>
  <button class="sec" onclick="act('watch',{decision:dec()})">Or: let the monitor send an alert</button>
 </div>
 <div class="card"><h2>Production now</h2><pre id="status" style="max-height:260px"></pre></div>
</div>
<div>
 <div class="card"><h2>Agent output</h2><pre id="out">Press a button on the left. The agent's numbered tool calls appear here.</pre></div>
 <div class="card"><h2>What the agent left behind</h2>
  <div class="tabs row" id="files"><span class="mut">Pull request, incident report and emails appear here after a run.</span></div>
  <pre id="file" style="margin-top:8px">-</pre></div>
 <div class="card"><h2>Git history of the config repository</h2><pre id="git">-</pre></div>
</div>
</main>
<script>
const $=id=>document.getElementById(id), val=id=>$(id).value;
const dec=()=>document.querySelector('input[name=dec]:checked').value;
async function refresh(){const s=await (await fetch('/api/state')).json();
 $('status').textContent=s.status;$('git').textContent=s.git||'-';
 if(first){first=false;if(s.last&&s.last.output)render(s.last)}
 if($('samples').options.length<2){for(const n of s.samples){const o=document.createElement('option');o.value=n;o.textContent=n;$('samples').appendChild(o)}}
 if(!$('scen').childElementCount){const t=document.createElement('table');
  for(const c of s.scenarios){const tr=t.insertRow();
   tr.innerHTML=`<td>${c.n}</td><td><b>${c.fault||'nothing'}</b> + ${c.email}${c.decision==='reject'?' <i>(reject)</i>':''}<br>expected: <span class="exp">${c.expected.toUpperCase()}</span><br><span class="mut">${c.note}</span></td><td></td>`;
   const b=document.createElement('button');b.textContent='Set up';b.onclick=()=>setup(c.n);tr.cells[2].appendChild(b)}
  $('scen').appendChild(t)}}
async function loadSample(n){if(n)$('email').value=(await (await fetch('/api/sample?name='+encodeURIComponent(n))).json()).text}
async function setup(n){const r=await act('setup',{n});if(r&&r.email!==undefined){$('email').value=r.email;
 document.querySelector(`input[name=dec][value=${r.decision}]`).checked=true;$('email').scrollIntoView({behavior:'smooth',block:'center'})}}
async function act(name,body={}){document.querySelectorAll('button').forEach(b=>b.disabled=true);$('out').textContent='Working ...';
 let r;try{r=await (await fetch('/api/'+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
  render(r);
 }catch(e){$('out').textContent='Error: '+e}
 document.querySelectorAll('button').forEach(b=>b.disabled=false);refresh();return r}
function render(r){$('out').textContent=r.output||'(no output)';
 if(r.new_files&&r.new_files.length){const f=$('files');f.innerHTML='';
  const order=x=>x.startsWith('pull_requests')?0:x.startsWith('reports')?1:x.includes('outbox')?2:3;
  const files=[...r.new_files].sort((a,b)=>order(a)-order(b));
  for(const p of files){const b=document.createElement('button');b.textContent=p;b.onclick=()=>show(p,b);f.appendChild(b)}
  show(files[0],f.firstChild)}}
let first=true;
async function show(p,btn){document.querySelectorAll('#files button').forEach(b=>b.classList.remove('on'));if(btn)btn.classList.add('on');
 $('file').textContent=(await (await fetch('/api/file?path='+encodeURIComponent(p))).json()).text||'-'}
refresh();
</script></body></html>
"""
