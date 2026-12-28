#!/usr/bin/env python3
"""RaterMap: localhost multi-rater disagreement workbench. Stdlib only, in-memory only. MIT."""
import csv, io, json, math, random, sys, time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

MISSING = {"", "na", "n/a", "nan", "null", "none", "?", "-"}
MAX_BODY, MAX_ITEMS, MAX_RATERS, MAX_LABELS, MAX_LEN = 1_000_000, 5000, 12, 20, 40


class DataError(ValueError):
    pass


def parse_csv(text):
    if not isinstance(text, str) or len(text) > MAX_BODY:
        raise DataError("CSV missing or too large")
    try:
        rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    except csv.Error as e:
        raise DataError("Malformed CSV: %s" % e)
    if len(rows) < 2:
        raise DataError("Need a header and at least one data row")
    if len(rows) - 1 > MAX_ITEMS:
        raise DataError("Too many items (max %d)" % MAX_ITEMS)
    head = [h.strip() for h in rows[0]]
    if len(head) < 3 or len(set(head)) != len(head) or "" in head:
        raise DataError("Header needs unique names: item_id, 2+ raters, optional gold")
    gi = next((i for i, h in enumerate(head) if h.lower() == "gold"), None)
    ri = [i for i in range(1, len(head)) if i != gi]
    if len(ri) < 2 or len(ri) > MAX_RATERS:
        raise DataError("Need 2 to %d rater columns" % MAX_RATERS)
    ids, M, gold, seen = [], [[] for _ in ri], [], set()
    for n, r in enumerate(rows[1:], 2):
        if len(r) != len(head):
            raise DataError("Row %d has %d fields, expected %d" % (n, len(r), len(head)))
        iid = r[0].strip()
        if not iid or len(iid) > MAX_LEN or iid in seen:
            raise DataError("Row %d: empty, long or duplicate item_id" % n)
        seen.add(iid)
        ids.append(iid)
        for k, c in enumerate(ri):
            M[k].append(clean(r[c], n))
        gold.append(clean(r[gi], n) if gi is not None else None)
    labels = {v for col in M for v in col if v is not None}
    if len(labels) > MAX_LABELS:
        raise DataError("Too many distinct labels (max %d)" % MAX_LABELS)
    return {"ids": ids, "raters": [head[i] for i in ri], "labels": M, "gold": gold,
            "classes": sorted(labels)}


def clean(v, n):
    v = v.strip()
    if v.lower() in MISSING:
        return None
    if len(v) > MAX_LEN:
        raise DataError("Row %d: label too long" % n)
    return v


def kappa(pairs):
    """Cohen's kappa over (a, b) pairs; None if undefined."""
    n = len(pairs)
    if n < 2:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in ca) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1 - pe)


def entropy(votes):
    t = sum(votes.values())
    return -sum(c / t * math.log2(c / t) for c in votes.values()) if t else 0.0


def kappa_matrix(M, skip=frozenset()):
    n = len(M)
    K = [[None] * n for _ in range(n)]
    O = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            pr = [(a, b) for x, (a, b) in enumerate(zip(M[i], M[j]))
                  if a is not None and b is not None and x not in skip]
            O[i][j] = O[j][i] = len(pr)
            if i != j:
                K[i][j] = K[j][i] = kappa(pr)
    return K, O


def mean_kappa(K):
    v = [K[i][j] for i in range(len(K)) for j in range(i + 1, len(K)) if K[i][j] is not None]
    return sum(v) / len(v) if v else None


def majority(votes):
    return min(votes, key=lambda l: (-votes[l], l)) if votes else None


def check_decisions(p, d):
    if not isinstance(d, dict) or len(d) > MAX_ITEMS:
        raise DataError("decisions must be an object")
    pos = {k: i for i, k in enumerate(p["ids"])}
    out = {}
    for k, v in d.items():
        if k not in pos:
            raise DataError("Unknown item in decisions")
        if not isinstance(v, str) or not v.strip() or len(v) > MAX_LEN:
            raise DataError("Invalid decision label")
        out[pos[k]] = v.strip()
    return out


def analyze(p, decisions=None):
    t0 = time.perf_counter()
    dec = check_decisions(p, decisions or {})
    M, R = p["labels"], p["raters"]
    K, O = kappa_matrix(M)
    disputes = []
    for x, iid in enumerate(p["ids"]):
        votes = Counter(c[x] for c in M if c[x] is not None)
        if len(votes) > 1:
            disputes.append({"id": iid, "entropy": entropy(votes), "n": sum(votes.values()),
                             "votes": dict(sorted(votes.items())), "decision": dec.get(x)})
    disputes.sort(key=lambda d: (-d["entropy"], -d["n"], d["id"]))
    raw = mean_kappa(K)
    shifts = {"raw_kappa": raw, "residual_kappa": None, "n_decided": len(dec), "vs_decision": []}
    if dec:
        shifts["residual_kappa"] = mean_kappa(kappa_matrix(M, frozenset(dec))[0])
        for r, col in zip(R, M):
            pr = [(col[x], v) for x, v in dec.items() if col[x] is not None]
            shifts["vs_decision"].append({"rater": r, "n": len(pr),
                "agree": sum(a == b for a, b in pr) / len(pr) if pr else None})
    gold = None
    if any(g is not None for g in p["gold"]):
        G = p["gold"]
        acc = lambda pr: sum(a == b for a, b in pr) / len(pr) if pr else None
        maj = []
        for x, g in enumerate(G):
            m = majority(Counter(c[x] for c in M if c[x] is not None))
            if g is not None and m is not None:
                maj.append((m, g))
        gold = {"raters": [{"rater": r, "accuracy": acc([(c[x], G[x]) for x in range(len(G))
                            if c[x] is not None and G[x] is not None])} for r, c in zip(R, M)],
                "majority_accuracy": acc(maj),
                "decision_accuracy": acc([(v, G[x]) for x, v in dec.items() if G[x] is not None]),
                "n_gold": sum(g is not None for g in G)}
    return {"raters": R, "n_items": len(p["ids"]), "classes": p["classes"], "kappa": K,
            "overlap": O, "mean_kappa": raw, "n_disputes": len(disputes),
            "disputes": disputes[:60], "shifts": shifts, "gold": gold,
            "ms": (time.perf_counter() - t0) * 1000}


def safe_cell(s):
    s = str(s)
    return "'" + s if s[:1] in "=+-@\t\r" else s


def export_csv(p, decisions):
    dec = check_decisions(p, decisions)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["item_id", "decision", "entropy_bits", "n_votes", "votes"])
    for x in sorted(dec):
        votes = Counter(c[x] for c in p["labels"] if c[x] is not None)
        w.writerow([safe_cell(p["ids"][x]), safe_cell(dec[x]), "%.4f" % entropy(votes),
                    sum(votes.values()), safe_cell(";".join("%s=%d" % kv for kv in sorted(votes.items())))])
    return out.getvalue()


def synthetic_csv(seed=7, n_items=120):
    rng = random.Random(seed)
    classes = ["pos", "neu", "neg", "mixed"]
    names = ["ana", "bo", "cy", "di", "ev"]
    acc = [0.92, 0.84, 0.76, 0.68, 0.58]
    miss = [0.10, 0.20, 0.25, 0.30, 0.15]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["item_id"] + names + ["gold"])
    for i in range(n_items):
        g = rng.choices(classes, [4, 3, 3, 1])[0]
        hard = rng.random() < 0.3
        row = ["it%03d" % i]
        for a, m in zip(acc, miss):
            if rng.random() < m:
                row.append("")
            elif rng.random() < a - (0.3 if hard else 0):
                row.append(g)
            else:
                row.append(rng.choice([c for c in classes if c != g]))
        w.writerow(row + [g if rng.random() < 0.6 else ""])
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "RaterMap"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(b)

    def host_ok(self):
        port = self.server.server_address[1]
        ok = {"127.0.0.1:%d" % port, "localhost:%d" % port}
        if self.headers.get("Host") not in ok:
            return False
        o = self.headers.get("Origin")
        return o is None or o in ("http://127.0.0.1:%d" % port, "http://localhost:%d" % port)

    def do_GET(self):
        if not self.host_ok():
            return self.send(403, {"error": "Bad host"})
        u = urlsplit(self.path)
        if u.path == "/":
            return self.send(200, PAGE.encode(), "text/html")
        if u.path == "/api/demo":
            try:
                seed = int(parse_qs(u.query).get("seed", ["7"])[0])
                if not 0 <= seed <= 10**9:
                    raise ValueError
            except ValueError:
                return self.send(400, {"error": "seed must be an integer 0..1e9"})
            text = synthetic_csv(seed)
            r = analyze(parse_csv(text))
            r["csv"], r["seed"] = text, seed
            return self.send(200, r)
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        if not self.host_ok():
            return self.send(403, {"error": "Bad host"})
        path = urlsplit(self.path).path
        if path not in ("/api/analyze", "/api/export"):
            return self.send(404, {"error": "Not found"})
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.send(411, {"error": "Content-Length required"})
        if n < 0 or n > MAX_BODY:
            return self.send(413, {"error": "Body too large"})
        try:
            req = json.loads(self.rfile.read(n))
            if not isinstance(req, dict):
                raise DataError("Body must be an object")
            p = parse_csv(req.get("csv"))
            d = req.get("decisions", {})
            if path == "/api/export":
                return self.send(200, {"csv": export_csv(p, d)})
            return self.send(200, analyze(p, d))
        except (DataError, ValueError, UnicodeDecodeError) as e:
            return self.send(400, {"error": str(e)[:200]})


def make_server(port=0):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RaterMap</title><style>
:root{--ink:#1d2a2f;--mut:#667a80;--bg:#f4f1ea;--card:#fffdf8;--ac:#0e7c86;--ac2:#c2410c;--ln:#ded8c9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 "Avenir Next",Seravek,"Gill Sans",sans-serif}
header{display:flex;gap:12px;align-items:center;padding:14px 20px;border-bottom:1px solid var(--ln)}
h1{font:600 22px Georgia,"Iowan Old Style",serif;margin:0;letter-spacing:-.5px}h1 small{display:block;font:12px sans-serif;color:var(--mut);letter-spacing:0}
h2{font:600 11px sans-serif;text-transform:uppercase;letter-spacing:.12em;color:var(--mut);margin:0 0 10px}
main{max-width:1180px;margin:0 auto;padding:16px;display:grid;gap:14px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button,.file,input{font:inherit;border:1px solid var(--ink);background:var(--card);color:var(--ink);padding:6px 11px;border-radius:6px;cursor:pointer}
button.p{background:var(--ink);color:#fff}button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid var(--ac);outline-offset:1px}
input[type=number]{width:90px;cursor:text}.file input{display:none}
textarea{width:100%;height:84px;font:12px ui-monospace,Menlo,monospace;border:1px solid var(--ln);border-radius:6px;padding:8px;background:var(--card)}
#resultSummary{padding:11px 14px;border-left:4px solid var(--ac);background:var(--card);font-weight:600}#resultSummary.err{border-color:var(--ac2);color:var(--ac2)}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(340px,1fr))}
.card{background:var(--card);border:1px solid var(--ln);border-radius:10px;padding:14px;overflow:auto}
table{border-collapse:collapse;font:12px ui-monospace,Menlo,monospace}td,th{padding:5px 8px;text-align:center;border:1px solid var(--bg)}th{color:var(--mut);font-weight:600}
.d{display:grid;grid-template-columns:70px 1fr;gap:4px 10px;padding:8px 0;border-top:1px solid var(--ln);align-items:center}
.eb{height:7px;background:var(--ln);border-radius:4px}.eb i{display:block;height:100%;background:var(--ac2);border-radius:4px}
.v{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:5px}.v button{padding:2px 8px;font-size:12px}.v button.on{background:var(--ac);border-color:var(--ac);color:#fff}
.kv{display:flex;justify-content:space-between;border-top:1px solid var(--ln);padding:5px 0;font-variant-numeric:tabular-nums}
.gold{border-top:2px dashed var(--ac2);margin-top:12px;padding-top:10px}.gold h2{color:var(--ac2)}.mut{color:var(--mut)}
</style></head><body>
<header><svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true"><circle cx="15" cy="15" r="11" fill="#0e7c86" opacity=".8"/><circle cx="26" cy="15" r="11" fill="#c2410c" opacity=".65"/><circle cx="20.5" cy="26" r="11" fill="#1d2a2f" opacity=".6"/></svg>
<h1>RaterMap<small>Categorical rater disagreement, adjudication and agreement shift. Runs on this machine only.</small></h1></header>
<main><section class="card"><div class="bar"><label>Seed <input id="seed" type="number" min="0" max="1000000000" value="7"></label>
<button id="demoRun" class="p">Run seeded demo</button><label class="file">Import CSV<input id="file" type="file" accept=".csv,text/csv"></label>
<button id="go">Analyze pasted CSV</button><button id="exp">Export decisions</button>
<button id="saveSession">Save session</button><label class="file">Restore session<input id="restoreSession" type="file" accept=".json,application/json"></label>
<small>Session JSON contains the last analyzed CSV and decisions. Keep it private. Unsaved text edits are excluded.</small></div>
<p class="mut" style="margin:8px 0">Columns: item_id, one column per rater, optional <b>gold</b> (reference only, never counted as a rater). Blank, NA or ? means missing.</p>
<textarea id="csv" spellcheck="false" aria-label="CSV data"></textarea></section>
<div id="resultSummary" role="status" aria-live="polite">Loading demo…</div>
<div class="grid"><section class="card"><h2>Cohen's kappa (pairwise)</h2><div id="kap"></div></section>
<section class="card"><h2>Overlap (items both labeled)</h2><div id="ovl"></div></section>
<section class="card"><h2>Agreement shift</h2><div id="shift"></div></section></div>
<section class="card"><h2>Disputes ranked by label entropy (bits). Click a label to adjudicate.</h2><div id="disp"></div></section></main>
<script>
const $=i=>document.getElementById(i),MAXB=1000000;let decisions={};
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
const f=(v,d=2)=>v==null?"n/a":v.toFixed(d);
async function api(p,body){const r=await fetch(p,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});
const j=await r.json().catch(()=>({error:"Bad response"}));if(!r.ok)throw new Error(j.error||r.statusText);return j}
function fail(e){const s=$("resultSummary");s.textContent="Error: "+e.message;s.className="err"}
function grid(h,names,m,fmt,col){h.replaceChildren();const t=el("table"),r0=el("tr");r0.append(el("th",0,""));
names.forEach(n=>r0.append(el("th",0,n)));t.append(r0);
m.forEach((row,i)=>{const r=el("tr");r.append(el("th",0,names[i]));row.forEach((v,j)=>{const c=el("td",0,i==j&&fmt.diag?"—":fmt(v));c.style.background=i==j?"transparent":col(v);r.append(c)});t.append(r)});h.append(t)}
function kv(h,k,v){const d=el("div","kv");d.append(el("span",0,k),el("b",0,v));h.append(d)}
function render(a,tag){
const s=$("resultSummary");s.className="";
s.textContent=`${tag}: ${a.n_items} items, ${a.raters.length} raters, mean κ ${f(a.mean_kappa)}, ${a.n_disputes} disputed, ${a.shifts.n_decided} adjudicated. Computed in ${f(a.ms,2)} ms.`;
const kf=v=>v==null?"n/a":v.toFixed(2);kf.diag=1;
grid($("kap"),a.raters,a.kappa,kf,v=>v==null?"#eee":`hsl(${v<0?15:186},55%,${100-Math.min(1,Math.abs(v))*50}%)`);
const mx=Math.max(1,...a.overlap.flat().filter((_,i)=>i%(a.raters.length+1)));const of=v=>String(v);
grid($("ovl"),a.raters,a.overlap,of,v=>`rgba(14,124,134,${.08+.5*v/mx})`);
const sh=$("shift");sh.replaceChildren();const S=a.shifts;
kv(sh,"Mean κ, all items",f(S.raw_kappa));
if(S.n_decided){kv(sh,`Mean κ, excluding ${S.n_decided} adjudicated`,f(S.residual_kappa));
kv(sh,"Shift",(S.residual_kappa==null||S.raw_kappa==null?"n/a":(S.residual_kappa-S.raw_kappa>=0?"+":"")+f(S.residual_kappa-S.raw_kappa,3)));
sh.append(el("h2",0,"Rater agreement with your decisions"));S.vs_decision.forEach(x=>kv(sh,x.rater,`${f(x.agree)} (n=${x.n})`))}
else sh.append(el("p","mut","Adjudicate disputes to see shifts."));
if(a.gold){const g=el("div","gold");g.append(el("h2",0,`Reference gold, separate from labels (${a.gold.n_gold} items)`));
a.gold.raters.forEach(x=>kv(g,x.rater+" accuracy",f(x.accuracy)));kv(g,"Majority-vote baseline",f(a.gold.majority_accuracy));
kv(g,"Your decisions vs gold",f(a.gold.decision_accuracy));sh.append(g)}
const d=$("disp");d.replaceChildren();
a.disputes.forEach(x=>{const r=el("div","d");r.append(el("b",0,x.id));const b=el("div","eb"),i=el("i");i.style.width=Math.min(100,x.entropy/Math.log2(Math.max(2,a.classes.length))*100)+"%";b.append(i);r.append(b);
const v=el("div","v");v.append(el("span","mut",`H=${f(x.entropy)} n=${x.n}`));
Object.entries(x.votes).forEach(([l,c])=>{const bt=el("button",x.decision===l?"on":"",`${l} ×${c}`);bt.onclick=()=>decide(x.id,l);v.append(bt)});
r.append(v);d.append(r)});
if(!a.disputes.length)d.append(el("p","mut","No disagreements found."));
if(a.n_disputes>a.disputes.length)d.append(el("p","mut",`Showing top ${a.disputes.length} of ${a.n_disputes}.`))}
async function run(tag,csv=$("csv").value,dec,setText){return lock(()=>step(tag,csv,dec||decisions,setText))}
let analyzedCsv="",q=Promise.resolve();
const lock=fn=>q=q.then(async()=>{
 const controls=[...document.querySelectorAll('button,input,textarea')];
 controls.forEach(c=>c.disabled=true);
 try{return await fn()}catch(e){fail(e)}finally{controls.forEach(c=>c.disabled=false)}
});
async function step(tag,csv,dec,setText){try{const a=await api("/api/analyze",{csv,decisions:dec});decisions=dec;analyzedCsv=csv;if(setText)$("csv").value=csv;render(a,tag);return true}catch(e){fail(e);return false}}
function decide(id,label){return lock(()=>{if(!analyzedCsv)return false;const d=Object.assign(Object.create(null),decisions);if(d[id]===label)delete d[id];else d[id]=label;return step("Adjudication",analyzedCsv,d,false)})}
function save(name,blob){const u=URL.createObjectURL(blob),a=el("a");a.href=u;a.download=name;a.hidden=true;document.body.append(a);a.click();a.remove();
const status=$("resultSummary");
if(status.className==="err"){
 status.className="";
 status.textContent="Downloaded "+name+" from the last valid review. "+Object.keys(decisions).length+" adjudicated.";
}
setTimeout(()=>URL.revokeObjectURL(u),1000)}
$("demoRun").onclick=()=>lock(async()=>{try{const sd=parseInt($("seed").value,10);if(!(sd>=0&&sd<=1e9))throw new Error("Seed must be 0..1000000000");
const a=await api("/api/demo?seed="+sd);decisions={};analyzedCsv=a.csv;$("csv").value=a.csv;render(a,"Seeded demo "+a.seed)}catch(e){fail(e)}});
$("go").onclick=()=>{run("Pasted CSV",$("csv").value,{},false)};
$("file").onchange=e=>{const inp=e.target,fl=inp.files[0];inp.value="";if(!fl)return;if(fl.size>MAXB)return fail(new Error("File over 1 MB"));
lock(async()=>{try{const t=await fl.text();await step("Imported "+fl.name.slice(0,40),t,{},true)}catch(x){fail(x)}})};
$("exp").onclick=async()=>{try{const csv=analyzedCsv,d={...decisions};if(!Object.keys(d).length)throw new Error("No decisions to export yet");
const j=await api("/api/export",{csv,decisions:d});save("decisions.csv",new Blob([j.csv],{type:"text/csv"}))}catch(e){fail(e)}};
$("saveSession").onclick=()=>{try{if(!analyzedCsv)throw new Error("Nothing to save yet");
const file=new Blob([JSON.stringify({format:"rater-map/1",csv:analyzedCsv,decisions})],{type:"application/json"});
if(file.size>MAXB)throw new Error("Session exceeds 1 MB. Export decisions instead.");
save("rater-map-session.json",file)}catch(e){fail(e)}};
$("restoreSession").onchange=e=>{const inp=e.target,fl=inp.files[0];inp.value="";if(!fl)return;if(fl.size>MAXB)return fail(new Error("File over 1 MB"));
lock(async()=>{try{let j;try{j=JSON.parse(await fl.text())}catch(_){throw new Error("Session file is not valid JSON")}
if(!j||typeof j!=="object"||j.format!=="rater-map/1")throw new Error("Unsupported session format");
if(typeof j.csv!=="string"||j.csv.length>MAXB)throw new Error("Session has invalid csv");
if(!j.decisions||typeof j.decisions!=="object"||Array.isArray(j.decisions))throw new Error("Session has invalid decisions");
const d=Object.create(null);for(const[k,v]of Object.entries(j.decisions)){if(typeof v!=="string")throw new Error("Session has invalid decisions");d[k]=v}
await step("Restored "+fl.name.slice(0,40),j.csv,d,true)}catch(x){fail(x)}})};
$("demoRun").click();
</script></body></html>"""


def main(argv):
    port = 8765
    if len(argv) > 1:
        try:
            port = int(argv[1])
            if not 1 <= port <= 65535:
                raise ValueError
        except ValueError:
            sys.exit("usage: python3 app.py [port 1-65535]")
    srv = make_server(port)
    print("RaterMap on http://127.0.0.1:%d (Ctrl+C to stop)" % port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main(sys.argv)
