"""Shared pieces: a cached model caller, a synthetic history generator, exact scoring. Standard library only."""
import urllib.request, hashlib, json, math, os, random, re, subprocess, tempfile, threading, time, pathlib
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = pathlib.Path(os.environ.get("CM_CACHE", ROOT / ".cache")); CACHE.mkdir(exist_ok=True)
CWD = tempfile.mkdtemp(prefix="cm-")   # an empty folder, so no project files reach the model
MODELS = dict(haiku="claude-haiku-5-5", sonnet="claude-sonnet-5-6", opus="claude-opus-5-6", granite="local:granite4.1:8b", gemma="local:gemma4:e4b")

def tokens(s): return math.ceil(len(s) / 4)          # one ruler for every strategy's budget

LIMIT_HIT = threading.Event()
def local(name, prompt, system, ctx=16384):
    """An open model through Ollama on this machine: temperature 0, no hidden reasoning. Refuses to answer from a cut-off prompt."""
    body = dict(model=name, stream=False, think=False, messages=[dict(role="system", content=system), dict(role="user", content=prompt)], options=dict(temperature=0, seed=0, num_ctx=ctx, num_predict=900))
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode()), timeout=600))
    if d.get("prompt_eval_count", 0) + d["eval_count"] >= ctx - 8: raise RuntimeError("prompt did not fit")
    return dict(text=d["message"]["content"], tin=d.get("prompt_eval_count", 0), tout=d["eval_count"], cost=0, ms=d["total_duration"] // 10**6)
def ask(model, prompt, system="Answer from the supplied material only.", tries=5):
    """One model call through the Claude Code CLI with no tools. Cached by exact input. Raises if it never succeeds."""
    mid = MODELS.get(model, model); key = hashlib.sha256(json.dumps([mid, system, prompt]).encode()).hexdigest()
    f = CACHE / f"{key}.json"
    if f.exists(): return json.loads(f.read_text())
    if mid.startswith("local:"): out = local(mid[6:], prompt, system); f.write_text(json.dumps(out)); return out
    cmd = ["claude", "-p", "--model", mid, "--system-prompt", system, "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence", "--output-format", "json"]
    why = ""
    for i in range(tries):
        if LIMIT_HIT.is_set(): raise RuntimeError("stopped: usage limit")
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=240, cwd=CWD)
            d = json.loads(p.stdout)
            if not d.get("is_error") and mid in d.get("modelUsage", {}):
                u = d["modelUsage"][mid]
                out = dict(text=d["result"], tin=u["inputTokens"] + u["cacheReadInputTokens"] + u["cacheCreationInputTokens"], tout=u["outputTokens"], cost=d["total_cost_usd"], ms=d["duration_api_ms"])
                tmp = f.with_suffix(f".{threading.get_ident()}"); tmp.write_text(json.dumps(out)); tmp.replace(f); return out
            why = str(d.get("result"))[:200]
            if "limit" in why.lower() and "reset" in why.lower(): LIMIT_HIT.set(); print("USAGE LIMIT:", why, flush=True)
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as e: why = repr(e)[:200]
        time.sleep(3 * 2 ** i + random.random())
    raise RuntimeError(f"{mid}: {why}")

def pmap(fn, items, workers=int(os.environ.get("CM_WORKERS", 10))):
    """Run in parallel. A failed item is returned as an error row, never dropped silently."""
    def one(x):
        try: return fn(x)
        except Exception as e: return dict(error=repr(e)[:300], item=str(x)[:200])
    with ThreadPoolExecutor(workers) as ex: return list(ex.map(one, items))

def save(name, rows, **meta):
    bad = sum("error" in r for r in rows if isinstance(r, dict))
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(dict(meta=dict(meta, when=time.strftime("%Y-%m-%d %H:%M"), n=len(rows), errors=bad), rows=rows), indent=0))
    print(f"{name}: {len(rows)} rows, {bad} errors")

def norm(s): return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
def final(text):
    m = re.findall(r"ANSWER:\s*(.+)", text); return (m[-1] if m else text.strip().split("\n")[-1]).strip().strip("*` ")
def right(text, gold):
    """Exact match after normalising case and punctuation. UNKNOWN is the only correct reply to an unanswerable question."""
    a, g = norm(final(text)), norm(gold); return a == g
FORMAT = "\nThink briefly if needed, then end with one line: ANSWER: <the value only, no extra words>. If the material does not contain the answer, write ANSWER: UNKNOWN."

def boot(groups, f=lambda x: sum(x) / len(x), n=2000, seed=0):
    """Mean and 95% interval, resampling whole histories because questions about one history are not independent."""
    r = random.Random(seed); g = [x for x in groups if x]; flat = lambda s: [v for x in s for v in x]
    b = sorted(f(flat(r.choices(g, k=len(g)))) for _ in range(n)); return f(flat(g)), b[int(.025 * n)], b[int(.975 * n) - 1]

# ---------- synthetic history: a team's working sessions ----------
NAMES = "Asha Bruno Chen Dalia Emeka Farah Goran Hana Imran Jonas Kavya Luca Mina Noor Oskar Priya".split()
SERVICES = "atlas beacon cobalt dune ember falcon garnet harbor indigo juniper kestrel lumen".split()
ATTRS = {"port": lambda r: str(r.randint(2000, 9999)), "region": lambda r: r.choice("oslo lima cairo perth quito dakar turin osaka".split()),
         "timeout": lambda r: f"{r.randint(3, 95)}s", "owner": lambda r: r.choice(NAMES), "retry limit": lambda r: str(r.randint(2, 40))}
PLAIN = {"port": "What number does {} listen on{}?", "region": "Where is {} hosted{}?", "timeout": "How long does {} wait before giving up{}?", "owner": "Who is responsible for {}{}?", "retry limit": "How many times will {} try again{}?"}  # questions avoid the log's own wording
FILL = ["We went over the sprint board and nothing there needed a decision.", "The build was slow again this morning but it recovered without any action.",
        "Somebody asked about the offsite; the plan is still open.", "I tidied a few comments in the shared helpers.", "The dashboard looked normal for the whole session.",
        "We talked about naming and agreed to leave it alone for now.", "There was a long discussion of code style with no conclusion.", "Lunch ran over, so we skipped the last agenda item."]
def history(seed, sessions=40, updates=24, incidents=12, fill=14):
    """Dated sessions of (speaker, line). Returns the sessions and exact questions of six kinds."""
    r = random.Random(seed); svc = r.sample(SERVICES, 8); state, past, events = {}, {}, []
    pairs = [(s, a) for s in svc for a in ATTRS]; r.shuffle(pairs); known, hidden = pairs[:28], pairs[28:]
    days = [[] for _ in range(sessions)]
    def put(day, s, a):
        v = ATTRS[a](r)
        while v in past.get((s, a), []): v = ATTRS[a](r)
        first = (s, a) not in state; past.setdefault((s, a), []).append(v); state[s, a] = v
        days[day].append(f"The {a} for {s} is {v}." if first else r.choice([f"Change of plan: the {a} for {s} is now {v}.", f"We moved the {a} for {s} to {v}."]))
    for i, (s, a) in enumerate(known): put(i * (sessions // 2) // len(known), s, a)
    changed = r.sample(known, 12)
    for i in range(updates): put(sessions // 2 + i * (sessions // 2) // updates, *changed[i % 12])
    inc = {}
    for d in sorted(r.sample(range(sessions), incidents)):
        s = r.choice(svc[:4]); inc.setdefault(s, []).append(d); days[d].append(f"We had an outage on {s} today and it is fixed.")
    out = []
    for d, facts in enumerate(days):
        lines = facts + [r.choice(FILL) for _ in range(fill)]; r.shuffle(lines)
        out.append(f"[Session {d + 1}]\n" + "\n".join(f"{r.choice(NAMES)}: {x}" for x in lines))
    q, stable = [], [k for k in known if len(past[k]) == 1]
    for s, a in r.sample(stable, 3): q.append(("recall", PLAIN[a].format(s, ""), state[s, a]))
    for s, a in r.sample(changed, 3): q.append(("update", PLAIN[a].format(s, " now"), state[s, a]))
    for s, a in r.sample(changed, 3): q.append(("previous", "Before any change was made: " + PLAIN[a].format(s, " (the very first value recorded)"), past[s, a][0]))
    for s in r.sample(sorted(inc), min(2, len(inc))): q.append(("count", f"In how many sessions was there an outage on {s}? Give a number.", str(len(inc[s]))))
    regs = [k for k in known if k[1] == "owner"]
    for s, _ in regs[:2]:
        hop = [a for (t, a) in known if t == s and a != "owner"]
        same = [t for (t, a) in regs if state[t, a] == state[s, "owner"]]
        if hop and len(same) == 1: q.append(("two-hop", PLAIN[hop[0]].format(f"the service that {state[s, 'owner']} is currently responsible for", ""), state[s, hop[0]]))
    for s, a in r.sample(hidden, 3): q.append(("absent", PLAIN[a].format(s, ""), "UNKNOWN"))
    return out, q
