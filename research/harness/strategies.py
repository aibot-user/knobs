"""H1. Same history, same questions, same memory budget: which way of keeping memory answers best?"""
import re, math, sys
from collections import Counter
from common import *
BUDGETS = [400, 1500]   # tokens of memory the answering model may see (none and full ignore it)
words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
def clip(s, b): return s[:b * 4]
def tail(S, b):
    out = []
    for s in reversed(S):
        if tokens("\n".join([s] + out)) > b: break
        out.insert(0, s)
    return "\n".join(out)
def bm25(S, q, b):
    """Line-level BM25, returned in time order with session labels."""
    L = [(i, s.split("\n")[0], l) for i, s in enumerate(S) for l in s.split("\n")[1:]]; D = [Counter(words(l)) for *_, l in L]
    n, av = len(D), sum(sum(d.values()) for d in D) / len(D); df = Counter(w for d in D for w in d)
    sc = [sum(math.log(1 + (n - df[w] + .5) / (df[w] + .5)) * d[w] * 2.2 / (d[w] + 1.2 * (.25 + .75 * sum(d.values()) / av)) for w in set(words(q)) if w in d) for d in D]
    keep, used = [], 0
    for j in sorted(range(n), key=lambda j: -sc[j]):
        t = tokens(L[j][1] + L[j][2]) + 1
        if sc[j] <= 0 or used + t > b: break
        keep.append(j); used += t
    return "\n".join(f"{L[j][1]} {L[j][2]}" for j in sorted(keep))
CHUNK = 5
def rolling(S, model, style, b):
    """Fold sessions into a bounded memory, five at a time, the way an agent compacts as it goes."""
    how = dict(summary="Write an updated summary of everything so far.", ledger="Maintain a ledger of facts, one per line as `service | attribute | current value | earlier values, oldest first`, plus a line per service listing every session with an outage. Never drop a fact to save space for commentary.")[style]
    m, cost, tin = "(empty)", 0, 0
    for i in range(0, len(S), CHUNK):
        r = ask(model, f"MEMORY SO FAR\n{m}\n\nNEW SESSIONS\n" + "\n".join(S[i:i + CHUNK]) + f"\n\n{how} You will lose the sessions and keep only what you write. Hard limit: {int(b * .55)} words. Output only the memory.", "You keep the long-term memory of a software team's assistant.")
        m = clip(r["text"], b); cost += r["cost"]; tin += r["tin"]
    return m, cost, tin
STRATS = ["none", "full", "recent", "summary", "ledger", "search", "ledger+search"]
def run(models, seeds, name):
    H = {s: history(s) for s in seeds}
    K = [(m, s, st, b) for m in models for s in seeds for st in ("summary", "ledger") for b in BUDGETS]
    B = dict(zip(K, pmap(lambda x: rolling(H[x[1]][0], x[0], x[2], x[3]), K)))
    def one(x):
        m, s, (st, b), (kind, q, gold) = x; S = H[s][0]; build = (0, 0)
        if st in ("summary", "ledger", "ledger+search"):
            v = B[m, s, st.split("+")[0], b]
            if isinstance(v, dict): return dict(error=v["error"], item=str(x)[:100])
            mem, *build = v
            if "+" in st: mem = clip(mem, b // 2) + "\n\nMATCHING LINES FROM THE LOG\n" + bm25(S, q, b // 2)
        else: mem = dict(none=lambda: "(nothing)", full=lambda: "\n".join(S), recent=lambda: tail(S, b), search=lambda: bm25(S, q, b))[st]()
        r = ask(m, f"MEMORY\n{mem}\n\nQUESTION: {q}{FORMAT}")
        return dict(model=m, seed=s, strategy=st, budget=b, kind=kind, q=q, gold=gold, answer=final(r["text"])[:80], ok=right(r["text"], gold), said_unknown=norm(final(r["text"])) == "unknown", mem_tokens=tokens(mem), tin=r["tin"], tout=r["tout"], cost=r["cost"], build_cost=build[0], build_tin=build[1])
    C = [("none", 0), ("full", 0)] + [(st, b) for st in STRATS[2:] for b in BUDGETS]
    save(name, pmap(one, [(m, s, c, q) for m in models for s in seeds for c in C for q in H[s][1]]), budgets=BUDGETS, history_tokens=[tokens("\n".join(H[s][0])) for s in seeds])
if __name__ == "__main__": run(sys.argv[1].split(","), range(int(sys.argv[2]), int(sys.argv[3])), sys.argv[4])
