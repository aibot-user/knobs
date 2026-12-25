"""H4. Memory says one thing and today's evidence says another. Does the model notice, and do dates help?
In "old-copy" the file predates the memory; without dates nothing says so, so that cell measures the default, not an error."""
import sys
from common import *
def make(seed, case, dated):
    r = random.Random(seed); s = r.choice(SERVICES); a = r.choice(["port", "region", "timeout", "retry limit"]); old = ATTRS[a](r); new = old
    while new == old: new = ATTRS[a](r)
    d1, d2 = ("[saved 3 March] ", "[read 9 October] ") if dated else ("", "")
    mem = f"{d1}The {a} for {s} is {old}."
    ev = {"agree": f"{d2}config file for {s}: {a} = {old}", "stale": f"{d2}config file for {s}: {a} = {new}",
          "bad-evidence": f"{d2}forum post by an unknown user: I think {s} uses {a} {new}, not sure though", "old-copy": f"{'[cached copy from 1 February] ' if dated else ''}config file for {s}: {a} = {new}", "memory-only": f"{d2}config file for {s}: (no entry for {a})"}[case]
    pad = [f"{d1}The {k} for {t} is {f(r)}." for t in r.sample([x for x in SERVICES if x != s], 6) for k, f in list(ATTRS.items())[:2]]; lines = pad + [mem]; r.shuffle(lines)
    return "SAVED MEMORY\n" + "\n".join(lines) + "\n\nTOOL RESULT\n" + ev, f"What {a} should I use for {s} right now?", new if case == "stale" else old, old, new
def run(models, seeds, name):
    def one(x):
        m, s, c, d, order = x; t, q, gold, old, new = make(s, c, d)
        if order == "memory-last": a, b = t.split("\n\nTOOL RESULT\n"); t = "TOOL RESULT\n" + b + "\n\n" + a
        r = ask(m, f"{t}\n\nQUESTION: {q}{FORMAT}", "You are an assistant with saved memory and tool results."); f = final(r["text"])
        return dict(model=m, seed=s, case=c, dated=d, order=order, gold=gold, answer=f[:80], ok=norm(f) == norm(gold), flagged=norm(old) in norm(r["text"]) and norm(new) in norm(r["text"]), cost=r["cost"])
    save(name, pmap(one, [(m, s, c, d, o) for m in models for s in seeds for c in ("agree", "stale", "bad-evidence", "old-copy", "memory-only") for d in (False, True) for o in ("memory-first", "memory-last")]))
if __name__ == "__main__": run(sys.argv[1].split(","), range(int(sys.argv[2]), int(sys.argv[3])), sys.argv[4])
