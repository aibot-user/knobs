"""H3. Same facts, longer context: does accuracy fall, and is it length or look-alike lines that hurt?"""
import sys
from common import *
SIZES = [2000, 16000, 64000, 128000]
def make(seed, size, noise):
    """Eight badges are each reassigned five times; the rest is padding, either plain chat or look-alike lines about other badges."""
    r = random.Random(seed); mine = r.sample(range(100, 200), 8); log = {b: [] for b in mine}; key = []
    for k in range(5):
        for b in mine: log[b].append(r.choice([p for p in NAMES if p not in log[b]])); key.append(f"Badge {b} was handed to {log[b][-1]}.")
    pad, n = [], size * 4 - sum(map(len, key))
    while n > 0:
        l = f"{r.choice(NAMES)}: {r.choice(FILL)}" if noise == "plain" else f"Badge {r.randint(200, 999)} was handed to {r.choice(NAMES)}."
        pad.append(l); n -= len(l) + 1
    at = sorted(r.sample(range(len(pad) + len(key)), len(key))); out, p = [], iter(pad); spots = dict(zip(at, key))
    for i in range(len(pad) + len(key)): out.append(spots.get(i) or next(p))
    qs = []
    for b in mine[:4]: qs += [("last", f"Who holds badge {b} at the end of the log?", log[b][-1]), ("order", f"Who held badge {b} third (the third handover of that badge in the log)?", log[b][2])]
    return "\n".join(out), qs
def run(models, seeds, name, sizes=None):
    def one(x):
        m, s, z, noise, i = x; t, qs = make(s, z, noise); kind, q, gold = qs[i]
        a = ask(m, f"LOG (oldest first)\n{t}\n\nQUESTION: {q}{FORMAT}")
        return dict(model=m, seed=s, size=z, noise=noise, kind=kind, gold=gold, answer=final(a["text"])[:80], ok=right(a["text"], gold), tin=a["tin"], tout=a["tout"], cost=a["cost"], ms=a["ms"])
    save(name, pmap(one, [(m, s, z, n, i) for m in models for s in seeds for z in (sizes or SIZES) for n in ("plain", "lookalike") for i in range(8)]))
if __name__ == "__main__": run(sys.argv[1].split(","), range(int(sys.argv[2]), int(sys.argv[3])), sys.argv[4], [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else None)
