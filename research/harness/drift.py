"""H2. What survives when a summary is summarised again and again? Four ways to compact, eight rounds.
Three new facts arrive each round, so a fact learned in round 1 has to survive eight compactions."""
import sys
from common import *
ROUNDS, LIMITS = 8, [60, 120]   # words; the 24 facts alone need about 170
def facts(seed):
    """24 facts of six kinds, each with an exact answer."""
    r = random.Random(seed); s = r.sample(SERVICES, 12); n = r.sample(NAMES, 12); c = "red blue green amber violet teal".split(); out = []
    for i in range(4):
        a, b, p, v = s[i], s[i + 4], n[i], r.randint(1000, 9999)
        w = r.choice(["cost", "latency", "licensing", "staffing"]); day = r.choice("Monday Tuesday Wednesday Thursday Friday".split())
        out += [("number", f"The {a} job processes {v} records per batch.", f"How many records per batch does the {a} job process?", str(v)),
                ("person", f"{p} approves changes to {b}.", f"Who approves changes to {b}?", p),
                ("ban", f"Never deploy {s[i + 8]} on a {day}.", f"On which weekday must {s[i + 8]} never be deployed?", day),
                ("reason", f"We rejected the {c[i]} design because of {w}.", f"In one word, why was the {c[i]} design rejected?", w),
                ("condition", f"If {b} fails twice, page {n[i + 4]}.", f"Who should be paged if {b} fails twice?", n[i + 4]),
                ("preference", f"{n[i + 8]} wants reports as {['PDF', 'CSV', 'HTML', 'JSON'][i]}.", f"In what format does {n[i + 8]} want reports?", ["PDF", "CSV", "HTML", "JSON"][i])]
    r.shuffle(out); return out
WAY = {"free": "Summarise the notes for someone who will carry on the work.",
       "template": "Rewrite the notes under these headings: Numbers, People, Rules and bans, Decisions and reasons, Conditions, Preferences, Current status.",
       "warned": "Summarise the notes for someone who will carry on the work. They will be quizzed on every name, number, ban, reason, condition and preference, so keep each one.",
       "pinned": None}  # facts are kept word for word outside the summary; only the chatter is summarised
def run(models, seeds, name):
    def chain(x):
        m, s, w, limit = x; F = facts(s); r = random.Random(s + 999); note, cost = "(empty)", 0
        for k in range(ROUNDS):
            mine = [f[1] for f in F[3 * k:3 * k + 3]]; new = [r.choice(FILL) for _ in range(20)] + ([] if w == "pinned" else mine); r.shuffle(new)
            o = ask(m, f"NOTES\n{note}\n\nNEW ACTIVITY\n" + "\n".join(f"{r.choice(NAMES)}: {l}" for l in new) + f"\n\n{WAY[w] or WAY['free']} Merge in the new activity. Hard limit: {limit} words. Output only the notes.", "You compact an agent's working context.")
            note = " ".join(o["text"].split(" ")[:int(limit * 1.25)]); cost += o["cost"]
        if w == "pinned": note = "\n".join(f[1] for f in F) + "\n" + note
        rows = []
        for i, (kind, _, q, gold) in enumerate(F):
            a = ask(m, f"NOTES\n{note}\n\nQUESTION: {q}{FORMAT}")
            rows.append(dict(model=m, seed=s, way=w, limit=limit, survived=ROUNDS - i // 3, kind=kind, gold=gold, answer=final(a["text"])[:80], ok=right(a["text"], gold), said_unknown=norm(final(a["text"])) == "unknown", note_words=len(note.split()), build_cost=cost, cost=a["cost"]))
        return rows
    R = pmap(chain, [(m, s, w, l) for m in models for s in seeds for w in WAY for l in LIMITS])
    save(name, [y for x in R for y in (x if isinstance(x, list) else [x])], rounds=ROUNDS, limits=LIMITS)
if __name__ == "__main__": run(sys.argv[1].split(","), range(int(sys.argv[2]), int(sys.argv[3])), sys.argv[4])
