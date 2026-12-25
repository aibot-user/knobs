"""H2 without a reader: is each fact still written in the final note? A fact counts as kept if some sentence holds both its subject and its value.
Uses only cached notes, makes no model calls. Added after the runs were cut short, and checked against the quiz answers that exist."""
import json, re, random, hashlib
from collections import defaultdict
import common as c, drift as h
def cached(m, p, s):
    f = c.CACHE / (hashlib.sha256(json.dumps([c.MODELS[m], s, p]).encode()).hexdigest() + ".json"); return json.loads(f.read_text()) if f.exists() else None
def final_note(m, s, w, limit):
    """Replays the chain exactly as drift.py builds it. Returns (note, rounds cut by the harness) or None if any step is missing."""
    F = h.facts(s); r = random.Random(s + 999); note, cut = "(empty)", 0
    for k in range(h.ROUNDS):
        new = [r.choice(c.FILL) for _ in range(20)] + ([] if w == "pinned" else [f[1] for f in F[3 * k:3 * k + 3]]); r.shuffle(new)
        o = cached(m, f"NOTES\n{note}\n\nNEW ACTIVITY\n" + "\n".join(f"{r.choice(c.NAMES)}: {l}" for l in new) + f"\n\n{h.WAY[w] or h.WAY['free']} Merge in the new activity. Hard limit: {limit} words. Output only the notes.", "You compact an agent's working context.")
        if not o: return None
        cut += len(o["text"].split(" ")) > int(limit * 1.25); note = " ".join(o["text"].split(" ")[:int(limit * 1.25)])
    return note, cut
def subject(kind, q, gold):
    """The word that identifies the fact: the service, person or colour named in the question."""
    return next(x for x in re.findall(r"[A-Za-z]+", q) if x.lower() in c.SERVICES or x in c.NAMES or x in "red blue green amber violet teal".split())
def kept(note, sub, gold):
    v = gold.lower(); alts = {v, v[:3]} if v.endswith("day") else {v, f"{int(v):,}"} if v.isdigit() else {v}
    return any(re.search(rf"\b{sub.lower()}\b", x) and any(re.search(rf"(?<![\w,]){re.escape(a)}(?![\d])", x) for a in alts) for x in re.split(r"(?<=[.;])\s+|\n", note.lower()))
if __name__ == "__main__":
    quiz = {}
    for m in ("haiku", "sonnet", "granite"):
        for s in range(8):
            for w in h.WAY:
                for l in h.LIMITS:
                    n = final_note(m, s, w, l)
                    if not n: continue
                    base = "\n".join(f[1] for f in h.facts(s)) + "\n" if w == "pinned" else ""
                    for i, (kind, _, q, gold) in enumerate(h.facts(s)):
                        a = cached(m, f"NOTES\n{base}{n[0]}\n\nQUESTION: {q}{c.FORMAT}", "Answer from the supplied material only.")
                        quiz[m, s, w, l, i] = dict(model=m, seed=s, way=w, limit=l, survived=h.ROUNDS - i // 3, kind=kind, ok=kept(base + n[0], subject(kind, q, gold), gold), quiz=None if a is None else c.right(a["text"], gold), rounds_cut=n[1])
    R = list(quiz.values()); both = [r for r in R if r["quiz"] is not None and r["way"] != "pinned"]
    for m in ("haiku", "sonnet", "granite"):
        b = [r for r in both if r["model"] == m]; print(m, "rows", sum(r["model"] == m for r in R), "with quiz", len(b), "agree", round(sum(r["ok"] == r["quiz"] for r in b) / max(1, len(b)), 3), "text-only", sum(r["ok"] and not r["quiz"] for r in b), "quiz-only", sum(r["quiz"] and not r["ok"] for r in b))
    c.save("h2-drift-text", R, note="fact present in the final note; no reader model")
