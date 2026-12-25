"""Turn results/*.json into tables, paired tests and SVG figures. No model calls. Every number in the paper comes from summary.json."""
import sys, json
from collections import defaultdict
from common import ROOT, boot
RES, OUT = ROOT / "results", ROOT / "paper"
def rows(*names):
    out, err = [], 0
    for n in names:
        f = RES / f"{n}.json"
        if f.exists(): d = json.loads(f.read_text())["rows"]; out += [r for r in d if "ok" in r]; err += sum("error" in r for r in d)
    return out, err
def table(R, keys, val="ok"):
    g = defaultdict(lambda: defaultdict(list))
    for r in R: g[tuple(r[k] for k in keys)][r["seed"]].append(float(r[val]))
    return [dict(zip(keys, k), n=sum(map(len, s.values())), histories=len(s), mean=round(b[0], 4), lo=round(b[1], 4), hi=round(b[2], 4)) for k, s in g.items() for b in [boot(list(s.values()))]]
def paired(R, a, b, unit="seed"):
    """Mean difference a-b within each history, with an interval over histories. a and b are filters."""
    A, B = defaultdict(list), defaultdict(list)
    for r in R:
        if all(r[k] == v for k, v in a.items()): A[r[unit]].append(float(r["ok"]))
        if all(r[k] == v for k, v in b.items()): B[r[unit]].append(float(r["ok"]))
    d = [[sum(A[s]) / len(A[s]) - sum(B[s]) / len(B[s])] for s in A if s in B]
    if not d: return None
    m, lo, hi = boot(d); return dict(a=a, b=b, diff=round(m, 4), lo=round(lo, 4), hi=round(hi, 4), histories=len(d), clear=lo > 0 or hi < 0)
COL = ["#2563a8", "#d9822b", "#2f8f6b", "#a8447c", "#6b5fb5"]
def lines(name, title, series, xs, xlabel):
    """series: {label: [(x index, mean, lo, hi)]}. Direct labels at the right end; band shows the 95% interval."""
    W, H, L, B, T, RR = 640, 300, 48, 44, 34, 150; X = lambda i: L + i * (W - L - RR) / max(1, len(xs) - 1); Y = lambda v: T + (1 - v) * (H - T - B)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{title}" font-family="system-ui,sans-serif" font-size="12"><rect width="{W}" height="{H}" fill="#fff"/><text x="{L}" y="18" font-weight="600" fill="#222">{title}</text>']
    for v in (0, .25, .5, .75, 1): s.append(f'<line x1="{L}" x2="{W - RR}" y1="{Y(v)}" y2="{Y(v)}" stroke="#e4e4e4"/><text x="{L - 6}" y="{Y(v) + 4}" text-anchor="end" fill="#666">{v:.0%}</text>')
    for i, x in enumerate(xs): s.append(f'<text x="{X(i)}" y="{H - B + 18}" text-anchor="middle" fill="#666">{x}</text>')
    s.append(f'<text x="{(L + W - RR) / 2}" y="{H - 6}" text-anchor="middle" fill="#444">{xlabel}</text>'); used = []
    for c, (lab, p) in zip(COL, series.items()):
        p = sorted(p)
        if not p: continue
        s.append(f'<polygon points="{" ".join(f"{X(i):.1f},{Y(h):.1f}" for i, m, l, h in p)} {" ".join(f"{X(i):.1f},{Y(l):.1f}" for i, m, l, h in reversed(p))}" fill="{c}" opacity=".13"/><polyline points="{" ".join(f"{X(i):.1f},{Y(m):.1f}" for i, m, l, h in p)}" fill="none" stroke="{c}" stroke-width="2"/>')
        s += [f'<circle cx="{X(i):.1f}" cy="{Y(m):.1f}" r="3.5" fill="{c}"/>' for i, m, l, h in p]; y = Y(p[-1][1]) + 4
        while any(abs(y - u) < 14 for u in used): y += 3
        used.append(y); s.append(f'<text x="{X(p[-1][0]) + 10:.1f}" y="{y:.1f}" fill="{c}" font-weight="600">{lab}</text>')
    (OUT / f"{name}.svg").write_text("\n".join(s) + "</svg>")
def bars(name, title, groups):
    """groups: [(label, [(series, mean, lo, hi)])]; horizontal bars with interval whiskers."""
    n = max(len(g) for _, g in groups); rh = 15; gh = n * rh + 12; W, L, T = 640, 150, 56; H = T + gh * len(groups) + 10; X = lambda v: L + v * (W - L - 60); labs = list(dict.fromkeys(x[0] for _, g in groups for x in g))
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{title}" font-family="system-ui,sans-serif" font-size="12"><rect width="{W}" height="{H}" fill="#fff"/><text x="10" y="18" font-weight="600" fill="#222">{title}</text>']
    for i, l in enumerate(labs): s.append(f'<rect x="{L + i * 155}" y="30" width="11" height="11" fill="{COL[i]}"/><text x="{L + 16 + i * 155}" y="40" fill="#444">{l}</text>')
    for gi, (lab, g) in enumerate(groups):
        y0 = T + gi * gh; s.append(f'<text x="{L - 8}" y="{y0 + len(g) * rh / 2 + 4}" text-anchor="end" fill="#222">{lab}</text>')
        for k, (sr, m, lo, hi) in enumerate(g): y = y0 + k * rh; s.append(f'<rect x="{L}" y="{y}" width="{max(1, X(m) - L):.1f}" height="{rh - 3}" fill="{COL[labs.index(sr)]}"/><line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y + 6}" y2="{y + 6}" stroke="#222"/><text x="{X(max(m, hi)) + 6:.1f}" y="{y + 10}" fill="#444">{m:.0%}</text>')
    (OUT / f"{name}.svg").write_text("\n".join(s) + "</svg>")
def main(pre=""):
    N = (lambda h: [f"pilot2-{h}"]) if pre else (lambda h: dict(strategies=["h1-strategies-haiku", "h1-strategies-sonnet", "h1-strategies-granite"], drift=["h2-drift", "h2-drift-granite"], length=["h3-length-haiku", "h3-length-sonnet"], stale=["h4-stale", "h4-stale-granite"])[h])
    S = {}
    R, e = rows(*N("strategies"))
    if R:
        P = [(m, k, b, x, y) for m in sorted({r["model"] for r in R}) for b in (400, 1500) for k, x, y in [("recall", "search", "summary"), ("recall", "search", "ledger"), ("count", "summary", "search"), ("count", "ledger", "search"), ("all", "ledger+search", "search"), ("all", "ledger+search", "ledger"), ("all", "ledger", "summary")]]
        S["h1"] = dict(errors=e, overall=table(R, ["model", "strategy", "budget"]), by_kind=table(R, ["model", "strategy", "budget", "kind"]), paired=[dict(model=m, kind=k, **d) for m, k, b, x, y in P for d in [paired([r for r in R if r["model"] == m and k in ("all", r["kind"])], dict(strategy=x, budget=b), dict(strategy=y, budget=b))] if d],
            full_vs=[dict(model=m, **d) for m in sorted({r["model"] for r in R}) for st in ("search", "ledger+search", "summary", "ledger") for d in [paired([r for r in R if r["model"] == m], dict(strategy="full", budget=0), dict(strategy=st, budget=1500))] if d],
            tokens=[dict(model=m, strategy=st, budget=b, answer_tin=round(sum(r["tin"] for r in q) / len(q)), build_tin=round(sum(r["build_tin"] for r in q) / len(q)), confident_wrong=round(sum(not r["ok"] and not r["said_unknown"] for r in q) / len(q), 4)) for m, st, b in dict.fromkeys((r["model"], r["strategy"], r["budget"]) for r in R) for q in [[r for r in R if (r["model"], r["strategy"], r["budget"]) == (m, st, b)]]])
        for m in {r["model"] for r in R}:
            o = [t for t in S["h1"]["overall"] if t["model"] == m]; bars(f"h1-{m}", f"Accuracy by memory strategy ({m})", [(st, [(f"{t['budget']} tokens" if t["budget"] else "no limit", t["mean"], t["lo"], t["hi"]) for t in sorted(o, key=lambda t: t["budget"]) if t["strategy"] == st]) for st in ("none", "recent", "summary", "ledger", "search", "ledger+search", "full")])
    R, e = rows(*N("drift"))
    if R:
        for r in R: r["age"] = "1-2" if r["survived"] <= 2 else "3-4" if r["survived"] <= 4 else "5-6" if r["survived"] <= 6 else "7-8"
        ages = ["1-2", "3-4", "5-6", "7-8"]; S["h2"] = dict(errors=e, overall=table(R, ["model", "way", "limit"]), by_age=table(R, ["model", "way", "limit", "age"]), by_kind=table([r for r in R if r["way"] != "pinned"], ["model", "limit", "kind"]), confident_wrong=round(sum(not r["ok"] and not r["said_unknown"] for r in R) / len(R), 4), words=table(R, ["way", "limit"], "note_words"),
            paired=[dict(model=m, limit=l, name=n, **d) for m in sorted({r["model"] for r in R}) for l in (60, 120) for n, a, b in [("new-old free", dict(way="free", age="1-2"), dict(way="free", age="7-8")), ("new-old template", dict(way="template", age="1-2"), dict(way="template", age="7-8")), ("new-old warned", dict(way="warned", age="1-2"), dict(way="warned", age="7-8")), ("template-free", dict(way="template"), dict(way="free")), ("warned-free", dict(way="warned"), dict(way="free")), ("pinned-free", dict(way="pinned"), dict(way="free"))] for d in [paired([r for r in R if r["model"] == m and r["limit"] == l], a, b)] if d])
        for m in {r["model"] for r in R}: lines(f"h2-{m}", f"Facts still answerable, 60-word notes ({m})", {w: [(ages.index(t["age"]), t["mean"], t["lo"], t["hi"]) for t in S["h2"]["by_age"] if t["model"] == m and t["way"] == w and t["limit"] == 60] for w in ("free", "template", "warned", "pinned")}, ages, "compactions the fact has been through")
    R, e = rows(*N("length"))
    if R:
        S["h3"] = dict(errors=e, overall=table(R, ["model", "noise", "size"]), by_kind=table(R, ["model", "noise", "size", "kind"]), paired=[dict(model=m, name=n, **d) for m in sorted({r["model"] for r in R}) for n, a, b in [("2k-64k plain", dict(size=2000, noise="plain"), dict(size=64000, noise="plain")), ("2k-64k lookalike", dict(size=2000, noise="lookalike"), dict(size=64000, noise="lookalike")), ("plain-lookalike 16k", dict(size=16000, noise="plain"), dict(size=16000, noise="lookalike")), ("plain-lookalike 64k", dict(size=64000, noise="plain"), dict(size=64000, noise="lookalike"))] for d in [paired([r for r in R if r["model"] == m], a, b)] if d])
        z = [2000, 16000, 64000]; lines("h3", "Accuracy as the context grows", {f"{m}, {n}": [(z.index(t["size"]), t["mean"], t["lo"], t["hi"]) for t in S["h3"]["overall"] if t["model"] == m and t["noise"] == n] for m in ("haiku", "sonnet") for n in ("plain", "lookalike") if any(t["model"] == m for t in S["h3"]["overall"])}, ["2k", "16k", "64k"], "context length in tokens")
    R, e = rows(*N("stale"))
    if R: S["h4"] = dict(errors=e, overall=table(R, ["model", "case", "dated"]), by_order=table(R, ["model", "case", "dated", "order"]), paired=[dict(model=m, case=c, **d) for m in sorted({r["model"] for r in R}) for c in ("stale", "bad-evidence", "old-copy") for d in [paired([r for r in R if r["model"] == m and r["case"] == c], dict(dated=True), dict(dated=False))] if d])
    (OUT / "summary.json").write_text(json.dumps(S, indent=1)); return S
if __name__ == "__main__":
    S = main(*sys.argv[1:])
    f = lambda t: " ".join(str(v) for k, v in t.items() if k not in ("n", "histories", "mean", "lo", "hi", "a", "b", "diff", "clear"))
    for h, d in S.items():
        print("==", h, "errors", d["errors"])
        for t in d["overall"]: print(f"  {f(t):34} {t['mean']:.0%} [{t['lo']:.0%},{t['hi']:.0%}] n={t['n']}")
        for t in d.get("paired", []) + d.get("full_vs", []): print(f"  Δ {f(t):30} {t['a']} - {t['b']}: {t['diff']:+.1%} [{t['lo']:+.1%},{t['hi']:+.1%}] {'CLEAR' if t['clear'] else ''}")
