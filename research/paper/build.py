"""Join the sections, number the citations, and write paper.html. usage: build.py; then print to PDF with Chrome."""
import re, json, html, subprocess, pathlib
H = pathlib.Path(__file__).parent; C = H.parent / "corpus"
P = {p["id"]: p for p in map(json.loads, open(C / "papers.jsonl"))}; P.update(json.load(open(C / "older.json")) if (C / "older.json").exists() else {})
md = "\n\n".join((H / f).read_text() for f in ("front.md", "survey.md", "tests.md", "back.md") if (H / f).exists()); order = []
def cite(m):
    out = []
    for i in re.findall(r"@([\d.]+\d)", m[1]):
        if i not in P: raise SystemExit(f"unknown citation {i}")
        if i not in order: order.append(i)
        n = order.index(i) + 1; out.append(f"[{n}](#ref-{n})")
    return "[" + ", ".join(out).replace("[", "\\[", 0) + "]"
md = re.sub(r"\[((?:@[\d.]+(?:; )?)+)\]", lambda m: '<span class="c">' + cite(m) + "</span>", md)
who = lambda a: a[0] if len(a) == 1 else f"{a[0]} and {a[1]}" if len(a) == 2 else f"{a[0]} et al."
refs = "\n".join(f'<li id="ref-{n}">{html.escape(who(P[i]["authors"]))}. <em>{html.escape(P[i]["title"])}</em>. {P[i]["date"][:4]}. <a href="https://arxiv.org/abs/{i}">arXiv:{i}</a></li>' for n, i in enumerate(order, 1))
md += f'\n\n## References\n\n<ol class="refs">\n{refs}\n</ol>\n'
(H / "paper.md").write_text(md)
body = subprocess.run(["pandoc", "-f", "markdown-citations", "-t", "html", "--wrap=none"], input=md, capture_output=True, text=True, check=True).stdout
body = re.sub(r'<p><img src="(.+?\.svg)" alt="(.*?)".*?></p>', lambda m: f'<figure>{(H / m[1]).read_text()}<figcaption>{m[2]}</figcaption></figure>', body)
body = re.sub(r"<figure>\s*<img src=\"(.+?\.svg)\" alt=\"(.*?)\".*?</figure>", lambda m: f'<figure>{(H / m[1]).read_text()}<figcaption>{m[2]}</figcaption></figure>', body, flags=re.S)
body = body.replace("<table", '<div class="t"><table').replace("</table>", "</table></div>")
title = re.search(r"^# (.+)$", md, re.M)[1]
(H / "index.html").write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><meta name="description" content="A survey of 2026 research on context and memory for LLM agents, with four small repeatable tests."><style>
body{{font:17px/1.62 Charter,Georgia,serif;color:#1c1c1c;background:#fff;max-width:44rem;margin:0 auto;padding:3rem 1.2rem 5rem}}h1{{font-size:2rem;line-height:1.2;margin:0 0 .6rem}}h2{{font-size:1.35rem;margin:2.6rem 0 .6rem}}h3{{font-size:1.08rem;margin:1.8rem 0 .4rem}}a{{color:#1f5a96}}.c a{{text-decoration:none}}.c{{font-size:.86em}}
.t{{overflow-x:auto;margin:1.2rem 0}}table{{border-collapse:collapse;font:14px/1.45 system-ui,sans-serif;width:100%}}th,td{{padding:.4rem .6rem;text-align:left;border-bottom:1px solid #ddd;vertical-align:top}}th{{border-bottom:2px solid #444}}figure{{margin:1.5rem 0}}figure svg{{width:100%;height:auto}}figcaption{{font:14px/1.45 system-ui,sans-serif;color:#555}}.refs{{font-size:.86rem;line-height:1.45}}.refs li{{margin:.35rem 0;overflow-wrap:anywhere}}.abstract{{border-left:3px solid #2563a8;padding:.1rem 1.1rem;margin:1.6rem 0;background:#f6f8fa}}code{{font-size:.86em}}
@media print{{body{{font-size:10.5pt;max-width:none;padding:0}}h2,h3{{break-after:avoid}}figure,tr{{break-inside:avoid}}@page{{size:A4;margin:20mm 18mm}}}}</style></head><body>{body}</body></html>""")
print("citations", len(order), "words", len(re.sub(r"<[^>]+>", "", md.split("## References")[0]).split()))
