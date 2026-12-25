"""Collect 2026 arXiv records on context and memory for LLMs/agents. Metadata only.
Every query, its hit count and what was kept is logged, so the search can be repeated."""
import json, re, time, urllib.parse, urllib.request, pathlib, xml.etree.ElementTree as ET
HERE = pathlib.Path(__file__).parent
A = "{http://www.w3.org/2005/Atom}"; O = "{http://a9.com/-/spec/opensearch/1.1/}"
QUERIES = {  # name: (query, max records)
 "agent-memory": ('abs:"agent memory" OR abs:"agentic memory"', 1200),
 "long-term-memory": ('abs:"long-term memory" AND (abs:"language model" OR abs:"LLM")', 800),
 "memory-agents": ('abs:"memory" AND abs:"LLM agents"', 1200),
 "context-engineering": ('abs:"context engineering"', 600),
 "context-compression": ('(abs:"context compression" OR abs:"context compaction" OR abs:"prompt compression") AND (abs:"language model" OR abs:"LLM")', 600),
 "context-management": ('(abs:"context management" OR abs:"context window") AND abs:"agent"', 800),
 "context-rot": ('abs:"context rot" OR abs:"lost in the middle" OR abs:"context degradation"', 400),
 "long-context": ('abs:"long-context" AND (abs:"benchmark" OR abs:"evaluation") AND abs:"language model"', 600),
 "summarization": ('(abs:"summarization" OR abs:"summarisation") AND (abs:"agent" OR abs:"long context" OR abs:"memory") AND abs:"LLM"', 600),
 "conversational-memory": ('abs:"LoCoMo" OR abs:"LongMemEval" OR abs:"conversational memory"', 600),
 "memory-security": ('(abs:"memory poisoning" OR abs:"memory injection") AND abs:"agent"', 300),
 "kv-cache": ('abs:"KV cache" AND (abs:"compression" OR abs:"eviction") AND abs:"context"', 400),
 "test-time-memory": ('abs:"test-time" AND abs:"memory" AND (abs:"language model" OR abs:"transformer")', 400),
 "self-improving": ('(abs:"self-evolving" OR abs:"self-improving") AND abs:"agent" AND abs:"memory"', 500),
}
def get(q, start, n):
    u = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(dict(search_query=f"({q}) AND submittedDate:[202601010000 TO 202612312359]", start=start, max_results=n, sortBy="submittedDate", sortOrder="descending"))
    for i in range(6):
        try:
            return ET.fromstring(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "literature-survey/1.0"}), timeout=60).read())
        except Exception as e:
            err = e; time.sleep(5 * (i + 1))
    raise err
sq = lambda s: re.sub(r"\s+", " ", s or "").strip()
papers, log = {}, []
for name, (q, cap) in QUERIES.items():
    start, new, total, got = 0, 0, None, 0
    while True:
        r = get(q, start, 200); total = int(r.find(O + "totalResults").text); es = r.findall(A + "entry")
        for e in es:
            i = re.sub(r"v\d+$", "", e.find(A + "id").text.split("/abs/")[1]); got += 1
            if i not in papers:
                new += 1
                papers[i] = dict(id=i, title=sq(e.find(A + "title").text), abstract=sq(e.find(A + "summary").text), date=e.find(A + "published").text[:10], authors=[sq(a.find(A + "name").text) for a in e.findall(A + "author")], cats=[c.get("term") for c in e.findall(A + "category")], comment=sq(getattr(e.find("{http://arxiv.org/schemas/atom}comment"), "text", "")), queries=[])
            papers[i]["queries"].append(name)
        start += 200; time.sleep(3)
        if not es or start >= min(total, cap): break
    log.append(dict(name=name, query=q, total=total, fetched=got, new=new, capped=total > cap)); print(log[-1], flush=True)
    (HERE / "papers.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in papers.values()))
    (HERE / "search-log.json").write_text(json.dumps(dict(run=time.strftime("%Y-%m-%d %H:%M"), window="2026-01-01..2026-12-31", unique=len(papers), queries=log), indent=1))
print("DONE", len(papers))
