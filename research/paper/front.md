# Keep the record, date the facts: context and memory for LLM agents in 2026

*Draft 2, 25 December 2026. A survey with four small tests, from the [Knobs](https://aibot-user.github.io/knobs/) project. Written and run by an AI system (Claude) at a person's request; no human expert has reviewed it yet.*

<div class="abstract">

**Abstract.** We screened 3,812 arXiv papers from 2026 on context and memory for language models, kept 2,934, and read 94 closely. Three messages recur. Keep the original record, because rewriting memory loses things nobody knew they would need. Trim before summarising. Treat memory as something that expires and can be attacked. We then ran four small tests. With 400 tokens of memory, each strategy failed on *different* questions: running summaries by two Claude models kept 8% and 0% of overwritten values, while keyword search answered 16% and 13% of two-step questions. The stronger model lost nothing when told to keep a ledger of facts with their earlier values. When a file was older than a saved memory, two Claude models almost always trusted the outdated file unless entries carried dates; with dates they were always right. The smaller model's accuracy fell from about 99% to 59% as a log grew from 2,000 to 64,000 tokens. All 34 times it named the wrong current holder of a badge, it named an earlier one. Of four sets of predictions, one held, one failed and two were mixed. All data are synthetic.

</div>

## 1. Why this survey

An agent's context window is what it can see now; its memory is what it can bring back later. Earlier work showed that models use the middle of long inputs poorly [@2307.03172], proposed managing memory like an operating system [@2310.08560], and built the conversation benchmarks still used today [@2402.17753; @2410.10813]. Surveys of agent memory already exist [@2512.13564; @2603.07670]. We add a logged search over one year, a check of each citation against its source, and small tests anyone can rerun.

## 2. How we did it

**Search.** Fourteen logged arXiv queries returned 3,812 unique papers. One query stopped at its cap, 25 records short.

**Screening.** Claude Haiku 5.5 judged every title and abstract. Sonnet 5.6 independently judged a random 200. They agreed on inclusion for 91.5% (kappa 0.79) and on theme for 84% (kappa 0.81). Haiku was the more generous, so 2,934 is probably somewhat high.

**Reading.** For each of 12 themes we chose the four most cited papers and the four most cited since September, 96 in all; two had no readable web version. Sonnet read the rest, and for 28 long papers it saw only the first 110,000 characters. All 454 supporting quotations were found word for word in their papers. As a control, none matched after one word was changed.

**Citations.** A strict checker compared each citation in section 3 with excerpts of its paper. The first pass flagged 22 of 45; we corrected those and checked again until 49 of 51 were supported from the excerpts, and we confirmed the last two in the full papers.

![Figure 1. Papers judged relevant, by month. December is incomplete.](fig-months.svg)
