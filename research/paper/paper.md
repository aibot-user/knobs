# Keep the record, date the facts: context and memory for LLM agents in 2026

*Draft 2, 25 December 2026. A survey with four small tests, from the [Knobs](https://aibot-user.github.io/knobs/) project. Written and run by an AI system (Claude) at a person's request; no human expert has reviewed it yet.*

<div class="abstract">

**Abstract.** We screened 3,812 arXiv papers from 2026 on context and memory for language models, kept 2,934, and read 94 closely. Three messages recur. Keep the original record, because rewriting memory loses things nobody knew they would need. Trim before summarising. Treat memory as something that expires and can be attacked. We then ran four small tests. With 400 tokens of memory, each strategy failed on *different* questions: running summaries by two Claude models kept 8% and 0% of overwritten values, while keyword search answered 16% and 13% of two-step questions. The stronger model lost nothing when told to keep a ledger of facts with their earlier values. When a file was older than a saved memory, two Claude models almost always trusted the outdated file unless entries carried dates; with dates they were always right. The smaller model's accuracy fell from about 99% to 59% as a log grew from 2,000 to 64,000 tokens. All 34 times it named the wrong current holder of a badge, it named an earlier one. Of four sets of predictions, one held, one failed and two were mixed. All data are synthetic.

</div>

## 1. Why this survey

An agent's context window is what it can see now; its memory is what it can bring back later. Earlier work showed that models use the middle of long inputs poorly <span class="c">[[1](#ref-1)]</span>, proposed managing memory like an operating system <span class="c">[[2](#ref-2)]</span>, and built the conversation benchmarks still used today <span class="c">[[3](#ref-3), [4](#ref-4)]</span>. Surveys of agent memory already exist <span class="c">[[5](#ref-5), [6](#ref-6)]</span>. We add a logged search over one year, a check of each citation against its source, and small tests anyone can rerun.

## 2. How we did it

**Search.** Fourteen logged arXiv queries returned 3,812 unique papers. One query stopped at its cap, 25 records short.

**Screening.** Claude Haiku 5.5 judged every title and abstract. Sonnet 5.6 independently judged a random 200. They agreed on inclusion for 91.5% (kappa 0.79) and on theme for 84% (kappa 0.81). Haiku was the more generous, so 2,934 is probably somewhat high.

**Reading.** For each of 12 themes we chose the four most cited papers and the four most cited since September, 96 in all; two had no readable web version. Sonnet read the rest, and for 28 long papers it saw only the first 110,000 characters. All 454 supporting quotations were found word for word in their papers. As a control, none matched after one word was changed.

**Citations.** A strict checker compared each citation in section 3 with excerpts of its paper. The first pass flagged 22 of 45; we corrected those and checked again until 49 of 51 were supported from the excerpts, and we confirmed the last two in the full papers.

![Figure 1. Papers judged relevant, by month. December is incomplete.](fig-months.svg)


## 3. What the 2026 papers say

We group the evidence by the decision a builder has to make. Each subsection ends with how strong we think the evidence is. Most of these papers are preprints, and many compare systems without error bars, so a single result should be read as a lead, not a fact.

### 3.1 What to store: the record or a rewrite of it?

The most common design of the last few years extracts facts from a conversation, stores the facts and discards or demotes the conversation. The clearest shift in 2026 is evidence against doing that alone.

Plain retrieval over the raw history ranked first among the compared memory systems in six of seven benchmark and model settings in one study <span class="c">[[7](#ref-7)]</span>. In the same study, switching off a popular system's updates and deletions *improved* its accuracy on LoCoMo. A second system keeps raw dated records, adds a background index and leaves the judgement to question time; with GPT-4.1-mini answering it scored higher on LoCoMo than 14 systems in a public re-evaluation, which used a different grader, but came tenth of 12 on BEAM-100K <span class="c">[[8](#ref-8)]</span>. A third stores raw successful trajectories and condenses them only when a task arrives; with a small executor it beat SkillOS, which curates at write time, by about 16 points on ALFWorld and WebShop, and with a stronger executor by 6 to 9 points <span class="c">[[9](#ref-9)]</span>.

Part of the reason appears to be loss at write time. In one AMA-Bench ablation, all four methods tested lost accuracy once constructed memory replaced the original observations, by 20–41% in relative terms, before retrieval added its own losses <span class="c">[[10](#ref-10)]</span>. In a small diagnostic, rewriting a memory in place badly hurt questions about the past, because the earlier value was gone <span class="c">[[11](#ref-11)]</span>. A survey from March reaches the same recommendation: repeated compression loses rare details, so keep a full-fidelity store outside the window <span class="c">[[6](#ref-6)]</span>.

There is a serious case for structure too. Systems that organise memory into episodes, scenes or graphs report gains over their baselines <span class="c">[[12](#ref-12), [13](#ref-13)]</span>. A pipeline that filters dialogue, rewrites it as self-contained facts and answers from those reported using about 30 times fewer tokens per question than full-context methods <span class="c">[[14](#ref-14)]</span>.

The two groups can be partly reconciled: structure can be an *index* over a record that is still there. That is our reading, and it does not cover systems of the last kind, which answer from the rewrite.

**Strength: moderate.** Several independent groups agree on direction. Margins are often small, budgets differ between systems, and one headline margin was only 0.13 points.

### 3.2 When the window fills: trimming, summarising, or neither

Agents that work for hours must drop something. Four findings stand out.

*Trimming first is a strong baseline.* Across four models and two coding benchmarks, removing old tool output in stages and summarising only afterwards had success comparable to other managed strategies and was cheapest in seven of eight model and benchmark panels <span class="c">[[15](#ref-15)]</span>. A rule-based method that never summarises beat one agent's built-in summariser with Kimi K2.6 at a tight threshold <span class="c">[[16](#ref-16)]</span>. Removing repeated output and folding finished turns, with both restorable, cut tokens by 18–60%, with no detectable loss of task success at the full window <span class="c">[[17](#ref-17)]</span>.

*The benefit depends on the window.* The advantage of managing context over not managing it shrank as the window grew from 32k to 128k tokens <span class="c">[[15](#ref-15)]</span>. On short coding tasks, four different strategies had similar success rates <span class="c">[[16](#ref-16)]</span>.

*Fewer tokens is not the same as lower cost.* Rewriting a compact memory every turn cut input tokens by roughly 76–84%, yet for two of four models keeping the full history was cheaper, because an unchanged prefix can be served from the prompt cache <span class="c">[[18](#ref-18)]</span>. Success also fell for three of the four models.

*The summariser matters, and it can be trained.* Changing only the summariser, with the acting agent fixed, moved SWE-bench Verified accuracy by 6.5 points <span class="c">[[19](#ref-19)]</span>. Training one agent jointly on coding and on when and how to compact raised its pass rate from 30.4% to 39.6% on the same benchmark; the design does not separate the two <span class="c">[[20](#ref-20)]</span>. Letting a model edit its own context as a file generally matched or beat other context strategies at equal or lower compute <span class="c">[[21](#ref-21)]</span>.

**Strength: moderate to good** for coding agents, where the tests are objective. Weak elsewhere.

### 3.3 When facts change: staleness and updates

Finding the right memory is not enough if it is no longer true. STALE tested whether assistants notice that a later message quietly invalidates an earlier one; the best off-the-shelf model reached 55.2% <span class="c">[[22](#ref-22)]</span>. Models did worst when the question itself assumed the old state. Memora adds a penalty for using obsolete memories, and that penalty lowered the score of every model and memory agent tested <span class="c">[[23](#ref-23)]</span>.

One mechanistic study suggests why. In a controlled overwrite task, nearly all of Qwen2.5-7B's failures returned an *old value of the right variable*, and probes on several open models could often still recover the current value at rates above a control <span class="c">[[24](#ref-24)]</span>. The update was often still available inside the model that answered with the old version.

Marking a fact as withdrawn also fails if the mark is not passed on. None of five memory systems enforced revocation in every setting tested. Returning the store's validity metadata to the agent cut unsafe actions from 42.2% to as low as 1.2%, while a stronger prompt alone barely helped <span class="c">[[25](#ref-25)]</span>.

**Strength: good on the problem, early on the cure.** The scenarios are mostly synthetic.

### 3.4 Does a longer window solve it?

Long windows are now cheap to offer. DeepSeek-V4 reports a million-token context at an estimated 10% of its predecessor's cache <span class="c">[[26](#ref-26)]</span>, and its follow-up cuts the persistent cache further <span class="c">[[27](#ref-27)]</span>. Reading everything can work well: in a small multi-paper pilot, it beat every retrieval variant on the answerable questions for all five frontier models tested, though retrieval did better at declining the unanswerable ones <span class="c">[[28](#ref-28)]</span>. On MemoryArena, adding external memory or retrieval to GPT-5-mini did not consistently beat giving it the full history <span class="c">[[29](#ref-29)]</span>.

But capacity is not the same as use. In long searches, agents increasingly gave up or settled for uncertain answers well before the window was full <span class="c">[[30](#ref-30)]</span>. Longer visible history even changed *behaviour*: cooperation fell in 18 of 28 model and game settings as agents saw more of the past. In a follow-up on one of the games, replacing most of the history with cooperative records restored much of it, so content and not only length was responsible <span class="c">[[31](#ref-31)]</span>.

**Strength: moderate.** Length, difficulty and content are hard to separate, and few studies do.

### 3.5 Memory as an attack surface

A poisoned prompt ends with the session. A poisoned memory does not. A systematic study found that successful malicious writes went on to affect later sessions, far more in one agent than in another <span class="c">[[32](#ref-32)]</span>. A planted false memory, once retrieved for a related agent task, led to the attacker's intended action in 60–89% of evaluations <span class="c">[[33](#ref-33)]</span>. Payloads that copy themselves survive a sliding window, and prompt-based defences left attack success above 60% <span class="c">[[34](#ref-34)]</span>.

Two results matter for anyone who summarises. First, summaries can invent permission: agents that updated their memory step by step stored authority that nobody had granted, and later agents acted on it almost every time <span class="c">[[35](#ref-35)]</span>. Periodically rebuilding memory from the full history reduced this, at a higher token cost. Second, deletion is harder than it looks: removing the stored record did not reduce leakage, because the information survived in state derived from it <span class="c">[[36](#ref-36)]</span>.

Realistic conditions soften some attacks. One attack that reached 62% against an empty memory fell to under 7% when relevant legitimate memories were already present <span class="c">[[37](#ref-37)]</span>.

**Strength: good that the risk is real, weak on rates**, which depend heavily on wording and on the agent tested.

### 3.6 Learning from experience

Memory is also how agents improve while the underlying model stays fixed, by distilling past runs into reusable skills <span class="c">[[38](#ref-38)]</span> or by learning which memory operations to apply <span class="c">[[39](#ref-39)]</span>. Skills can also grow alongside reinforcement learning of the model itself <span class="c">[[40](#ref-40)]</span>. The most-cited paper on this theme in our reading set searches over the harness, the code around a fixed model <span class="c">[[41](#ref-41)]</span>. In that work, giving the search full execution traces far outperformed giving it scores and summaries, which echoes section 3.1.

Studies that test transfer are more sober. In one ablation, removing the safeguards *raised* the score on the tasks used for evolution and *lowered* the average on three other benchmarks, to barely above the unevolved harness <span class="c">[[42](#ref-42)]</span>. In another study, evolving all modules at once fell below the unevolved starting point on Terminal-Bench 2.0, while evolving them separately and then combining them improved on it under the same budget <span class="c">[[43](#ref-43)]</span>. A process-level benchmark found that gains on similar tasks often weakened when conditions shifted <span class="c">[[44](#ref-44)]</span>. The teacher can matter too: a 7B model did far worse with skills it distilled itself than with skills from a stronger model, although a much stronger learner improved well on its own <span class="c">[[40](#ref-40)]</span>.

**Strength: moderate that gains exist, weak on how far they transfer.**

### 3.7 Can we trust the benchmarks?

Three warnings recur. High recall does not imply useful memory: agents that do well on established memory tests complete few tasks in MemoryArena, where sessions depend on each other <span class="c">[[29](#ref-29)]</span>. The software around the model can matter as much as the retriever: in a comparison on 116 questions, simple text search beat vector search in every pairing when results were delivered inline, but delivering them as files often reversed this <span class="c">[[45](#ref-45)]</span>. And single runs mislead: swapping the harness flipped about as many hard-task outcomes as simply running the same setup again <span class="c">[[46](#ref-46)]</span>.

Those last two disagree on how much harnesses matter. One studied recall over chat logs and the other studied coding, and the second did find specific pairings with real effects. We read them together as: test your own combination, and run it more than once.

A smaller but frequent problem is the paper itself. While reading we noted cases where the text and the tables disagreed, where settings were tuned on the evaluation set, or where baselines were copied from other papers. We list what we noticed for every paper in the [reading notes](https://github.com/aibot-user/knobs/blob/main/research/corpus/notes.json).


## 4. Four small tests

Predictions and analysis code were committed before the main results. Answers are scored by exact match. Brackets show 95% intervals over whole histories. Usage limits interrupted the runs and made us cut sample sizes; the protocol records each change.

### 4.1 Same history, same budget: what should memory be?

Two models answered questions about invented project logs of about 10,000 tokens each: Haiku 5.5 on 12 logs (187 questions) and Sonnet 5.6 on 5 logs (78 questions).

| Memory | Haiku, 400 tokens | Haiku, 1,500 | Sonnet, 400 tokens | Sonnet, 1,500 |
|---|---|---|---|---|
| Most recent sessions | 22% [20–24] | 29% [27–32] | 23% [20–26] | 31% [27–36] |
| Running summary | 80% [76–84] | 94% [88–98] | 81% [80–81] | 85% [81–92] |
| Ledger of facts | 86% [80–91] | 95% [91–98] | 100% | 100% |
| Keyword search over the log | 88% [84–91] | 93% [89–96] | 87% [82–92] | 94% [86–100] |
| Ledger + search | 91% [87–95] | 97% [94–99] | 100% | 99% [96–100] |
| Whole log (no limit) | 99% [98–100] | | 100% | |

The average hides the useful part. At 400 tokens, Haiku / Sonnet:

| Question | Summary | Ledger | Search | Ledger + search |
|---|---|---|---|---|
| Unchanged or current value | 100 / 100% | 100 / 100% | 100 / 100% | 100 / 100% |
| First value, since overwritten | **8 / 0%** | 36 / 100% | 81 / 80% | 69 / 100% |
| Count of events | 79 / 100% | 83 / 100% | 100 / 100% | 92 / 100% |
| Two-step question | 100 / 100% | 100 / 100% | **16 / 13%** | 79 / 100% |

Three things follow. **Summaries forget history**, and a stronger model does not help: Sonnet's summaries dropped every overwritten value we asked about. **Search cannot follow a link it was not asked about**, whichever model reads the results. And **what you ask the model to write down matters more than the budget**: the ledger instruction, which asks for earlier values by name, beat a plain summary by 19 points for Sonnet [18.8–19.8]. For Haiku that difference is unclear (5.8 points [−1.7 to 13.6]), but adding search to its ledger helped by 5.3 points [0.4–10.6].

The ledger was told what kinds of fact matter, and the summary was not. That is a real design choice, but it also means the ledger would do worse on facts its format did not foresee.

**Both predictions failed.** We expected search to win on single facts; everything scored 100%. We expected summaries to win on counts; search did at least as well.

### 4.2 Summarising the summary

Three new facts arrived in each of eight rounds, and the model rewrote its notes under a word limit. We then asked about all 24 facts: 8 histories for Haiku, 5 for Sonnet (4 in one cell).

| Instruction | Haiku, 60 words | Haiku, 120 | Sonnet, 60 words | Sonnet, 120 |
|---|---|---|---|---|
| "Summarise for whoever continues" | 71% [63–80] | 84% [78–91] | 98% [94–100] | 98% [97–100] |
| Fixed headings | 52% [43–62] | 98% [94–100] | 93% [83–100] | 99% [98–100] |
| "You will be quizzed on every name, number…" | 89% [83–94] | 94% [88–98] | 97% [90–100] | 98% [97–100] |
| Facts kept word for word outside the summary | 100% | 100% | 100% | 100% |

The last row uses more space, so it shows what pinning buys, not a fair contest.

For the small model, wording mattered. Warning it about the quiz added 18 points at 60 words [5–29]. Fixed headings *cost* 19 points at 60 words [4–34] but *gained* 14 at 120 [8–20], perhaps because headings use up scarce space. Haiku lost people (55%) and reasons (58%) most often and bans (90%) least, across the three unpinned instructions at 60 words. Sonnet lost almost nothing.

**The prediction was mixed.** We expected older facts to fade. With the quiz warning at 60 words they did: Haiku kept 98% of the newest facts and 75% of the oldest, a gap of 23 points [10–35]. In Haiku's other settings the intervals include no difference.

*Correction.* Draft 1 said older facts survived as well as new ones or better. That came from a stand-in check of the note's text, used while quiz answers were missing. The complete quiz does not support it. The stand-in agreed with Haiku's quiz answers 92% of the time but was too generous.

We also ran an open model, Granite 4.1 8B. It often ignored the word limit, and our harness then cut the end of its notes, so we draw no conclusion from it here.

### 4.3 Longer context

Eight badges change hands five times each in a log. Haiku was asked who held a badge last, or third. The rest of the log was either plain chat or look-alike lines about *other* badges: 5 logs, 40 questions per cell.

![Figure 2. Haiku's accuracy as the log grows. Bands are 95% intervals over logs.](h3.svg)

| Padding | 2k tokens | 16k | 64k |
|---|---|---|---|
| Plain chat | 98% [92–100] | 85% [70–98] | 55% [40–70] |
| Look-alike lines | 100% | 70% [52–88] | 63% [50–72] |

**Half the prediction held.** Length hurt: from 2k to 64k tokens accuracy fell by 43 points [30–55] with plain padding and 38 [28–50] with look-alikes, although the facts were the same and 64k is far below the model's limit. Look-alike lines were *not* clearly worse than plain chat at either length.

Haiku almost never admitted defeat: of 33 wrong answers at 64k, one was "unknown". When it named the wrong *last* holder, 34 of 34 times it named an earlier holder of the same badge, which chance alone would do about a quarter of the time. That is the old-value failure reported for other models in section 3.3. We looked for this pattern after seeing the results.

In a one-log trial Sonnet 5.6 answered all 64 questions, up to 128k tokens. That suggests stronger models cope better with this task but cannot establish it.

### 4.4 When memory and evidence disagree

| Situation | Haiku 5.5 | Sonnet 5.6 | Granite 8B |
|---|---|---|---|
| File newer than memory, no dates | 98% | 100% | 85% |
| File newer than memory, dates | 100% | 100% | 70% |
| **File older than memory, no dates** | **2%** | **0%** | **0%** |
| **File older than memory, dates** | **100%** | **100%** | **70%** |
| Only an old memory, no dates | 100% | 100% | 80% |
| Only an old memory, dates | 58% | 94% | 70% |

There were 50 questions per cell for the Claude models and 20 for Granite. Without dates, nothing tells the model that the file is old, so 0–2% measures its default, trust the file, and not a mistake in reasoning. **The prediction held:** dates changed the answer in nearly every case. They also had a cost: Haiku often answered "unknown" when all it had was a dated, months-old memory.


## 5. What we would build

1. **Do not fill the window because you can.** Give smaller models short, selected context. Test 4.3.
2. **Keep the raw record** outside the window, and treat summaries and graphs as an index to it. Supported by section 3.1 and test 4.1.
3. **Trim old tool output first**, and summarise only when that is not enough. Section 3.2.
4. **Store when each fact was learned and pass the date to the model**, for files and tool results as well as memories. Sections 3.3 and 4.4.
5. **Tell the model what to write down**, including earlier values, and add search for weaker models. A plain "summarise this" loses history. Test 4.1.
6. **Pin what must not be lost**, such as permissions and the reasons for decisions. Sections 3.5 and 4.2.
7. **Test by question type** and run more than once. An average hid every failure in test 4.1.

## 6. Open questions

Who decides that a memory has expired? How can a summary be stopped from inventing permission? How do we delete a fact from everything derived from it? And do gains from experience survive on truly new tasks?

## 7. Limits

- The logs are short, synthetic and templated, which favours keyword search. Real conversations are messier.
- Samples are small: 5 to 12 histories per model in tests 4.1 and 4.2. Test 4.3 has 5 logs and one model, plus a one-log trial of another.
- Models from one company screened, read, checked and mostly took the tests, so shared blind spots are possible.
- We searched arXiv only. Choosing by citations favours well-known groups, and most papers are not peer reviewed.
- Each call carried about 500 extra tokens from the command-line tool.

## 8. Rerun it

Everything is in [`research/`](https://github.com/aibot-user/knobs/tree/main/research): the protocol, 3,812 records, screening decisions, reading notes, harnesses and results. Run `python3 harness/test_harness.py` to test the instruments, then `sh harness/run_all.sh claude` or `local`.


## References

<ol class="refs">
<li id="ref-1">Nelson F. Liu et al.. <em>Lost in the Middle: How Language Models Use Long Contexts</em>. 2023. <a href="https://arxiv.org/abs/2307.03172">arXiv:2307.03172</a></li>
<li id="ref-2">Charles Packer et al.. <em>MemGPT: Towards LLMs as Operating Systems</em>. 2023. <a href="https://arxiv.org/abs/2310.08560">arXiv:2310.08560</a></li>
<li id="ref-3">Adyasha Maharana et al.. <em>Evaluating Very Long-Term Conversational Memory of LLM Agents</em>. 2024. <a href="https://arxiv.org/abs/2402.17753">arXiv:2402.17753</a></li>
<li id="ref-4">Di Wu et al.. <em>LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory</em>. 2024. <a href="https://arxiv.org/abs/2410.10813">arXiv:2410.10813</a></li>
<li id="ref-5">Yuyang Hu et al.. <em>Memory in the Age of AI Agents</em>. 2025. <a href="https://arxiv.org/abs/2512.13564">arXiv:2512.13564</a></li>
<li id="ref-6">Pengfei Du. <em>Memory for Autonomous LLM Agents:Mechanisms, Evaluation, and Emerging Frontiers</em>. 2026. <a href="https://arxiv.org/abs/2603.07670">arXiv:2603.07670</a></li>
<li id="ref-7">Zhengye Bao et al.. <em>Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought</em>. 2026. <a href="https://arxiv.org/abs/2610.30755">arXiv:2610.30755</a></li>
<li id="ref-8">Guangren Wang. <em>Mnemon: Raw Records, Fast Judgments, Slow Thoughts</em>. 2026. <a href="https://arxiv.org/abs/2609.36059">arXiv:2609.36059</a></li>
<li id="ref-9">Yefan Zhou et al.. <em>Just-in-Time Memory: Learning to Curate Task-Adaptive Memory for LLM Agents</em>. 2026. <a href="https://arxiv.org/abs/2609.27334">arXiv:2609.27334</a></li>
<li id="ref-10">Yujie Zhao et al.. <em>AMA-Bench: Evaluating Long-Horizon Memory for Agentic Applications</em>. 2026. <a href="https://arxiv.org/abs/2602.22769">arXiv:2602.22769</a></li>
<li id="ref-11">Yiqi Wang et al.. <em>PACMI: Provenance-Aware Cascading Memory Invalidation for Long-Term LLM Agents</em>. 2026. <a href="https://arxiv.org/abs/2610.05732">arXiv:2610.05732</a></li>
<li id="ref-12">Chuanrui Hu et al.. <em>EverMemOS: A Self-Organizing Memory Operating System for Structured Long-Horizon Reasoning</em>. 2026. <a href="https://arxiv.org/abs/2601.02163">arXiv:2601.02163</a></li>
<li id="ref-13">Dongming Jiang et al.. <em>MAGMA: A Multi-Graph based Agentic Memory Architecture for AI Agents</em>. 2026. <a href="https://arxiv.org/abs/2601.03236">arXiv:2601.03236</a></li>
<li id="ref-14">Jiaqi Liu et al.. <em>SimpleMem: Efficient Lifelong Memory for LLM Agents</em>. 2026. <a href="https://arxiv.org/abs/2601.02553">arXiv:2601.02553</a></li>
<li id="ref-15">Run-Ze Fan et al.. <em>An Empirical Study of Harness Design for Coding Agents</em>. 2026. <a href="https://arxiv.org/abs/2609.20804">arXiv:2609.20804</a></li>
<li id="ref-16">Trang Nguyen et al.. <em>CliffCompaction: Cost-Efficient Compaction for Long-Horizon Coding Agents</em>. 2026. <a href="https://arxiv.org/abs/2609.26779">arXiv:2609.26779</a></li>
<li id="ref-17">Yupeng Su et al.. <em>ReFold: Training-Free Reversible Inter-Turn Context Folding for Long-Horizon Agents</em>. 2026. <a href="https://arxiv.org/abs/2610.07863">arXiv:2610.07863</a></li>
<li id="ref-18">William Hoy et al.. <em>Continuous Context Management</em>. 2026. <a href="https://arxiv.org/abs/2609.35540">arXiv:2609.35540</a></li>
<li id="ref-19">Yujiang Li et al.. <em>CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents</em>. 2026. <a href="https://arxiv.org/abs/2607.05378">arXiv:2607.05378</a></li>
<li id="ref-20">Xuan Zhang et al.. <em>AutoCompact: Learning When to Compact Context in Long-Horizon Coding Agents</em>. 2026. <a href="https://arxiv.org/abs/2610.02163">arXiv:2610.02163</a></li>
<li id="ref-21">Rulin Shao et al.. <em>Context Language Models</em>. 2026. <a href="https://arxiv.org/abs/2609.37725">arXiv:2609.37725</a></li>
<li id="ref-22">Hanxiang Chao et al.. <em>STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?</em>. 2026. <a href="https://arxiv.org/abs/2605.06527">arXiv:2605.06527</a></li>
<li id="ref-23">Md Nayem Uddin et al.. <em>From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents</em>. 2026. <a href="https://arxiv.org/abs/2604.20006">arXiv:2604.20006</a></li>
<li id="ref-24">Junyu Guo et al.. <em>When Context Changes: Understanding Update Failures in LLMs</em>. 2026. <a href="https://arxiv.org/abs/2609.38866">arXiv:2609.38866</a></li>
<li id="ref-25">Yi Ting Shen et al.. <em>Revoked but Still Authoritative: An Empirical Study of Revocation Enforcement in Agent-Memory Systems</em>. 2026. <a href="https://arxiv.org/abs/2609.08258">arXiv:2609.08258</a></li>
<li id="ref-26">DeepSeek-AI et al.. <em>DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence</em>. 2026. <a href="https://arxiv.org/abs/2606.19348">arXiv:2606.19348</a></li>
<li id="ref-27">DeepSeek-AI et al.. <em>DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression</em>. 2026. <a href="https://arxiv.org/abs/2609.19969">arXiv:2609.19969</a></li>
<li id="ref-28">Debopriyo Banerjee et al.. <em>The Bottleneck Is Retrieval, Not Reading: Diagnosing Evidence-Based Generation with RAG for Long Context Question Answering</em>. 2026. <a href="https://arxiv.org/abs/2610.26951">arXiv:2610.26951</a></li>
<li id="ref-29">Zexue He et al.. <em>MemoryArena: Benchmarking Agent Memory in Interdependent Multi-Session Agentic Tasks</em>. 2026. <a href="https://arxiv.org/abs/2602.16313">arXiv:2602.16313</a></li>
<li id="ref-30">Shijie Xia et al.. <em>Diagnosing and Mitigating Context Rot in Long-horizon Search</em>. 2026. <a href="https://arxiv.org/abs/2606.29718">arXiv:2606.29718</a></li>
<li id="ref-31">Jiayuan Liu et al.. <em>The Memory Curse: How Expanded Recall Erodes Cooperative Intent in LLM Agents</em>. 2026. <a href="https://arxiv.org/abs/2605.08060">arXiv:2605.08060</a></li>
<li id="ref-32">Pritam Dash et al.. <em>From Untrusted Input to Trusted Memory: A Systematic Study of Memory Poisoning Attacks in LLM Agents</em>. 2026. <a href="https://arxiv.org/abs/2606.04329">arXiv:2606.04329</a></li>
<li id="ref-33">Sidharth Pulipaka et al.. <em>Hidden in Memory: Sleeper Memory Poisoning in LLM Agents</em>. 2026. <a href="https://arxiv.org/abs/2605.15338">arXiv:2605.15338</a></li>
<li id="ref-34">Xianglin Yang et al.. <em>Zombie Agents: Persistent Control of Self-Evolving LLM Agents via Self-Reinforcing Injections</em>. 2026. <a href="https://arxiv.org/abs/2602.15654">arXiv:2602.15654</a></li>
<li id="ref-35">Tommaso Cerruti et al.. <em>Agent Memory Is a Surface for Endogenous Authorization Laundering</em>. 2026. <a href="https://arxiv.org/abs/2609.01836">arXiv:2609.01836</a></li>
<li id="ref-36">Chao Yao et al.. <em>Forgetting Without Restarting: Execution-State Unlearning for Stateful LLM Agents</em>. 2026. <a href="https://arxiv.org/abs/2609.04875">arXiv:2609.04875</a></li>
<li id="ref-37">Balachandra Devarangadi Sunil et al.. <em>Memory Poisoning Attack and Defense on Memory Based LLM-Agents</em>. 2026. <a href="https://arxiv.org/abs/2601.05504">arXiv:2601.05504</a></li>
<li id="ref-38">Jingwei Ni et al.. <em>Trace2Skill: Distill Trajectory-Local Lessons into Transferable Agent Skills</em>. 2026. <a href="https://arxiv.org/abs/2603.25158">arXiv:2603.25158</a></li>
<li id="ref-39">Haozhen Zhang et al.. <em>MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents</em>. 2026. <a href="https://arxiv.org/abs/2602.02474">arXiv:2602.02474</a></li>
<li id="ref-40">Peng Xia et al.. <em>SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning</em>. 2026. <a href="https://arxiv.org/abs/2602.08234">arXiv:2602.08234</a></li>
<li id="ref-41">Yoonho Lee et al.. <em>Meta-Harness: End-to-End Optimization of Model Harnesses</em>. 2026. <a href="https://arxiv.org/abs/2603.28052">arXiv:2603.28052</a></li>
<li id="ref-42">Peng Xia et al.. <em>RRSI: Regularized Recursive Self-Improvement of Agent Harnesses</em>. 2026. <a href="https://arxiv.org/abs/2609.24972">arXiv:2609.24972</a></li>
<li id="ref-43">Siwei Wu et al.. <em>ModularRSI: Modular and Generalizable Recursive Harness Self-Improvement</em>. 2026. <a href="https://arxiv.org/abs/2609.14857">arXiv:2609.14857</a></li>
<li id="ref-44">Hongqiang Lin et al.. <em>Beyond Endpoint Performance: Process-Level Evaluation of Self-Evolving Agents</em>. 2026. <a href="https://arxiv.org/abs/2609.24663">arXiv:2609.24663</a></li>
<li id="ref-45">Sahil Sen et al.. <em>Is Grep All You Need? How Agent Harnesses Reshape Agentic Search</em>. 2026. <a href="https://arxiv.org/abs/2605.15184">arXiv:2605.15184</a></li>
<li id="ref-46">Yangze Liu and Zhongyi Han. <em>What Does a Harness Buy? Tokens, Mostly</em>. 2026. <a href="https://arxiv.org/abs/2610.04433">arXiv:2610.04433</a></li>
</ol>
