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
