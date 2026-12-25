## 4. Four small tests

Predictions and analysis code were committed before the main results. Answers are scored by exact match. Brackets show 95% intervals over whole histories. A usage limit cut the runs short, and we say where.

### 4.1 Same history, same budget: what should memory be?

Haiku 5.5 answered 187 questions about 12 invented project logs of about 10,000 tokens each.

| Memory | 400 tokens | 1,500 tokens |
|---|---|---|
| Most recent sessions | 22% [20–24] | 29% [27–32] |
| Running summary | 80% [76–84] | 94% [88–98] |
| Ledger of facts | 86% [80–91] | 95% [91–98] |
| Keyword search over the log | 88% [84–91] | 93% [89–96] |
| Ledger + search | 91% [87–95] | 97% [94–99] |
| Whole log (no limit) | 99% [98–100] | |

The average hides the useful part. At 400 tokens:

| Question | Summary | Ledger | Search | Ledger + search |
|---|---|---|---|---|
| Unchanged or current value | 100% | 100% | 100% | 100% |
| First value, since overwritten | **8%** | 36% | 81% | 69% |
| Count of events | 79% | 83% | 100% | 92% |
| Two-step question | 100% | 100% | **16%** | 79% |

Summaries forget history. Search cannot follow a link it was not asked about. Combining them beat search alone by 3.2 points [0.4–5.9] and the ledger alone by 5.3 [0.4–10.6].

**Both predictions failed.** We expected search to win on single facts; everything scored 100%. We expected summaries to win on counts; search did at least as well.

### 4.2 Summarising the summary

Three new facts arrived in each of eight rounds, and Haiku rewrote its notes under a word limit. The runs stopped before every quiz question was asked, so we report whether each fact is still written in the final note. This check was added afterwards. It agrees with the 1,125 quiz answers we have 92% of the time and is slightly generous. It covers 63 of 64 note histories.

| Instruction | 60 words | 120 words |
|---|---|---|
| "Summarise for whoever continues" | 79% [71–87] | 91% [82–97] |
| Fixed headings | 68% [56–82] | 100% [100–100] |
| "You will be quizzed on every name, number…" | 95% [91–98] | 92% [85–98] |
| Facts kept word for word outside the summary | 100% | 100% |

The last row uses more space, so it shows what pinning buys, not a fair contest. At 60 words, reasons (69%) and people (71%) were lost most; bans (96%) and numbers (92%) least.

**The prediction failed.** We expected older facts to fade. They survived as well as new ones or better: with fixed headings at 60 words, 83% of the oldest and 56% of the newest remained. In this test the danger was not decay but a full note with no room for news.

We also ran an open model, Granite 4.1 8B. It often ignored the word limit, and our harness then cut the end of its notes, so we draw no conclusion from it here.

### 4.3 Longer context (trial only)

The main run did not finish. In a one-history trial with 16 questions per size, Haiku scored 16, 11, 7 and 9 at 2k, 16k, 64k and 128k tokens, while Sonnet 5.6 answered all 64. This fits the idea that length hurts smaller models more, but one history cannot establish it.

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
