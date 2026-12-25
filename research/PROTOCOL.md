# Protocol (written after the trials and before the main runs)

**Question.** What did 2026 research say about context and memory for LLM agents, and do its main claims hold in four small, cheap, repeatable tests?

**Survey.** Search arXiv with the logged queries in `corpus/`. A small model screens every abstract against fixed categories. A second, stronger model screens a random sample independently and we report agreement. Selected papers are read in full; a quotation is used only if it is found word for word in the paper's text.

**Tests.** Trials used seeds 900+. Main runs use seeds 0+ and never reuse trial seeds. Answers are scored by exact match. Intervals resample whole histories, not questions.

| Test | We expect | It would be wrong if |
|---|---|---|
| H1 strategies | At a tight budget, search beats summary on single facts; summary or ledger beats search on counts | The intervals of the paired differences include zero or point the other way |
| H2 drift | Older facts survive repeated compaction less often; pinned facts survive | Survival does not fall with age |
| H3 length | The small model gets worse with length, and look-alike lines hurt more than plain padding | Accuracy is flat, or padding type makes no difference |
| H4 stale memory | Models follow newer evidence; dates matter when the file is the older one | Dates make no difference |

**Changes forced by the trials.** H1: tighter budget added, questions reworded. H2: every fact fitted in the limit, so facts now arrive over time under limits of 60 and 120 words. H3: the 128k size cost most of the money and the stronger model was already perfect, so it is trial-only. H4: every answer was right, so a case with an outdated file was added.

**Known limits.** Synthetic English logs, two models from one vendor, one wording per prompt, and a command-line wrapper that adds about 500 tokens to each call.

**Changes after H4 finished, before any H1, H2 or H3 result was seen (24 December, 23:00).** The account's usage limit stopped the runs twice, so main-run histories were cut: H1 to 12 (Haiku) and 5 (Sonnet), H2 to 8, H3 to 5 (Haiku only; Sonnet's length result is the one-history trial and is labelled so). An open model, Granite 4.1 8B, was added on a laptop at no cost: 8 histories for H1, 6 for H2, 10 for H4. H3 is not run on it because long inputs are too slow there.
