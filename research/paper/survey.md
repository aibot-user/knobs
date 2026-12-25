## 3. What the 2026 papers say

We group the evidence by the decision a builder has to make. Each subsection ends with how strong we think the evidence is. Most of these papers are preprints, and many compare systems without error bars, so a single result should be read as a lead, not a fact.

### 3.1 What to store: the record or a rewrite of it?

The most common design of the last few years extracts facts from a conversation, stores the facts and discards or demotes the conversation. The clearest shift in 2026 is evidence against doing that alone.

Plain retrieval over the raw history ranked first among the compared memory systems in six of seven benchmark and model settings in one study [@2610.30755]. In the same study, switching off a popular system's updates and deletions *improved* its accuracy on LoCoMo. A second system keeps raw dated records, adds a background index and leaves the judgement to question time; with GPT-4.1-mini answering it scored higher on LoCoMo than 14 systems in a public re-evaluation, which used a different grader, but came tenth of 12 on BEAM-100K [@2609.36059]. A third stores raw successful trajectories and condenses them only when a task arrives; with a small executor it beat SkillOS, which curates at write time, by about 16 points on ALFWorld and WebShop, and with a stronger executor by 6 to 9 points [@2609.27334].

Part of the reason appears to be loss at write time. In one AMA-Bench ablation, all four methods tested lost accuracy once constructed memory replaced the original observations, by 20–41% in relative terms, before retrieval added its own losses [@2602.22769]. In a small diagnostic, rewriting a memory in place badly hurt questions about the past, because the earlier value was gone [@2610.05732]. A survey from March reaches the same recommendation: repeated compression loses rare details, so keep a full-fidelity store outside the window [@2603.07670].

There is a serious case for structure too. Systems that organise memory into episodes, scenes or graphs report gains over their baselines [@2601.02163; @2601.03236]. A pipeline that filters dialogue, rewrites it as self-contained facts and answers from those reported using about 30 times fewer tokens per question than full-context methods [@2601.02553].

The two groups can be partly reconciled: structure can be an *index* over a record that is still there. That is our reading, and it does not cover systems of the last kind, which answer from the rewrite.

**Strength: moderate.** Several independent groups agree on direction. Margins are often small, budgets differ between systems, and one headline margin was only 0.13 points.

### 3.2 When the window fills: trimming, summarising, or neither

Agents that work for hours must drop something. Four findings stand out.

*Trimming first is a strong baseline.* Across four models and two coding benchmarks, removing old tool output in stages and summarising only afterwards had success comparable to other managed strategies and was cheapest in seven of eight model and benchmark panels [@2609.20804]. A rule-based method that never summarises beat one agent's built-in summariser with Kimi K2.6 at a tight threshold [@2609.26779]. Removing repeated output and folding finished turns, with both restorable, cut tokens by 18–60%, with no detectable loss of task success at the full window [@2610.07863].

*The benefit depends on the window.* The advantage of managing context over not managing it shrank as the window grew from 32k to 128k tokens [@2609.20804]. On short coding tasks, four different strategies had similar success rates [@2609.26779].

*Fewer tokens is not the same as lower cost.* Rewriting a compact memory every turn cut input tokens by roughly 76–84%, yet for two of four models keeping the full history was cheaper, because an unchanged prefix can be served from the prompt cache [@2609.35540]. Success also fell for three of the four models.

*The summariser matters, and it can be trained.* Changing only the summariser, with the acting agent fixed, moved SWE-bench Verified accuracy by 6.5 points [@2607.05378]. Training one agent jointly on coding and on when and how to compact raised its pass rate from 30.4% to 39.6% on the same benchmark; the design does not separate the two [@2610.02163]. Letting a model edit its own context as a file generally matched or beat other context strategies at equal or lower compute [@2609.37725].

**Strength: moderate to good** for coding agents, where the tests are objective. Weak elsewhere.

### 3.3 When facts change: staleness and updates

Finding the right memory is not enough if it is no longer true. STALE tested whether assistants notice that a later message quietly invalidates an earlier one; the best off-the-shelf model reached 55.2% [@2605.06527]. Models did worst when the question itself assumed the old state. Memora adds a penalty for using obsolete memories, and that penalty lowered the score of every model and memory agent tested [@2604.20006].

One mechanistic study suggests why. In a controlled overwrite task, nearly all of Qwen2.5-7B's failures returned an *old value of the right variable*, and probes on several open models could often still recover the current value at rates above a control [@2609.38866]. The update was often still available inside the model that answered with the old version.

Marking a fact as withdrawn also fails if the mark is not passed on. None of five memory systems enforced revocation in every setting tested. Returning the store's validity metadata to the agent cut unsafe actions from 42.2% to as low as 1.2%, while a stronger prompt alone barely helped [@2609.08258].

**Strength: good on the problem, early on the cure.** The scenarios are mostly synthetic.

### 3.4 Does a longer window solve it?

Long windows are now cheap to offer. DeepSeek-V4 reports a million-token context at an estimated 10% of its predecessor's cache [@2606.19348], and its follow-up cuts the persistent cache further [@2609.19969]. Reading everything can work well: in a small multi-paper pilot, it beat every retrieval variant on the answerable questions for all five frontier models tested, though retrieval did better at declining the unanswerable ones [@2610.26951]. On MemoryArena, adding external memory or retrieval to GPT-5-mini did not consistently beat giving it the full history [@2602.16313].

But capacity is not the same as use. In long searches, agents increasingly gave up or settled for uncertain answers well before the window was full [@2606.29718]. Longer visible history even changed *behaviour*: cooperation fell in 18 of 28 model and game settings as agents saw more of the past. In a follow-up on one of the games, replacing most of the history with cooperative records restored much of it, so content and not only length was responsible [@2605.08060].

**Strength: moderate.** Length, difficulty and content are hard to separate, and few studies do.

### 3.5 Memory as an attack surface

A poisoned prompt ends with the session. A poisoned memory does not. A systematic study found that successful malicious writes went on to affect later sessions, far more in one agent than in another [@2606.04329]. A planted false memory, once retrieved for a related agent task, led to the attacker's intended action in 60–89% of evaluations [@2605.15338]. Payloads that copy themselves survive a sliding window, and prompt-based defences left attack success above 60% [@2602.15654].

Two results matter for anyone who summarises. First, summaries can invent permission: agents that updated their memory step by step stored authority that nobody had granted, and later agents acted on it almost every time [@2609.01836]. Periodically rebuilding memory from the full history reduced this, at a higher token cost. Second, deletion is harder than it looks: removing the stored record did not reduce leakage, because the information survived in state derived from it [@2609.04875].

Realistic conditions soften some attacks. One attack that reached 62% against an empty memory fell to under 7% when relevant legitimate memories were already present [@2601.05504].

**Strength: good that the risk is real, weak on rates**, which depend heavily on wording and on the agent tested.

### 3.6 Learning from experience

Memory is also how agents improve while the underlying model stays fixed, by distilling past runs into reusable skills [@2603.25158] or by learning which memory operations to apply [@2602.02474]. Skills can also grow alongside reinforcement learning of the model itself [@2602.08234]. The most-cited paper on this theme in our reading set searches over the harness, the code around a fixed model [@2603.28052]. In that work, giving the search full execution traces far outperformed giving it scores and summaries, which echoes section 3.1.

Studies that test transfer are more sober. In one ablation, removing the safeguards *raised* the score on the tasks used for evolution and *lowered* the average on three other benchmarks, to barely above the unevolved harness [@2609.24972]. In another study, evolving all modules at once fell below the unevolved starting point on Terminal-Bench 2.0, while evolving them separately and then combining them improved on it under the same budget [@2609.14857]. A process-level benchmark found that gains on similar tasks often weakened when conditions shifted [@2609.24663]. The teacher can matter too: a 7B model did far worse with skills it distilled itself than with skills from a stronger model, although a much stronger learner improved well on its own [@2602.08234].

**Strength: moderate that gains exist, weak on how far they transfer.**

### 3.7 Can we trust the benchmarks?

Three warnings recur. High recall does not imply useful memory: agents that do well on established memory tests complete few tasks in MemoryArena, where sessions depend on each other [@2602.16313]. The software around the model can matter as much as the retriever: in a comparison on 116 questions, simple text search beat vector search in every pairing when results were delivered inline, but delivering them as files often reversed this [@2605.15184]. And single runs mislead: swapping the harness flipped about as many hard-task outcomes as simply running the same setup again [@2610.04433].

Those last two disagree on how much harnesses matter. One studied recall over chat logs and the other studied coding, and the second did find specific pairings with real effects. We read them together as: test your own combination, and run it more than once.

A smaller but frequent problem is the paper itself. While reading we noted cases where the text and the tables disagreed, where settings were tuned on the evaluation set, or where baselines were copied from other papers. We list what we noticed for every paper in the [reading notes](https://github.com/aibot-user/knobs/blob/main/research/corpus/notes.json).
