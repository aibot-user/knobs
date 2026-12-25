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
