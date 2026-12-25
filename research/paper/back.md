## 5. What we would build

1. **Keep the raw record** outside the window, and treat summaries and graphs as an index to it. Supported by section 3.1 and test 4.1.
2. **Trim old tool output first**, and summarise only when that is not enough. Section 3.2.
3. **Store when each fact was learned and pass the date to the model**, for files and tool results as well as memories. Sections 3.3 and 4.4.
4. **Combine notes with search**, because they fail on different questions. Test 4.1.
5. **Pin what must not be lost**, such as permissions and bans. Sections 3.5 and 4.2.
6. **Test by question type** and run more than once. An average hid every failure in test 4.1.

## 6. Open questions

Who decides that a memory has expired? How can a summary be stopped from inventing permission? How do we delete a fact from everything derived from it? And do gains from experience survive on truly new tasks?

## 7. Limits

- The logs are short, synthetic and templated, which favours keyword search. Real conversations are messier.
- Test 4.1 has one model. Test 4.2 has eight histories. Test 4.3 is a trial. Sample sizes were cut when the usage limit was reached.
- Models from one company screened, read, checked and mostly took the tests, so shared blind spots are possible.
- We searched arXiv only. Choosing by citations favours well-known groups, and most papers are not peer reviewed.
- Each call carried about 500 extra tokens from the command-line tool.

## 8. Rerun it

Everything is in [`research/`](https://github.com/aibot-user/knobs/tree/main/research): the protocol, 3,812 records, screening decisions, reading notes, harnesses and results. Run `python3 harness/test_harness.py` to test the instruments, then `sh harness/run_all.sh claude` or `local`.
