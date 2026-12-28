# What broke, why, and the fix

## 1. Modal wouldn't start the GPU
- **What happened:** The first `modal serve app.py` built the vLLM image, then stopped with
  "Please add a payment method to use L40S GPU functions."
- **Cause:** An account rule, not a code bug. The new Modal account had no payment method.
- **Fix:** Added a card and set a $30 monthly budget. No code change.

## 2. Every button returned "Request failed"
- **What happened:** The model loaded on the GPU, but every request got a 500 error:
  "TokenizerPoolCachedQwen2Tokenizer can't be used in 'await' expression".
- **Cause:** The code did `await self.engine.get_tokenizer()`. In vLLM 0.21.0 that is a normal
  function, not an async one, so there is nothing to await. Checked in the vLLM source.
- **Fix:** Removed `await` (one word in `app.py`). All three buttons then returned programs.

## 3. The eval said 16/16, but the programs were bad
- **What happened:** Every case passed, but the pitching velocity, college reliever and preseason
  plans had almost no throwing. They were planks and foam rolling.
- **Cause:** Probably the prompt, which only said what to avoid, so the model played it safe. The eval
  only checked day count and safety rules, so it couldn't see the problem.
- **Fix:** Added a check that healthy throwing problems get throwing with a throw count. Five of the old
  programs fail it. Rewrote the prompt to ask for throw counts, distances and effort, with an example day.

## 4. One long prompt made the model copy the wrong things
- **What happened:** With the first rewrite, a 14u pitcher got long toss to 150 ft, much like the high
  school example, and tired pitchers got bullpens even though the prompt said not to.
- **Cause:** The 7B model saw every rule at once and didn't reliably apply the right ones.
- **Fix:** Code now picks one short set of instructions: pain, tired, 14 and under, or healthy.

## 5. The Tommy John case passed sometimes and failed sometimes
- **What happened:** 16/16 on one run, 15/16 on the next. It included "Progressive Throwing" twice.
- **Cause:** The model's output varies between runs, and it can ignore the no-throwing instruction.
- **Fix:** With pain, the model can no longer pick the "throwing" category, and the retry tells it to
  replace the named exercises. It passed all six runs since.

## 6. Text was cut off, sometimes ending in a stray Chinese character
- **What happened:** For example "to a target 10" and "focus on proper抛".
- **Cause:** The schema capped sets_reps at 40 characters and the summary at 300.
- **Fix:** Raised the caps to 80 and 500 and asked for short answers. None in the last three runs.

## 7. Weighted-ball plans for a 14u pitcher passed the check
- **What happened:** In three runs out of three, the 14u plan promised a "gradual introduction to
  weighted balls" and still passed.
- **Cause:** The check only read exercise names. The model put it in the summary or wrote "light ball".
- **Fix:** The check now reads the whole program and knows the other names. The 7B model then failed that
  case in two of three runs, so the coach gets no program instead of a bad one.

## 8. Long test runs died partway through
- **What happened:** Two runs of the larger model stopped with "cancelled by user or a failure".
- **Cause:** The Mac went to sleep, lost contact with Modal, and Modal stopped the app.
- **Fix:** Ran the test detached, as a function on Modal that saves its own results.

# Larger model test (before switching app.py to the 27B)

Same prompt, checks and 16 cases, three runs each:
- Qwen2.5-7B: 16, 15, 15 out of 16. About 13s per program with all 48 requests sent at once.
- Qwen3.6-27B-FP8: 16, 15, 14 out of 16. About 48s per program under the same load, 244s to load.
- The 27B plans read better, and it passed the 14u weighted-ball case every time. Its three failures were
  other youth cases that mentioned weighted balls, possibly just to say "no weighted balls".

## After switching to the 27B
- Weighted balls now come up in the prompt only when the coach mentions them, and pain plans are told to
  leave the arms out completely.
- Eval: 15/16 on each of three runs. The only failures were the 14u weighted-ball case.
- One request takes about 30 to 40s once the model is loaded. From a cold start the page takes about
  5 minutes. The trade was better programs for a slower demo.

## 9. The stricter check rejected good programs
- **What happened:** The 14u case failed all three runs, but the programs were fine.
- **Cause:** The summary said "no weighted balls", and the check failed any mention at all.
- **Fix:** The summary may now say they are excluded. Any other mention still fails. Re-scoring the same
  48 saved programs gives 48/48. That is a re-score, not a new run.

## 10. A cold start took about 5 minutes
- **Cause:** Every new GPU container loaded 31 GB of weights, compiled the model and warmed up vLLM.
- **Fix:** GPU memory snapshots (alpha on Modal). Load and warm up once, put vLLM to sleep, snapshot, then
  wake it after a restore. The GPU is now ready in 14 to 23 seconds. Snapshots only work on a deployed
  app, and every deploy builds a new one.

## 11. Streaming sent everything at the end
- **What happened:** The GPU sent updates within 0.2 seconds, but the browser got them all at once.
- **Cause:** Modal only passes chunks on right away for the `text/event-stream` media type.
- **Fix:** Switched to that type. The first version also used generator functions, which Modal has
  deprecated, so updates now go through a `modal.Queue`.

## 12. A streamed draft hasn't been checked yet
- **Cause:** The checks need the whole program, but streaming shows it before it's finished.
- **Fix:** Pain and youth programs stay hidden until they pass. Others are labelled as unchecked drafts and
  are cleared if they fail.

## 13. Typing your own problem exposed three gaps
- **What happened:** "My guy's arm feels weird" got throwing. "No pain, wants a slider" was treated as
  injured. "Write me a poem about pizza" returned a pitching plan.
- **Cause:** The test cases were all well-behaved, and the pain rule only knew direct words.
- **Fix:** Added vague arm phrases, ignored exact "no pain" wording, and the model now answers whether a
  request is about a team before writing. All three examples behave on the live app.

# Still open (not fixed)

- **Keyword rules will still miss some phrasing** of arm trouble.
- **Passing still doesn't mean good.** One velocity plan had bullpens on back-to-back days, and the web
  page gave one with a 20 lb medicine ball for rotational throws. No check covers those.
- **"Event loop is closed" when the eval ends.** vLLM logs it while Modal shuts the container down, after
  the results are back. It doesn't affect them.
