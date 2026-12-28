# Coach Program Generator on Modal

A coach describes their team's problem and gets a starter training program. An open model
(Qwen3.6-27B-FP8) runs on a Modal GPU with vLLM.

This is a standalone demo built around a problem from ThrowBook. It is not part of the
ThrowBook product, and its output is not medical advice.

## Run it

    pip install modal
    modal setup            # sign in, once
    modal deploy app.py    # permanent URL. The first request builds the snapshot (about 5 minutes)
    modal serve app.py     # temporary URL for testing, no snapshot
    modal run app.py       # batch eval over 16 made-up cases, no snapshot

Stop it when you're done: `modal app stop coach-program-generator`.

## How it works

- **GPU memory snapshot:** the model is loaded and warmed up once per deploy, then Modal saves the CPU and
  GPU memory. Later cold starts restore that instead of loading again.
- **Live streaming:** the GPU container puts updates on a `modal.Queue`, and the web function streams them
  to the browser. Healthy adult programs show as an unchecked draft. Pain and youth programs stay hidden
  until they pass the checks.
- **Off-topic requests** are turned away: the model first answers yes or no to "is this about a team?"
- **Structured output:** the model can only write JSON that matches a schema.
- **Code picks the instructions:** pain, tired, 14 and under, or healthy. With pain, the "throwing"
  category is removed from the schema.
- **Checks:** `checks.py` checks day count, no throwing when pain is mentioned, no weighted balls for
  youth, and that healthy throwing problems get throwing with a throw count. A failed program gets one
  retry. If it still fails, none is returned.
- **Cost:** the web page is a separate CPU function. The GPU stops after five idle minutes, and
  `max_containers=1` caps it at one.

## Measured on an L40S

| | Before | With snapshot and streaming |
|---|---|---|
| GPU ready from a cold start | about 4.5 minutes | 14 to 23 seconds |
| First words on screen, cold | about 5 minutes | 20 to 25 seconds |
| First words on screen, warm | 30 to 40 seconds | about 1.5 seconds |

Finishing a program still takes about 25 to 40 seconds. Latest eval: 47/48 over three runs of 16 cases
after one retry, 46/48 before it.

## Limits

The pain and youth rules use keyword matching. They catch phrases like "my arm feels weird" and ignore "no
pain", but other wordings can still slip through or over-trigger. The weighted-ball rule can reject a plan
that only explains why it leaves them out. Nobody has reviewed the programs for coaching quality beyond
these rules.
