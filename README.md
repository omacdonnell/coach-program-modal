# Coach Program Generator on Modal

A coach describes their team's problem and gets a starter training program. An open model
(Qwen3.6-27B-FP8) runs on a Modal GPU with vLLM.

This is a standalone demo built around a problem from ThrowBook. It is not part of the
ThrowBook product, and its output is not medical advice.

## Run it

    pip install modal
    modal setup            # sign in, once
    modal serve app.py     # temporary URL for testing
    modal run app.py       # batch eval over 16 made-up cases
    modal deploy app.py    # permanent URL

Stop it when you're done: `modal app stop coach-program-generator`.

## How it works

- `Model` is a GPU class. The model loads once per container; weights are cached in a Volume.
- Output is constrained to a JSON schema.
- Code picks the instructions: pain, tired, 14 and under, or healthy. With pain, the "throwing"
  category is removed from the schema.
- `checks.py` checks day count, no throwing when pain is mentioned, no weighted balls for youth, and
  that healthy throwing problems get throwing with a throw count. A failed program gets one retry; if it still fails, none is returned.
- The web app is a separate CPU function, so serving the page doesn't need a GPU.
- `modal run` sends all cases at once with `starmap`.

## Limits

The pain and youth rules use keyword matching, so they can miss phrasing ("my arm feels
weird") or over-trigger ("no pain"). Nobody has reviewed the programs for coaching quality
beyond these rules.
