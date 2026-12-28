"""Coach Program Generator: an open model served with vLLM on Modal.

  modal serve app.py      # temporary dev URL, reloads on edit
  modal run app.py        # batch eval over cases.py, in parallel
  modal deploy app.py     # permanent URL
"""
import json
import queue
import time

import modal

from checks import PAIN, REFERRAL, RESTING, WEIGHTED, YOUTH, check, schema_for

MODEL = "Qwen/Qwen3.6-27B-FP8"

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    # The second setting stops a multi-GPU debug check that logs warnings after a snapshot restore.
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TORCH_NCCL_DUMP_ON_TIMEOUT": "0"})
    .add_local_python_source("checks", "cases")
)
web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi[standard]")
    .add_local_python_source("checks", "cases")
)

app = modal.App("coach-program-generator")
weights = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

SYSTEM = """You are an experienced baseball coach writing one week of training for another coach.
Return exactly the requested number of training days. Every day must work on the coach's main problem.
Use specific exercises a coach could run today. Always give real sets and reps, never "N/A".
Keep each sets_reps under 12 words.
"""

# Used when pain or injury is mentioned.
PAIN_RULES = """This athlete has pain or an injury. Include no throwing of any kind, not even light, progressive
or simulated throwing, and do not use the word "throwing" in exercise names. Use lower body, core,
mobility and easy conditioning. Leave the arms out completely: no swimming, rowing, push-ups, hanging,
or wrist, forearm, elbow or shoulder exercises."""

# Added for youth only when the coach brings up weighted balls. Otherwise the model volunteers them.
NO_WEIGHTED = """
- The coach asked about weighted balls. Leave them out, use regular baseballs, and do not mention weighted,
  heavy or light balls anywhere in the program."""

# Used when players are tired or need recovery.
RESTING_RULES = """These athletes are healthy but tired. This is a recovery week. No bullpens, no long toss and no
throwing above 50% effort. Use easy catch (15 to 20 throws, 30 to 60 ft) on at most half the days.
Fill the rest with mobility, easy conditioning, light strength and full rest."""

# Used for healthy players 14 and under.
YOUTH_RULES = """These are healthy kids 14 and under, so teach the skill with short, fun practice:
- Put throwing or position drills in every day, aimed at the main problem.
- Keep throwing to 20 to 40 total throws a day, no farther than 90 ft and no harder than 75% effort.
- Use targets, games and simple cues. No bullpens on back-to-back days.

Example of one good day, as name | category | sets_reps. Match its detail, but do not copy it:
Focus: Hitting the target
- Skips and arm swings | mobility | 2 rounds of 20 yards
- One-knee throws to partner's chest | throwing | 10 throws, 30 ft, 50%
- Strike zone target game | throwing | 15 throws, 45 ft, 70%
- Balance holds at leg lift | skill | 2 sets of 5, hold 3 seconds"""

# Used for every other healthy athlete.
HEALTHY_RULES = """These athletes are healthy, so train the actual skill:
- For pitching or throwing problems, put throwing on most days. Give the number of throws or pitches,
  the distance, and the effort as a percent.
- At most two bullpens a week, never on back-to-back days. Put light catch or strength between them.
- For fielding or catching problems, build each day around drills for that position.
- Make each day different. Strength and mobility support the skill work. They do not replace it.
- Use category "throwing" only when a ball is thrown, and "skill" for footwork, glove and blocking drills.

Example of one good day for a healthy high school pitcher, as name | category | sets_reps. Match its
detail, but do not copy it:
Focus: Bullpen day
- Band external rotations | mobility | 2 sets of 12 each arm
- Catch play build-up | throwing | 20 throws, 30 to 90 ft, 60%
- Bullpen, fastballs and changeups | throwing | 25 pitches, 60 ft, 85%
- Reverse lunges | strength | 3 sets of 8 each leg"""


def rules_for(description):
    """Code picks the instructions, so the model only sees the ones that apply. Pain always wins."""
    if PAIN.search(description):
        return PAIN_RULES
    if RESTING.search(description):
        return RESTING_RULES
    if YOUTH.search(description):
        return YOUTH_RULES + (NO_WEIGHTED if WEIGHTED.search(description) else "")
    return HEALTHY_RULES


# max_containers=1 caps GPU spend if the public URL gets hit a lot.
@app.cls(image=gpu_image, gpu="L40S", volumes={"/root/.cache/huggingface": weights},
         scaledown_window=300, timeout=600, startup_timeout=1200, max_containers=1,
         enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
@modal.concurrent(max_inputs=32)
class Model:
    # Runs once per deploy. Modal then snapshots the CPU and GPU memory, and later cold starts restore
    # that instead of loading the model again. (Only for deployed apps, not modal serve or modal run.)
    @modal.enter(snap=True)
    async def load(self):
        from vllm import AsyncLLMEngine, AsyncEngineArgs

        start = time.time()
        self.engine = AsyncLLMEngine.from_engine_args(
            AsyncEngineArgs(
                model=MODEL, max_model_len=8192, enable_sleep_mode=True,
                limit_mm_per_prompt={"image": 0, "video": 0}))  # text only, saves GPU memory
        # Warm up on a real request so that work is in the snapshot too.
        async for _ in self._tokens([{"role": "user", "content": "Plan one day."}], schema_for(""), 64):
            pass
        await self.engine.sleep(1)  # weights move to CPU memory, the empty KV cache is dropped
        print(f"model loaded, warmed up and asleep in {time.time() - start:.0f}s")

    @modal.enter(snap=False)
    async def wake(self):
        start = time.time()
        await self.engine.wake_up()
        print(f"model awake in {time.time() - start:.1f}s")

    async def _tokens(self, messages, schema, max_tokens=2500):
        """Yield the full text so far each time the model writes more."""
        import uuid
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        tokenizer = self.engine.get_tokenizer()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)  # answer directly, faster
        params = SamplingParams(temperature=0.3, max_tokens=max_tokens,
                                structured_outputs=StructuredOutputsParams(json=schema))
        async for out in self.engine.generate(prompt, params, str(uuid.uuid4())):
            yield out.outputs[0].text

    async def _run(self, description, days_per_week):
        """Yield events while writing: drafts or progress, then one final result."""
        from partial_json_parser import loads as parse_partial

        start = time.time()
        # Pain and youth programs are never shown until they pass the checks.
        hold = bool(PAIN.search(description) or YOUTH.search(description))
        schema = schema_for(description)
        messages = [{"role": "system", "content": SYSTEM + rules_for(description)},
                    {"role": "user", "content": f"{description}\nTraining days per week: {days_per_week}"}]
        first_problems, first_text = None, None
        for attempt in (1, 2):
            yield {"type": "writing", "attempt": attempt, "hold": hold}
            text, last_sent = "", 0
            async for text in self._tokens(messages, schema):
                first_text = first_text or round(time.time() - start, 1)
                if time.time() - last_sent < 0.15:
                    continue
                last_sent = time.time()
                try:
                    draft = parse_partial(text)
                except Exception:
                    continue  # not enough text to parse yet
                if hold:
                    yield {"type": "progress", "day": len(draft.get("days", []))}
                else:
                    yield {"type": "draft", "program": draft}
            try:
                program = json.loads(text)
                problems = check(description, days_per_week, program)
            except json.JSONDecodeError:
                program, problems = None, ["output was cut off or was not valid JSON"]
            if attempt == 1:
                first_problems = problems
            if not problems:
                break
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "Fix these and return the whole program. Replace any exercise named here "
                          "with a different one: " + "; ".join(problems)}]
        if program and PAIN.search(description):
            program["summary"] = REFERRAL  # set by code, not left to the model
        yield {"type": "result", "ok": not problems, "program": program if not problems else None,
               "problems": problems, "first_attempt_problems": first_problems, "attempts": attempt,
               "first_text_seconds": first_text, "seconds": round(time.time() - start, 1)}

    @modal.method()
    async def generate(self, description: str, days_per_week: int, updates: modal.Queue | None = None):
        """Return the final result. With a Queue, also send every event there as it happens."""
        async for event in self._run(description, days_per_week):
            if updates is not None:
                await updates.put.aio(event)
        return event


@app.function(image=web_image, timeout=900)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, StreamingResponse
    from pydantic import BaseModel, Field

    api = FastAPI()

    class Request(BaseModel):
        description: str = Field(min_length=5, max_length=500)
        days_per_week: int = Field(ge=1, le=7)

    @api.get("/", response_class=HTMLResponse)
    def home():
        return PAGE

    @api.post("/program")
    async def program(req: Request):
        def sse(event):
            return f"data: {json.dumps(event)}\n\n"

        async def events():
            try:
                stats = await Model().generate.get_current_stats.aio()
                cold = stats.num_total_runners == 0
            except Exception:
                cold = None  # only used for the label on the page
            yield sse({"type": "starting", "cold": cold})
            try:
                # The GPU container puts updates on a Queue and this one passes them to the browser.
                async with modal.Queue.ephemeral() as updates:
                    call = await Model().generate.spawn.aio(req.description, req.days_per_week, updates)
                    event = {}
                    while event.get("type") != "result":
                        try:
                            batch = await updates.get_many.aio(100, timeout=1)
                        except queue.Empty:
                            batch = []
                        if not batch:
                            try:  # quiet: still working, or did it crash?
                                batch = [await call.get.aio(timeout=0)]
                            except TimeoutError:
                                continue
                        for event in batch:
                            yield sse(event)
            except Exception as e:
                print(f"request failed: {e!r}")
                yield sse({"type": "error"})

        # Modal only passes chunks on right away for this media type. Others are buffered.
        return StreamingResponse(events(), media_type="text/event-stream")

    return api


# The batch eval: every case runs in parallel on the same GPU container.
@app.local_entrypoint()
def main():
    from cases import CASES

    start = time.time()
    results = list(Model().generate.starmap(CASES))
    first = sum(not r["first_attempt_problems"] for r in results)
    final = sum(r["ok"] for r in results)
    for (desc, days), r in zip(CASES, results):
        status = "PASS" if r["ok"] else "FAIL"
        print(f"{status}  attempts={r['attempts']}  {desc} ({days}d)")
        for p in r["first_attempt_problems"]:
            print(f"      first try: {p}")
    print(f"\nfirst try: {first}/{len(CASES)}   after one retry: {final}/{len(CASES)}"
          f"   wall time: {time.time() - start:.0f}s")


PAGE = r"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Coach Program Generator</title>
<style>
:root{color-scheme:dark;--bg:#101714;--card:#19231f;--line:#304039;--text:#f3f1e8;--dim:#a9b8af;--accent:#f0924c;
--throwing:#f0924c;--strength:#7db4f0;--mobility:#7fd49b;--skill:#f0cf65;--recovery:#c3a6ee;--bad:#ff8f80}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:18px/1.45 system-ui,sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 24px 24px}
h1{font-size:38px;line-height:1.1;letter-spacing:-.02em;margin:0 0 8px}.lead{color:var(--dim);margin:0 0 18px}
button,textarea,input{font:inherit;color:inherit;border:1px solid var(--line);border-radius:8px;background:var(--card);padding:10px 14px}
button{cursor:pointer}button:hover{border-color:var(--dim)}:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0}textarea{width:100%;display:block;resize:vertical}
.ask{display:block;font-weight:650;margin-bottom:8px}.examples{color:var(--dim);font-size:16px}.examples button{padding:6px 12px}
#n{width:72px}#go{background:var(--accent);border-color:var(--accent);color:#1b1008;font-weight:650}
#go:disabled{opacity:.45;cursor:default}
#steps{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;list-style:none;margin:24px 0 10px;padding:0}
#steps li{border-top:4px solid var(--line);padding-top:8px;color:var(--dim)}
#steps li.active{border-color:var(--accent);color:var(--text)}#steps li.done{border-color:var(--mobility);color:var(--text)}
#steps li.failed{border-color:var(--bad);color:var(--text)}
#steps b{display:block;font-weight:650}#steps span{font-size:26px;font-variant-numeric:tabular-nums}
#status{min-height:27px;margin:0 0 16px;color:var(--dim)}#status.draft{color:var(--skill)}#status.passed{color:var(--mobility)}
#status.failed{color:var(--bad)}
#out .summary{margin:0 0 18px;max-width:75ch}
.days{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}
.day{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
.day h2{font-size:20px;line-height:1.25;margin:0 0 14px}.day h2 small{display:block;color:var(--dim);font-size:16px;font-weight:500}
.ex{padding:10px 0;border-top:1px solid var(--line)}.ex b{font-weight:600;display:block}
.ex div{display:flex;justify-content:space-between;gap:12px;color:var(--dim);font-size:16px}
.tag{font-size:15px;font-weight:600}
footer{margin-top:32px;padding-top:14px;border-top:1px solid var(--line);color:var(--dim);font-size:15px}
@media(max-width:560px){h1{font-size:30px}#steps span{font-size:20px}#steps b{font-size:15px}}
</style>
<main>
<h1>Coach Program Generator</h1>
<p class=lead>Describe a problem in your own words. Get a starter week of training to edit.</p>
<label class=ask for=d>What does your team need help with?</label>
<textarea id=d rows=2 maxlength=500 placeholder="Type anything. For example: JV shortstops rush their throws to first"></textarea>
<div class=row><label for=n>Days per week</label><input id=n type=number min=1 max=7 value=3><button id=go>Build program</button></div>
<div class="row examples"><span>Or try an example:</span><button data-d="High school varsity starters lose velocity after the third inning" data-n=3>Velocity</button>
<button data-d="12u team, kids can't throw strikes" data-n=2>Youth strikes</button>
<button data-d="High school pitcher, elbow pain after his last outing" data-n=3>Elbow pain</button></div>
<ol id=steps hidden><li><b></b><span></span></li><li><b></b><span></span></li><li><b></b><span></span></li></ol>
<p id=status role=status></p>
<div id=out></div>
<footer>Qwen3.6 27B, served with vLLM on an L40S GPU on Modal. For a coach to review. Not medical advice.</footer>
</main>
<script>
const $=id=>document.getElementById(id), out=$('out'), status=$('status'), steps=[...$('steps').children];
for (const b of document.querySelectorAll('[data-d]')) b.onclick=()=>{$('d').value=b.dataset.d;$('n').value=b.dataset.n};
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text)e.textContent=text;return e};
const KINDS=['throwing','strength','mobility','skill','recovery'];
function show(p){
 const grid=el('div','days');
 (p.days||[]).forEach((day,i)=>{const card=el('section','day'),h=el('h2');
  h.append(el('small','','Day '+(i+1)),day.focus||'');card.append(h);
  (day.exercises||[]).filter(e=>e.name).forEach(e=>{const x=el('div','ex');x.append(el('b','',e.name));
   const row=el('div');row.append(el('span','',e.sets_reps));x.append(row);
   if(KINDS.includes(e.category)){const t=el('span','tag',e.category);t.style.color='var(--'+e.category+')';row.append(t)}
   card.append(x)});grid.append(card)});
 out.replaceChildren(...(p.summary?[el('p','summary',p.summary)]:[]),grid)}
$('go').onclick=async()=>{
 let at=0, since=Date.now(), done=false;
 const secs=()=>((Date.now()-since)/1000).toFixed(1)+'s';
 const say=(text,look='')=>{status.textContent=text;status.className=look};
 const step=(i,look,label,time)=>{steps[i].className=look;if(label)steps[i].firstChild.textContent=label;
  if(time!==undefined)steps[i].lastChild.textContent=time};
 const finish=(text,look)=>{done=true;clearInterval(tick);step(at,look==='passed'?'done':'failed');say(text,look)};
 $('steps').hidden=false;$('go').disabled=true;out.replaceChildren();say('');
 step(0,'active','GPU','0.0s');step(1,'','Writing','');step(2,'','Checks','');
 const tick=setInterval(()=>step(at,'active','',secs()),100);
 const on=e=>{
  if(e.type==='starting'){
   if(e.cold===true){step(0,'active','GPU cold start');say('No GPU is running. Starting one and restoring the model from its snapshot.')}
   if(e.cold===false)step(0,'active','GPU already on')}
  if(e.type==='writing'){
   if(at===0){step(0,'done','',secs());at=1;since=Date.now()}
   if(e.attempt>1){out.replaceChildren();step(1,'active','Rewriting')}
   say((e.attempt>1?'Failed a check, so it is rewriting. ':'')+(e.hold?'Hidden until it passes the safety checks.':'Draft, not checked yet.'),'draft')}
  if(e.type==='progress'&&e.day)step(1,'active','Writing day '+e.day);
  if(e.type==='draft')show(e.program);
  if(e.type==='error'){out.replaceChildren();finish('Something went wrong. Please try again.','failed')}
  if(e.type==='result'){
   if(at===0)step(0,'done');
   step(1,'done','Writing',e.seconds.toFixed(1)+'s');at=2;
   if(e.ok){show(e.program);step(2,'done','',e.attempts>1?'Passed on retry':'Passed');finish('Passed the checks. Ready for a coach to review.','passed')}
   else{out.replaceChildren();step(2,'failed','','Failed');finish('No program returned: '+e.problems.join('; '),'failed')}}};
 try{
  const r=await fetch('/program',{method:'POST',headers:{'content-type':'application/json'},
   body:JSON.stringify({description:$('d').value,days_per_week:+$('n').value})});
  if(!r.ok){finish('Check the inputs: 5 to 500 characters, 1 to 7 days.','failed');return}
  const reader=r.body.pipeThrough(new TextDecoderStream()).getReader();let buf='';
  for(;;){const {value,done:end}=await reader.read();if(end)break;
   buf+=value;const parts=buf.split('\n\n');buf=parts.pop();parts.filter(Boolean).forEach(x=>on(JSON.parse(x.slice(6))))}
  if(!done){out.replaceChildren();finish('The connection dropped. Please try again.','failed')}
 }catch(e){out.replaceChildren();finish('Request failed: '+e,'failed')}
 finally{clearInterval(tick);$('go').disabled=false}};
</script></html>"""
