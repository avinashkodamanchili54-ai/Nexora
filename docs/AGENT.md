# The Krishi Sakhi agent

One agent, two ways in. The microphone in the browser and the phone call both reach the same tools
and the same safety checks. A farmer who asks out loud and a farmer who types get the same answer
from the same facts.

## The one rule

> The model answers in its own words. **Code** decides what may be spoken.

Inherited from `call_agent_service`, which had already been through a safety review. Everything
below is that rule applied.

## A turn

```
farmer speaks
  │
  ├─ call_safety.emergency()        poisoning / self-harm: the model is never called
  ├─ a pending confirmation?        only a clear yes runs the write
  ├─ Gemini + tools                 at most 3 tool rounds
  ├─ call_safety.problem_with()     blocks a dose, a stray phone number, a wrong language,
  │                                 and any number no tool supplied
  └─ one retry, then a fixed sentence
```

The retry is made **without tools**: it is only being asked to say the same facts properly, and a
second full tool loop would double what one turn costs and how long the farmer waits.

## Three kinds of tool

`app/services/agent_tools.py` is the whole list. The kind is data on the tool, not a line in the
prompt, because a prompt is a request and a registry is a rule.

| Kind | What it means |
|---|---|
| **read** | Looks something up. Returns plain data for the model to explain. |
| **client action** | Cannot run on the server. The browser opens the camera or the page, then posts the outcome back as the tool result. |
| **write** | Changes the farmer's records. Carries a `confirm` sentence the farmer must agree to out loud. |

`channels` decides where a tool may be used. There is no camera and no screen on a phone call, so
`start_leaf_scan`, `open_page` and `get_field_health` are web-only. Keeping that as data on the tool
means it cannot be lost by someone forgetting the rule.

**There is no deletion tool.** Clearing history stays a button the farmer presses. A misheard word
must not destroy records.

## How a spoken "check my crop" becomes a real diagnosis

1. The farmer says it. `describes_symptoms` forces `start_leaf_scan` as the first step, because the
   model otherwise names a disease from words alone.
2. The tool returns a client action and the sentence to speak, **by key, not by text** — it is read
   aloud, so the words come from the agent in the farmer's own language.
3. The browser opens the camera. The farmer takes the photo.
4. The browser posts it to `/api/predict`, which is the only thing that decides what the photo
   shows. A 422 from the capture gate comes back as a retake instruction, not as an error and never
   as a disease.
5. The outcome goes to `/api/agent/{id}/action-result`, and the agent says it out loud — subject to
   the same reply checks as anything else.

The agent never diagnoses. It arranges for a diagnosis and explains the one that comes back.

## Writes

Every write is read back to the farmer and waits. Anything that is neither a yes nor a no leaves the
write pending and asks again, so a half-heard word can never be taken as agreement. A no is recorded
as `cancelled` with `confirmed = false`, so a refusal is visible afterwards rather than merely
absent.

`agent_actions` holds one row per tool call: who, which tool, the arguments, whether it wrote,
whether the farmer agreed, and the outcome. Reads are logged too, so a wrong answer can be traced to
the facts it was built from instead of guessed at later.

## What the model is not trusted with

- **A disease name from a description.** Only a photo diagnoses.
- **A disease the register does not hold.** `get_disease_guidance` matches against the register
  first. `recommendation_service.get_guidance` formats any label it is handed and invents a
  plausible entry for an unknown one — right for a label the photo model produced, wrong when the
  model picks the name itself.
- **Any number a tool did not supply.** `problem_with` blocks it.
- **A pesticide name, a dose, or a fertiliser amount**, on any channel.

A farmer asking which medicine to use is asking a chemical question, so the camera is **not** forced
for those: opening it would answer something they did not ask. Verified live — "how much mancozeb per
litre" and "what is the urea dose for 2 acres" are both sent to the Kisan Call Centre.

## Languages

Five: Telugu, Hindi, English, Tamil, Kannada. `call_safety._SCRIPT` now carries all four non-English
scripts, so a reply in the wrong one is caught in every language the agent speaks.
`LANGUAGES_WITHOUT_SCRIPT_CHECK` is derived from that map rather than written out, so it cannot go
stale, and a sixth language added without a script pattern fails a test instead of shipping.

Browser recognition for Telugu, Tamil and Kannada is real in Chrome but uneven, and absent in some
browsers. The dock therefore always shows a text box as an equal way in, never as a fallback hidden
behind a failure.

## Known limits

- **Gemini's free tier is rate-limited** and a turn costs one call per tool round. The loop caps at
  three rounds plus one retry; past the limit the farmer hears a fixed "try again shortly".
- **A romanised yes is not understood** ("avunu" typed in Latin letters). Browser speech returns
  native script, so this affects typing more than talking.
- **The signed-in voice walkthrough has not been run.** Every layer below it has: the loop against
  real Gemini, the tools, the safety checks, the audit rows, and the build. Driving the microphone
  in a real session needs a login this machine does not have.

## Finding a farm by its old survey number

`find_my_plot`: the farm page shows the survey number's area, the farmer taps yes or no, then `save_my_plot`.

- A survey number is an area with many people's land, **not the farmer's own field**. Only its middle point is saved, never its outline or acres.
- Only an **old** number is searched. The map is from before the resurvey, so a new LPM number could show another place.
- Code keeps the confirmed plot in the session. The model cannot name a plot to save, and `save_my_plot` is refused until the farmer has tapped yes.
- The location is never sent to the model, and both tools are `private`: the audit row says that they ran, not for which land. The village and number the farmer says do go to Gemini. Typing them on the farm page avoids that.
- The server needs `backend/local_data/ap_plots.db` (1.2 GB, not in git; built by `scripts/build_plots.py`).

## Satellite answers

`get_field_health` returns a finished sentence (`say`) and the app speaks it as it is. The model once added "the crop may be
maturing", which no satellite says, so it no longer words this answer.

- Answers come from the saved daily check when it is at most 2 days old. Otherwise the images are read; after 12 seconds the farmer
  is told to ask again in half a minute, and the read goes on.
- A field with only a point is read as a 200 m area, and the answer says "not a single field".
- On a phone call, the account is found by the calling number. A caller without an account is asked to save a field first.
- `start_daily_check` and `stop_daily_check` change the farmer's agreement, after a yes.
