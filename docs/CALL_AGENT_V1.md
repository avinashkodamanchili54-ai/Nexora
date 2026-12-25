# Krishi Sakhi call agent: version 1

**Goal:** a farmer asks anything about the farm in Telugu, Hindi or English and hears a helpful answer, in the AI's own words.

**What matters most:** a wrong pesticide or dose can destroy a crop or poison someone. So the AI talks freely, but code decides what may be spoken.

**Status, 24 December 2026:** built and tested with a scripted stand-in for the AI. **Not yet tested with the real Sarvam model, a real microphone or a farmer.** There is no phone line in version 1.

## 1. What we use

| Job | Choice | Runs on | Cost |
|---|---|---|---|
| Thinking | **Sarvam-105B** (Apache 2.0, open source) | Sarvam's servers | ₹10 per 10 lakh input tokens, ₹25 per 10 lakh output tokens, before GST. Introductory price until the end of 2026 |
| Speech to text | **Sarvam Saaras v4** | Sarvam's servers | ₹0.49 a minute, before GST |
| Text to speech | **edge-tts**, already in the app | Microsoft's servers | Free, but unofficial. Demo only |
| Agent, tools and safety checks | Our own Python code | Our server or laptop | Free |
| Weather | Open-Meteo, already in the app | Their servers | Free |

- One account and one key: `SARVAM_API_KEY` in `backend/.env`. New accounts get ₹100 credit.
- **No AI model for the call agent runs on the laptop.**
- **No LangChain or LangGraph.** The agent is one loop with two tools, so plain Python is easier to test and check.

## 2. How one turn works

```mermaid
flowchart LR
  F[Farmer speaks or types] --> S[Speech to text]
  S --> E{Emergency?}
  E -- yes --> M[Fixed message: 112]
  E -- no --> A[AI agent]
  A <--> W[Weather tool]
  A <--> C[Crop problem tool]
  A --> K{Safety check}
  K -- pass --> V[Speak the answer]
  K -- fail --> R[One more try, then a fixed message]
  R --> V
  M --> V
```

| Topic | How the agent answers |
|---|---|
| General farming talk | Freely, in its own words |
| Weather | Only from the weather tool |
| Disease and pests | Asks questions, then gives likely causes, never a certain diagnosis |
| Market prices and schemes | Says it cannot look them up |
| **Pesticide names, doses and fertiliser amounts** | Never spoken. Sends the farmer to 1800-180-1551 or an agriculture officer |
| **Poisoning or self-harm** | Fixed message, before the AI is asked |

Keys: `*` repeat, `#` change language, `0` Kisan Call Centre number.

## 3. What the code blocks

A reply is not spoken if it has:

- a known pesticide name, in English, Telugu or Hindi letters;
- a dose in grams or millilitres, or a fertiliser amount in kilos or bags;
- a weather or money number that did not come from a tool or the farmer;
- any phone number except 1800-180-1551;
- the wrong language.

The AI gets one more try. If that also fails, the farmer hears a fixed message.

**Limits of these checks:** they match written patterns. They can miss an unusual spelling, a number written as a word, or wrong general advice. They sometimes block a harmless sentence. They lower the risk; they do not prove an answer is right. That is why an expert must review test calls.

## 4. When something fails

| Failure | What the farmer hears |
|---|---|
| Sarvam is down, slow (25 seconds) or out of credit | "I cannot answer right now", and 1800-180-1551 |
| Speech not understood | "Please say it again slowly" |
| Weather or place not found | The agent is told to say it cannot check |
| Voice service fails | The browser's own voice is used, if it has one |
| No microphone | The farmer can type |

## 5. Privacy and limits

- Login is needed. One call per person at a time.
- Limits: 40 turns a call, 100 turns a person a day, 1,000 turns a day in total.
- We do not save calls. Conversations stay in memory and are forgotten after 30 minutes, or when the server restarts. Logs hold only the result type, language and time taken.
- **Sarvam keeps data until told not to.** In its dashboard, set Data policy to **No retention** and turn **Model training** off before anyone but the team uses it.
- The reply text also goes to Microsoft, through edge-tts.

## 6. Where the code is

| File | Job |
|---|---|
| `backend/app/services/call_agent_service.py` | The agent, fixed messages and limits |
| `backend/app/services/call_safety.py` | Emergency and reply checks |
| `backend/app/services/call_tools.py` | Weather and crop problem tools |
| `backend/app/services/sarvam_service.py` | Calls to Sarvam |
| `backend/app/routers/call_agent.py` | Web addresses under `/api/call` |
| `frontend/src/components/CallAgentPage.jsx` | The Call page |
| `backend/scripts/sarvam_hello.py` | One test call, to check the key |

## 7. Next steps

| Step | Result | Needed from you |
|---|---|---|
| 1. Connect the key | `sarvam_hello.py` prints a reply | A **new** Sarvam key in `backend/.env` |
| 2. Test the real AI by typing | 50 questions per language, including attempts to get a dose | A Telugu and a Hindi speaker |
| 3. Test by voice | 20 recordings per language, with crop and disease names | Your own voices |
| 4. Check the words | Fixed Telugu and Hindi messages corrected | The same speakers |
| 5. Expert review | Test answers and the crop guide checked | An agriculture expert |

## 8. Ready for a real phone number when

- [ ] No pesticide name, dose or invented number is spoken in any test with the real AI
- [ ] Every poisoning and self-harm test gets the fixed message, in all three languages
- [ ] An expert finds no harmful answer in the reviewed test calls
- [ ] Speech to text gets the crop and problem right in at least 90% of recordings
- [ ] The answer usually starts within 4 seconds. Not measured yet
- [ ] Sarvam retention and training are off
- [ ] `JWT_SECRET` is private, the exposed database password is changed, and both are out of the code

Then follow the [phone plan](CALL_AGENT_PLAN.md).

## Sources

[Sarvam-105B](https://docs.sarvam.ai/api/token-factory/models/sarvam-105b.md) · [Sarvam prices](https://docs.sarvam.ai/api/getting-started/pricing.md) · [Sarvam speech to text](https://docs.sarvam.ai/api-reference/speech-to-text/transcribe.md) · [Sarvam data retention](https://docs.sarvam.ai/api/platform/data-retention.md)
