# Krishi Sakhi phone agent: from web page to real phone number

**Goal:** a farmer with any keypad phone calls a number, speaks Telugu or Hindi, and gets a helpful, safe answer.

**Status, 24 December 2026:** version 1 works with the real Sarvam AI. The phone connection is built and passed a simulated call; no real phone call has been made. **To make the first real call, follow [CALL_AGENT_PHONE.md](CALL_AGENT_PHONE.md).** It covers a free web call link, an Exotel number that farmers can dial, a free Twilio trial and the paid Sarvam Voice Agents. Either one replaces the Exotel, Asterisk and Pipecat route in sections 1 to 4. Those sections stay as the backup.

## 1. What stays and what changes

The agent, tools, safety checks and keys stay the same. A phone line adds:

| Part | Version 1 | Phone version |
|---|---|---|
| How the call arrives | Web page | Exotel number, or Asterisk for free testing |
| Live audio and interruptions | The page waits for silence | **Pipecat** (open source). It lists support for Sarvam speech |
| Speech to text | Whole recording at once | Sarvam live streaming, at 8 kHz phone quality |
| Voice | edge-tts | Sarvam, which supports 8 kHz |
| Who is calling | App login | Phone number, stored encrypted |

LangGraph is still not needed. Consider it only if the agent grows to many tools or several agents working together.

## 2. The phone call

1. Choose the language: 1 for Telugu, 2 for Hindi.
2. A notice in that language says it is a computer and that an outside company processes the voice.
3. Conversation, as in version 1. The farmer can interrupt at any time.
4. `*` repeats, `#` changes language, `0` gives the Kisan Call Centre number.
5. After 8 seconds of silence: "Are you still there?", then a polite goodbye.

If our whole service is down, Exotel should play a recorded apology with 1800-180-1551. Test all keys on a real keypad phone.

## 3. Phone line

| Option | Good | Limits | Use |
|---|---|---|---|
| **Asterisk + softphone app** | Free, no approval, unlimited tests | Not a public number | All development and demo backup |
| **Exotel trial** | Real Indian number, incoming calls, recording, all call-flow steps | 7 days by default; SMS and outgoing calls to 10 verified numbers; live AI audio needs ID checks and approval by email | **The real keypad-phone demo** |
| **Vobiz trial** | ₹25 credit, no card needed | Built and passed a simulated call. Refused our first real call until the account holder completes an identity check; it cannot receive calls | **Try first for the demo** |
| **Twilio trial** | 30 days, no card needed | Its pricing page says it has no Indian voice numbers, so callers would dial abroad | Not recommended |

**Before opening the Exotel account,** email them to ask: Is live audio (Voicebot applet) allowed on the trial? Can students complete the ID checks? Can the trial be extended for a hackathon? The 7 days start at activation, so activate only when step 2 below is finished.

If Exotel refuses, the demo uses Asterisk with a softphone. The agent is the same; only the phone line changes.

## 4. Build order

| Step | Result | You provide |
|---|---|---|
| 1. Finish version 1 | Its checklist is complete | Expert, Telugu and Hindi speakers |
| 2. Live audio | Same agent through Pipecat and Asterisk, with interruptions | A phone with a softphone app |
| 3. Real number | Keypad phone demo through Exotel, team callers only | Exotel account and ID checks |
| 4. Small pilot | 10 to 20 farmers | Farmers who agree to take part, and everything in section 5 ready |

## 5. Before real farmers call

A demo can run without these. A farmer pilot cannot.

| Need | Rule |
|---|---|
| Hosting | An always-on server, not the Mac and a free tunnel |
| Alerts | Sent to a named person who has agreed to respond during pilot hours. **Name: to be decided** |
| Pilot hours | Outside them, callers hear a recording with 1800-180-1551 |
| Wrong answer found | Add a check or a test for it at once, call back affected farmers who agreed to be contacted, then find the cause |
| Releases | Test on a separate copy first; keep the last working version ready to restore |
| Backups | Daily database backup, with one restore tested before the pilot |
| Answer checks | The expert reviews every pilot call that the farmer agreed to share |
| Voice | A supported voice service, such as Sarvam, in place of edge-tts |
| Memory of calls | Shared storage such as Redis. Today, one server process holds all calls |
| Human help (key 0) | Speaks 1800-180-1551. Transfer or callback only if a real person is assigned |
| Privacy | Sarvam retention and training turned off, and legal advice on handling calls |

## 6. If Sarvam does not hear farmers well enough
A study of 10,934 real farmer recordings gives the best evidence available. Lower is better:

| Model | Hindi word errors | Telugu word errors |
|---|---|---|
| Google (paid) | 16.2% | 33.2% |
| **Vaani (open)** | **16.6%** | **38.7%** |
| Sarvam (paid) | 28.7% | 46.5% |
| AI4Bharat (open) | 59.8% | not tested |

- Vaani is open source and was the best open model for both languages. It also beat the Sarvam version tested.
- Sarvam's current model, Saaras v4, may be newer than the one in this study, so these numbers may not describe it. **Our own recordings decide.**
- These were app recordings, not phone calls.
- Vaani needs a rented server, not the 8 GB laptop.

## 7. Pesticide advice later

The agent does not name pesticides or doses now. To add that safely:

1. Extract crop, pest, product and dose from the government's approved-use lists. PDFs dated 30.09.2026 are in `ragsource/`; an expert must confirm they are current.
2. Get the current banned and restricted list from ppqs.gov.in.
3. Have an expert check the extracted table line by line.
4. Let code read the dose from that table. The AI never supplies it.

**Do not use `kcc_rag.db` for answers.** It has 39,475 old answers, many of them chemical doses with misspelt names, and 144 mention endosulfan, which is banned. It has no state, year or source. It is useful only to learn what farmers ask.

## 8. What this plan cannot promise for free

- **Always-on service:** needs a rented server.
- **Many calls at once:** needs a paid phone plan and load tests.
- **A permanent number:** needs a paid account and ID checks.
- **AI and speech after the ₹100 credit:** needs payment.

## Sources

[Farmer speech study](https://arxiv.org/html/2602.03868v2) · [Vaani Telugu](https://huggingface.co/ARTPARK-IISc/whisper-medium-vaani-telugu) · [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) · [Pipecat with Sarvam](https://docs.pipecat.ai/api-reference/server/services/stt/sarvam) · [Pipecat with Asterisk](https://docs.pipecat.ai/api-reference/server/services/serializers/asterisk) · [Exotel trial](https://developer.exotel.com/docs/getting-started/trial-account) · [Exotel streaming setup](https://support.exotel.com/support/solutions/articles/3000132268-quick-guide-to-get-started-with-exotel-streaming-services) · [Exotel limits](https://docs.exotel.com/exotel-agentstream/advanced) · [Twilio trial](https://www.twilio.com/docs/usage/trials) · [Twilio India](https://www.twilio.com/en-us/sip-trunking/pricing/in) · [KrishakBandhu, reference only](https://devfolio.co/projects/krishakbandhu-9f4f)
