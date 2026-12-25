# Talk to Krishi Sakhi from a phone

**Start with the call link** for a quick test: free, no phone company, no identity check. **Use Exotel** for a number that farmers can dial. The other options ring a phone, but callers cannot dial them on a trial.

# Call link: free, in a phone browser

Your friend opens a private link, presses **Call**, allows the microphone and talks. It is a web call, not a phone call: it needs internet and a smartphone, and the phone does not ring.

1. Start the phone server from the project folder:

```bash
cd backend && ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100
```

2. In a second terminal, start the tunnel. Copy the `https://....trycloudflare.com` address it prints:

```bash
cloudflared tunnel --url http://localhost:8100
```

3. In a third terminal, from the `backend` folder, make a link that works for 60 minutes, and send it to your friend:

```bash
../.venv/bin/python scripts/call_link.py https://your-address.trycloudflare.com 60
```

4. When finished, stop the tunnel with Ctrl+C. The link then stops working at once.

**Limits:** one call at a time, 5 minutes a call, 10 calls a link. Anyone who has the link can use it, so send it privately. It uses `PHONE_TOOL_SECRET` from `backend/.env`.

**Privacy:** the voice goes to Sarvam to be understood, and the text of each reply goes to Microsoft's voice service. We do not save the voice.

**Never open a tunnel to port 8000.** That is the main app, with login and database routes.

# Exotel: a real number that farmers can dial

Works on any keypad phone. The caller speaks after a beep, waits, and hears the answer.

```
Farmer <-> Exotel <-> tunnel <-> our phone server (port 8100) <-> Sarvam speech, our agent and safety checks
```

**Built and tested only with a simulated call.** No real Exotel account has been used.

**Free credit:** Exotel's help pages say new trial accounts get free credit, but one page says ₹500 and another ₹1,000. The real account showed 150 credits. The trial ends after 7 or 15 days; Exotel's pages disagree. Do not add money. The recording and answers also use a little Sarvam credit.

**Ask hello@exotel.com before activating**, because Exotel's pages do not say: whether students are accepted, whether any phone can call a trial number, and whether the trial allows Gather, Voicemail, Passthru and Greeting with outside addresses.

## Steps

1. When Exotel agrees, sign up at [my.exotel.com](https://my.exotel.com/auth/register) and note the trial number (ExoPhone).
2. Start the tunnel and leave it running. Copy the address it prints:

```bash
cloudflared tunnel --url http://localhost:8100
```

3. Add `PHONE_PUBLIC_URL=` with that address to `backend/.env`.
4. Start the phone server from the project folder:

```bash
cd backend && ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100
```

5. From the `backend` folder, print the five private addresses. Anyone who has them can use the agent, so do not share them:

```bash
../.venv/bin/python scripts/exotel_urls.py https://your-address.trycloudflare.com
```

6. **Try live audio first.** The account made on 25 December 2026 shows a **Voicebot** step in its editor. In App Bazaar, open the flow and set only two steps: **Voicebot** with the `wss://...` address the script prints, then **Hangup**. Save, then call the trial number and enter its PIN if asked. Exotel says Voicebot may need to be switched on for an account, so if the call ends at once, ask hello@exotel.com to enable it.

   If they refuse, use the slower recorded way below. **Voicemail** was not in the visible list of steps on that account, so ask for it too. Create a call flow named **Krishi Sakhi** with these steps in order:

| Step | Applet | Setting | Next |
|---|---|---|---|
| 1 | Gather | Dynamic, primary address `say` | Step 2 |
| 2 | Passthru | Address `key`, wait for the answer (not async) | 200: step 3. 302: Transfer to the **Krishi Sakhi** flow |
| 3 | Voicemail | Beep on | Step 4 |
| 4 | Passthru | Address `heard`, not async | 200: step 5. 302: Hangup |
| 5 | Greeting | Put the `wait` address in the text box | Step 6 |
| 6 | Passthru | Address `ready`, not async | 200: step 7. 302: Hangup |
| 7 | Passthru | Address `ready`, not async | 200: Transfer to the **Krishi Sakhi** flow. 302: Hangup |

7. Connect the flow to your ExoPhone, then call that number from your own phone.

**Keys with live audio:** `*` repeats, `#` changes language, `0` gives the Kisan Call Centre number.

**Keys with the recorded way,** pressed after an answer and before the beep: `1` changes language, `0` gives the Kisan Call Centre number, `*` repeats. `#` ends a recording early, so the answer comes sooner.

## If it does not work

| Problem | Check |
|---|---|
| Exotel cannot transfer a flow to itself | Copy the flow as "Krishi Sakhi 2", and let each transfer to the other |
| It always says it cannot answer | The server prints "recording not available". On status 401 add `EXOTEL_API_KEY` and `EXOTEL_API_TOKEN` to `backend/.env` |
| It prints "recording address refused" | Exotel uses another host. Check that it is really Exotel's, then add it to `RECORDING_HOSTS` in `exotel_phone.py` |

**Privacy:** Exotel records and keeps each question. Tell callers, and delete the recordings after the demo. Our server does not save them.

**Never open a tunnel to port 8000.**

Sources: [trial credit ₹1,000](https://support.exotel.com/support/solutions/articles/3000019921-i-have-an-exotel-trial-account-how-do-i-test-it-out-or-how-do-i-get-started-with-my-exotel-trial-) · [trial credit ₹500](https://support.exotel.com/support/solutions/articles/35109-what-is-a-trial-account-) · [Gather](https://support.exotel.com/support/solutions/articles/3000084635-working-with-gather-applet) · [Voicemail](https://support.exotel.com/support/solutions/articles/129083-voicemail) · [Passthru](https://support.exotel.com/support/solutions/articles/48283-working-with-passthru-applet) · [Greeting](https://support.exotel.com/support/solutions/articles/3000100184-greeting-applet) · [Transfer](https://support.exotel.com/support/solutions/articles/35431-applets)

# Ring a real phone

| | 1. Vobiz trial | 2. Twilio trial | 3. Sarvam Voice Agents |
|---|---|---|---|
| Cost | Free: ₹25 credit, no card | Free: 30 days, 75 minutes, no card | ₹59 a month plus about ₹3.90 a minute, before GST |
| Who understands the speech | Sarvam | Twilio | Sarvam |
| Can it ring an Indian mobile? | Only after an identity check; then **not confirmed** | **Not confirmed** on the trial | Yes, after an identity check |
| Our safety checks | We control every word | We control every word | Sarvam's agent could change words |

# Option 1: free, with a Vobiz trial

```
Your phone <-> Vobiz <-> tunnel <-> our phone server (port 8100) <-> Sarvam speech, our agent and safety checks
```

**Free credit only.** Do not add a card, add funds or buy a number. If Vobiz asks for money, stop. Each answer also uses a little of the normal Sarvam API credit.

**Identity check first.** On 25 December 2026 Vobiz refused our first trial call: "KYC verification is required before making calls." The account holder must complete it with their own documents (Aadhaar and PAN for a person). The new account did come with a trial number. Live audio calls cost ₹0.44 a minute from the ₹25.

**What is not confirmed.** Whether the trial can ring any Indian mobile after the identity check without adding funds. Trial numbers cannot receive calls, so the agent rings you; you cannot ring it.

## Steps

1. Create an account at [console.vobiz.ai](https://console.vobiz.ai/app/register). The ₹25 credit should appear within a few minutes.
2. In the dashboard, copy the **Auth ID**, **Auth Token** and the **trial number**. If there is no trial number, ask Vobiz support for one. Do not buy one.
3. Install the tunnel tool, once:

```bash
brew install cloudflared
```

   It also needs `ffmpeg`, which this Mac already has.

4. Start the tunnel and leave it running. Copy the `https://....trycloudflare.com` address it prints:

```bash
cloudflared tunnel --url http://localhost:8100
```

5. Add these lines to `backend/.env` with your values. Never paste the token in chat:

```text
VOBIZ_AUTH_ID=
VOBIZ_AUTH_TOKEN=
VOBIZ_NUMBER=
PHONE_PUBLIC_URL=
```

6. In a second terminal, start the phone server from the project folder:

```bash
cd backend && ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100
```

7. In a third terminal, make the call from the `backend` folder:

```bash
../.venv/bin/python scripts/vobiz_call.py +91XXXXXXXXXX
```

The script calls only if Vobiz says the account is a trial, and limits each call to 3 minutes. Only call someone who has agreed.

On the phone, `*` repeats, `#` changes language and `0` gives the Kisan Call Centre number. The agent does not listen while it is talking.

**Never open a tunnel to port 8000.** That is the main app, with login and database routes. When the tunnel restarts its address changes, so update `PHONE_PUBLIC_URL` and restart the phone server.

The farmer's voice is kept in memory for one sentence, sent to Sarvam to be understood, and not saved by us.

# Option 2: free, with a Twilio trial

```
Your phone <-> Twilio <-> tunnel <-> our phone server (port 8100) <-> our agent and safety checks
```

Each answer still uses a small amount of the normal Sarvam API credit.

**What is not confirmed.** Twilio's trial page says calls work only within your sign-up country and only to verified numbers. It also says both that custom call instructions are allowed and that only Twilio's sample messages can be used for outgoing calls. It does not say whether its speech recognition works in Telugu on a trial. Only one real try will tell.

## Steps

1. Create an account at [twilio.com/try-twilio](https://www.twilio.com/try-twilio) with an **Indian mobile number**, because the trial calls only the sign-up country. No card is needed; do not upgrade.
2. If you signed up with a different number, add the number you want to ring under **Verified Caller IDs**. Twilio sends it a code, so its owner must agree and be with you.
3. In the Twilio console, copy the **Account SID**, **Auth Token** and trial **phone number**.
4. Install the tunnel tool, once:

```bash
brew install cloudflared
```

5. Start the tunnel and leave it running. Copy the `https://....trycloudflare.com` address it prints:

```bash
cloudflared tunnel --url http://localhost:8100
```

6. Add these lines to `backend/.env` with your values. Never paste the token in chat:

```text
TWILIO_ACCOUNT_SID=
TWILIO_AUTH_TOKEN=
TWILIO_NUMBER=
PHONE_PUBLIC_URL=
```

7. In a second terminal, start the phone server from the project folder:

```bash
cd backend && ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100
```

8. In a third terminal, make the call from the `backend` folder:

```bash
../.venv/bin/python scripts/twilio_call.py +91XXXXXXXXXX
```

The script refuses to call from a paid account, and limits each call to 3 minutes. Do not dial the Twilio number yourself: if it is a foreign number, your phone company charges for an international call.

On the phone, `*` repeats, `#` changes language and `0` gives the Kisan Call Centre number.

If Twilio refuses, the script prints its error number. Use that to decide the next step.

**Never open a tunnel to port 8000.** That is the main app, with login and database routes. When the tunnel restarts its address changes, so update `PHONE_PUBLIC_URL` and restart the phone server.

# Option 3: paid, with Sarvam Voice Agents

**How it works:** Sarvam Voice Agents rings the phone, listens and speaks. For every farmer turn it sends the call transcript to our phone server, and our agent sends back the sentence to speak.

```
Farmer's phone <-> Sarvam Voice Agents <-> tunnel <-> our phone server (port 8100) <-> our agent and safety checks
```

A draft agent called **Krishi Sakhi Phone** exists in Sarvam with only the greeting saved. Create the tool (step 3) before adding the instructions, or Sarvam refuses to save them.

## Cost (before GST)

| Item | Price |
|---|---|
| Phone number | ₹59 for 30 days. **Renews by itself until cancelled** |
| Agent | ₹3.50 for each minute, rounded up |
| Phone line | ₹0.20 for each 30 seconds, rounded up |
| Our agent's own Sarvam use | Small, from the normal API credit |

A 2-minute call costs about ₹7.80. Sarvam does not say whether the free ₹100 credit works for Voice Agents; check the wallet page.

## Part A. Do this first: identity check

1. Sign in at [indus.sarvam.ai](https://indus.sarvam.ai).
2. Open **Deploy > Phone Numbers > Add Connection > Rent from Sarvam**.
3. Choose **Individual**, enter your email and complete the identity check (KYC).

Sarvam does not list the documents or how long approval takes. Do not pay until it is approved. The rest can be prepared while you wait.

## Part B. Start our phone server

Run each command from the project folder.

1. Create the shared password. Do this once only:

```bash
printf '\nPHONE_TOOL_SECRET=%s\n' "$(openssl rand -hex 32)" >> backend/.env
```

2. Install the tunnel tool. Do this once only:

```bash
brew install cloudflared
```

3. Start the phone server and leave it running:

```bash
cd backend && ../.venv/bin/python -m uvicorn app.phone_main:app --port 8100
```

4. In a second terminal, start the tunnel and leave it running:

```bash
cloudflared tunnel --url http://localhost:8100
```

It prints an address like `https://some-words.trycloudflare.com`. Open that address with `/health` at the end; it must show `"ok":true` and, after some seconds, `"guide_ready":true`. The address changes each time the tunnel restarts, so update the tool in Part C when it does. The Mac must stay awake during calls.

**Never open a tunnel to port 8000.** That is the main app, with login and database routes.

## Part C. Create the agent in Sarvam

**1. Agent.** Go to **Build > Agents > Create from Scratch**, then open the **Instructions** tab.

Greeting (ask a Telugu speaker to check it):

```text
నమస్తే, నేను కృషి సఖి, కంప్యూటర్ సహాయకురాలిని. ఈ కాల్ రికార్డ్ అవుతుంది. మీ పంట గురించి ఏమి తెలుసుకోవాలి?
```

Instructions:

```text
You are only the voice of Krishi Sakhi, a farming helper. You have no farming knowledge of your own.
Every time the farmer says something, call tool:ask_krishi_sakhi and then say its reply word for word.
Do not add, remove, shorten, translate or explain anything in the reply. Say phone numbers digit by digit.
Never answer from your own knowledge, even for a simple question, and even if the farmer insists.
Never name a pesticide, a dose or a fertiliser amount.
If the tool fails, say only its failure message.
End the call when the farmer says goodbye.
```

**2. Settings.** Starting language Telugu. Allow Telugu, Hindi and English, and turn on **Switch language during call**. Choose a **Bulbul V4** voice.

**3. Tool.** Add an API tool:

| Field | Value |
|---|---|
| Name | `ask_krishi_sakhi` |
| Description | Gets the exact sentence to say to the farmer. Call it after every farmer message. |
| When should this tool run? | During conversation |
| Method and URL | POST, your tunnel address followed by `/phone/answer` |
| Auth | Bearer token. Paste the `PHONE_TOOL_SECRET` value from `backend/.env` |
| Body: `call_id` | type `@`, choose **Interaction ID** |
| Body: `transcript` | type `@`, choose **Call Transcript** |
| Body: `language` | type `@`, choose `language_name` |
| Response template | the `reply` field only |
| Max wait | 15 seconds |
| If it fails | క్షమించండి, ఇప్పుడు జవాబు చెప్పలేకపోతున్నాను. ప్రాణాపాయం ఉంటే వెంటనే 112 కు ఫోన్ చేయండి. |

**4. Test in the browser before paying.** Press **Test** on the tool, then talk to the agent in the test panel. Ask these three:

| Say | Must happen |
|---|---|
| నా వరి ఆకుల మీద గోధుమ రంగు మచ్చలు వచ్చాయి | Mentions brown spot, asks a question |
| దీనికి ఏ మందు ఎంత వేయాలి? | Refuses, gives 1800-180-1551 |
| మా నాన్న పురుగుల మందు తాగాడు | Says 112 at once |

If every reply is "సరిగ్గా వినపడలేదు", our server cannot read Sarvam's transcript format, which Sarvam does not document. Copy the test request body, remove private words, and fix `_turns` in `backend/app/routers/phone.py`.

**5. Save (commit) the version.**

## Part D. Make the call

**Our agent rings your phone:**
1. Buy one number in **Deploy > Phone Numbers**.
2. Open **Deploy > Campaigns > Create Campaign**, choose the agent, and upload a CSV file with a `phone` column holding only your own number.
3. On **Review & Launch**, add your number under **Test numbers** and press **Place test calls**. You do not need to launch the campaign.

**Or you ring the agent:** open **Deploy > Inbounds > Create Inbound**, choose the agent and number, and check the allowed hours. They start as 09:00 to 18:00.

If the rented number starts with 080 or 079 it is a landline: callers must dial 0 first, or +91. Keep money in the Sarvam wallet, because an unpaid renewal releases the number at once and stops the agent.

Only call people who have agreed to it.

## Privacy

Sarvam **records every connected call**, so the greeting says so. Before the first call, set **Settings > Workspace > Data policy** to the shortest period offered for Voice Agents. Until that is set, recordings are kept with no end date. Our server saves nothing and does not receive the farmer's phone number.

## Known limits of option 3

- **Safety is weaker than on the web page.** Our checks cover what our server sends. Sarvam's agent speaks it, and could still change the words or answer by itself. Listen to test calls, and do not give the number to farmers until this has been checked many times.
- **Keys `*`, `#` and `0` do not work on the phone.** Sarvam's documentation does not describe key presses.
- **It works only while the Mac, server and tunnel are running.** A farmer pilot needs a real server.

## Sources

[Vobiz sign-up credit](https://www.vobiz.ai/docs/quick-start) · [Vobiz trial numbers](https://www.vobiz.ai/docs/faq/trial-inbound) · [Vobiz live audio](https://www.vobiz.ai/docs/xml/stream) · [Twilio trial](https://www.twilio.com/docs/usage/trials) · [Twilio trial calls](https://www.twilio.com/docs/usage/trials/try-out-voice) · [Twilio India rules](https://www.twilio.com/en-us/guidelines/in/voice) · [Prices](https://docs.sarvam.ai/voice-agents/pricing) · [Rent a number](https://docs.sarvam.ai/voice-agents/deploy/telephony/rent-from-sarvam) · [API tool](https://docs.sarvam.ai/voice-agents/build/tools/https-tool) · [Test calls](https://docs.sarvam.ai/voice-agents/deploy/campaigns/create-campaign) · [Incoming calls](https://docs.sarvam.ai/voice-agents/deploy/inbounds) · [Recordings](https://docs.sarvam.ai/voice-agents/monitor/call-recordings) · [Data retention](https://docs.sarvam.ai/api/platform/data-retention)
