# Voice control plan for Krishi Sakhi (web app)

Status, 25 December 2026: **steps 2 and 3 are built** and tested on a Mac with a simulated microphone, camera and voice.
Step 1 (a real Android phone) has not been done, so voice is not yet proven with a real farmer's speech. Steps 4 and 6 are not
started. From step 5, only the login on `/api/voice/stt` is done. Tests: `frontend/tests/commands.test.js` (run `npm test`) and
`backend/tests/test_voice_control.py`.

**Goal:** a farmer taps once to start voice mode. After that they can do every farming task in the app by speaking
Telugu, Hindi, Tamil, Kannada or English. Taps and typing keep working.

## 1. What we checked

| Question | Answer | Where it comes from |
|---|---|---|
| Can a live camera open inside the page without a tap? | Yes by the web standard: it asks for permission and a page that is in view, not a fresh tap. To be proven on a real phone in step 1. | W3C Media Capture |
| Can the phone's file chooser (upload) open from voice alone? | **No.** Browsers open it only within a few seconds of a tap or key press. | MDN `showPicker`, HTML standard |
| Is camera permission asked every time? | Not if the farmer picks "allow on every visit". "Allow this time" ends after a while. | Chrome one-time permissions |
| Does the app speak all five languages? | Yes, this Mac has a voice for each. Android phones must be checked. | Tested here |
| Does speech recognition stay on the phone? | No. Chrome normally sends the audio to a web service, so it needs internet. | MDN `SpeechRecognition` |
| Can free Gemini detect the language by itself? | **Not reliably.** One clip per language with a computer voice: Telugu, Hindi and Tamil were detected; Kannada came back as Hindi and English was translated to Hindi. It took 2 to 5 seconds. | Tested here |
| Does Sarvam detect languages? | Its documents say 22 Indian languages and English, about Rs 30 an hour. Not tested by us. | Sarvam documents |

## 2. What the farmer will experience

1. Tap **Start voice mode** once per visit. The browser needs this first tap to allow sound and the microphone.
2. Krishi Sakhi greets the farmer and listens. After each answer it listens again by itself.
3. **"Check my crop":** the live camera opens by itself inside the chat. The app speaks help such as "come closer" or
   "more light". The photo is taken when the farmer says "take it", or by itself once the picture is clear and steady.
   Then the check runs and the answer is spoken.
4. **"Upload a photo":**
   - asked by typing or just after a tap: the chooser opens by itself;
   - asked by voice only: the upload card opens by itself with one large button, and the app says "touch the big button".
     This single tap is a browser rule that no website can remove. The app also offers the camera, which needs no tap.
5. "Stop", "say it again", "slower", "go back" and "speak in Hindi" work at any time while it is listening.
6. After one minute of silence, voice mode says so and turns off. A clear sign always shows when the microphone is on.

## 3. How it works

- **Short commands are matched in code, not by AI:** camera, upload, take it, again, cancel, yes, no, stop, repeat, slower,
  open a page, change language. They answer at once and cost nothing. Everything else goes to the agent as it does today.
- **Speech to text:** the browser's own recognition first, in the farmer's chosen language. It is free. If the browser has none, the
  app records the question and uses the existing `/api/voice/stt`. Sarvam is used only if step 1 shows it is clearly better.
- **Language:** chosen once and remembered. The farmer changes it by saying so, in any of the five languages. We do not
  guess it from each sentence, because the free detection failed 2 of 5.
- **No talking to itself:** the microphone is off while the app speaks, as now. Touching the screen interrupts it.
- **Safety stays in code:** the emergency check, no doses, no disease named from words, and a spoken "yes" before any change.
  An unclear yes counts as no.

## 4. What voice can do now, and what is missing

| Task | Today | To add |
|---|---|---|
| Weather, crop guides, nearby reports | Yes | – |
| Field health, daily satellite check | Yes | – |
| Find a field by village and old survey number (Andhra Pradesh) | Yes, but the last yes is a tap | Accept a spoken yes |
| Leaf photo | Opens a card, then taps | Live camera, spoken help, "take it" |
| Upload | Opens a card, then a tap | Chooser opens by itself when allowed |
| Choose the crop for a photo | Tap | "This is tomato" |
| Send a problem to an expert | Yes | – |
| Hear the expert's reply, answer a question, say better / same / worse | No | New tools |
| Alerts, past checks | Past checks only | Read alerts aloud |
| Open any page | Yes | Also read the page aloud |
| Change language, voice speed, repeat | No | Short commands |
| Farm size, sowing date, variety, name | Crop only | New tool, with a spoken yes |
| Farm place from this phone's location | No | New tool, with permission |
| Clear all past checks | No | Stays a tap: it cannot be undone |
| Password, login, new account | No | **Never by voice:** people nearby could hear it |

## 5. Steps

Each step ends with a check. The next one starts only when it passes.

1. **Prove the risky parts first.** A small test page on a real Android phone: does the camera open by voice, does recognition
   work, is there a voice for each language? Compare the browser and Sarvam on 20 real spoken sentences.
   *Pass:* camera opens without a tap; 8 of 10 farming sentences are understood in Telugu and Hindi. The Sarvam part should use
   under Rs 2 of free credit, and runs only after you agree. A phone needs a secure (https) address, which must not expose port 8000 as it is.
2. **Voice mode and short commands.** Listen, answer, listen again; the command list in five languages.
   *Pass:* 10 turns in a row with one tap at the start; it never answers its own voice; every command works in every language.
3. **Hands-free camera and upload.** Live camera in the chat, spoken help, photo by voice or by itself, automatic chooser when
   allowed. The camera turns off as soon as the photo is taken or cancelled. The server's photo check stays as strict as it is.
   *Pass:* "check my crop" to a spoken result with no tap after voice mode starts.
4. **The missing tasks** from section 4, each with a test that nothing is saved without a yes.
   *Pass:* every row marked "to add" works by voice in Telugu.
5. **Safety and cost.** `/api/voice/stt` and `/api/voice/tts` need no login today, so anyone who can reach the server could use up the
   free quota: add login and limits. Test noise, two people talking, no internet and a refused permission.
   *Pass:* each failure is explained in the farmer's language and leaves a tap or typing way to continue.
6. **Try it with people.** Five farmers, or friends speaking as farmers, do five tasks each without help. Count finished tasks, wrong actions
   and repeats. *Pass:* 4 of 5 tasks finished, and no change saved by mistake.

## 6. Risks

| Risk | What we do |
|---|---|
| Village accents and crop words are misheard | Measure in step 1; repeat the important words back before any change |
| Wind, tractors, other people talking | One question at a time; a yes only counts as an answer to a question just asked |
| iPhones and some browsers behave differently | Android Chrome first; taps always work |
| Voice makes a wrong photo result sound certain | Always say "it looks like" and offer an expert. Photo accuracy is separate work: 6 of 7 photos from outside the training style were refused and the seventh was named wrongly |
| Slow or no internet | Say so aloud; a keypad phone call remains the other way in |
| Free limits run out | Commands need no AI; Gemini first, Sarvam only as backup |

## 7. Not in this plan

A wake word ("Hey Sakhi") while the app is closed, offline voice, and languages beyond the five. A website cannot listen while closed.

## Sources

- https://developer.mozilla.org/docs/Web/API/HTMLInputElement/showPicker
- https://html.spec.whatwg.org/multipage/interaction.html
- https://www.w3.org/TR/mediacapture-streams/
- https://developer.chrome.com/blog/one-time-permissions
- https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition
- https://docs.sarvam.ai/api/getting-started/models/saaras
- https://docs.sarvam.ai/api/getting-started/pricing
