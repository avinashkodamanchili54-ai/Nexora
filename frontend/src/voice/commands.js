/**
 * Short spoken commands in the five languages, matched here so that they answer at once and cost nothing.
 * Anything not matched goes to the agent. A long sentence is a question, never a command.
 */
const normal = (text) => (text || "").normalize("NFC").toLowerCase()
  .replace(/[\u200b-\u200d\u093c]/g, "")          // joiners and the Hindi dot are written differently by each recogniser
  .replace(/[.,!?।'"“”’\-]/g, " ").replace(/\s+/g, " ").trim();

const whole = (...parts) => new RegExp(`^(?:please )?(?:${parts.join("|")})(?: please| now)?$`);

const STOP = whole(
  "stop(?: it| listening| talking| voice| voice mode)?", "be quiet", "quiet", "thats all", "that s all", "bye",
  "ఆపు", "ఆపండి", "ఆపేయి", "ఆపేయండి", "చాలు", "స్టాప్", "रुको", "रुक जाओ", "रुकिए", "बस", "बस करो", "चुप", "बंद करो", "बंद कर दो", "स्टॉप",
  "நிறுத்து", "நிறுத்துங்கள்", "போதும்", "ஸ்டாப்", "ನಿಲ್ಲಿಸು", "ನಿಲ್ಲಿಸಿ", "ಸಾಕು", "ಸ್ಟಾಪ್");
const CANCEL = whole(
  "cancel(?: it)?", "close(?: it| the camera| camera)?", "never mind", "no", "వద్దు", "రద్దు చేయి", "రద్దు చేయండి", "మూసివేయి", "మూసివేయండి", "క్యాన్సిల్",
  "रहने दो", "नहीं", "रद्द करो", "कैंसल", "कैंसिल", "வேண்டாம்", "ரத்து செய்", "மூடு", "கேன்சல்", "ಬೇಡ", "ರದ್ದು ಮಾಡಿ", "ಮುಚ್ಚಿ", "ಕ್ಯಾನ್ಸಲ್");
const REPEAT = whole(
  "(?:say (?:it |that )?)?again", "repeat(?: it| that)?", "what did you say", "(?:మళ్ళీ|మళ్లీ|తిరిగి|ఇంకోసారి)(?: చెప్పు| చెప్పండి)?", "రిపీట్",
  "(?:फिर से|दोबारा|फिर)(?: बोलो| बताओ| कहो| बोलिए| बताइए)?", "दोहराओ", "रिपीट",
  "(?:மீண்டும்|திரும்ப|திரும்பச்)(?: சொல்| சொல்லு| சொல்லுங்கள்)?", "(?:ಮತ್ತೆ|ಇನ್ನೊಮ್ಮೆ|ಪುನಃ)(?: ಹೇಳು| ಹೇಳಿ)?");
const RETAKE = whole(
  "(?:take )?(?:another|a new|one more) (?:photo|picture)", "(?:take )?(?:the )?photo again", "retake", "try again",
  "(?:మళ్ళీ|మళ్లీ|మరో|ఇంకో) ఫోటో(?: తీయి| తీయండి| తీద్దాం)?", "ఫోటో (?:మళ్ళీ|మళ్లీ) (?:తీయి|తీయండి)", "(?:दूसरी|फिर से|एक और) फोटो(?: लो| खींचो)?", "फोटो फिर से(?: लो| खींचो)?",
  "(?:மீண்டும்|மற்றொரு|இன்னொரு) (?:புகைப்படம்|போட்டோ|ஃபோட்டோ)(?: எடு| எடுங்கள்)?", "(?:ಮತ್ತೆ|ಮತ್ತೊಂದು|ಇನ್ನೊಂದು) (?:ಫೋಟೋ|ಫೋಟೊ)(?: ತೆಗೆ| ತೆಗೆಯಿರಿ)?");
const SAY = "(?: చెప్పు| చెప్పండి| మాట్లాడు| మాట్లాడండి| बोलो| बोलिए| बताओ| பேசு| பேசுங்கள்| சொல்| ಮಾತನಾಡಿ| ಮಾತನಾಡು| ಹೇಳಿ| ಹೇಳು)?";
const SLOWER = whole("(?:speak |talk |go |a bit |more )*(?:slower|slowly|slow down)", `(?:కొంచెం )?(?:నెమ్మదిగా|మెల్లగా)${SAY}`, `(?:थोड़ा )?धीरे(?: धीरे)?${SAY}`, `(?:கொஞ்சம் )?மெதுவாக(?:ப்)?${SAY}`, `(?:ಸ್ವಲ್ಪ )?ನಿಧಾನವಾಗಿ${SAY}`);
const FASTER = whole("(?:speak |talk |go |a bit )*faster", `(?:కొంచెం )?వేగంగా${SAY}`, "(?:थोड़ा )?(?:तेज|जल्दी) (?:बोलो|बोलिए)", `(?:கொஞ்சம் )?வேகமாக(?:ப்)?${SAY}`, `(?:ಸ್ವಲ್ಪ )?ವೇಗವಾಗಿ${SAY}`);
const BACK = whole("(?:go |take me )?back", "వెనక్కి(?: వెళ్ళు| వెళ్లు| వెళ్ళండి| వెళ్లండి)?", "(?:पीछे|वापस)(?: जाओ| चलो| जाइए)?", "பின்னால்(?: செல்| போ| செல்லுங்கள்)?", "ಹಿಂದೆ(?: ಹೋಗು| ಹೋಗಿ)?");

const VOICE = whole("(?:(?:start|open|turn on|switch on|use) )?(?:the )?voice(?: mode)?(?: on)?", "(?:వాయిస్|వాయిస్ మోడ్)(?: ఆన్)?(?: చేయి| చేయండి| ప్రారంభించు)?",
  "(?:वॉइस|वॉयस|वाइस)(?: मोड)?(?: चालू| ऑन)?(?: करो| करें)?", "(?:வாய்ஸ்|குரல்)(?: மோட்| முறை)?(?: ஆன்| தொடங்கு)?(?: செய்)?", "(?:ವಾಯ್ಸ್|ಧ್ವನಿ)(?: ಮೋಡ್)?(?: ಆನ್)?(?: ಮಾಡಿ| ಮಾಡು)?");

const TAKE = /\b(take|click|capture|snap|shoot|ready)\b|తీయి|తియ్యి|తీయండి|తియ్యండి|తీసుకో|క్లిక్|खींच|ले लो|फोटो लो|क्लिक|எடு|கிளிக்|ತೆಗೆ|ತೆಗಿ|ಕ್ಲಿಕ್/;
const NOT = /\b(not|don ?t|dont|wait|never)\b|వద్దు|ఆగు|मत|नहीं|रुक|வேண்டாம்|இரு|ಬೇಡ|ತಡೆ/;
const UPLOAD = /\b(upload|gallery|choose (?:a |my |the )?(?:photo|picture|file))\b|అప్లోడ్|గ్యాలరీ|ఫోటో ఎంచు|अपलोड|गैलरी|फोटो चुन|பதிவேற்|அப்லோட்|கேலரி|ಅಪ್ಲೋಡ್|ಗ್ಯಾಲರಿ|ಫೋಟೋ ಆರಿಸ/;
const PHOTO = /\b(photo|picture|camera|scan)\b|\b(check|look at|examine)\b.{0,25}\b(crop|leaf|leaves|plant)\b|ఫోటో|ఫొటో|కెమెరా|స్కాన్|(పంట|ఆకు|మొక్క).{0,20}(చూడ|చూసి|తనిఖీ|పరీక్షి)|फोटो|तस्वीर|कैमरा|स्कैन|(फसल|पत्त|पौध).{0,20}(जाँच|जांच|देख)|புகைப்பட|போட்டோ|படம்|கேமரா|ஸ்கேன்|(பயிர|இலை|செடி).{0,20}(பார்|சோதி)|ಫೋಟೋ|ಫೋಟೊ|ಚಿತ್ರ|ಕ್ಯಾಮೆರಾ|ಸ್ಕ್ಯಾನ್|(ಬೆಳೆ|ಎಲೆ|ಗಿಡ).{0,20}(ನೋಡ|ಪರೀಕ್ಷಿ)/;

// "Show me the weather" is a question the agent answers aloud. Only "open" or "go to" moves to a page.
const OPEN = /\b(open|go to|take me to)\b|తెరువు|తెరవ|ఓపెన్|వెళ్ళు|వెళ్లు|వెళ్ళండి|వెళ్లండి|खोल|ओपन|पर जाओ|पर चलो|திற|ஓபன்|செல்|ತೆರೆ|ಓಪನ್|ಹೋಗು|ಹೋಗಿ/;
const PAGES = [
  ["waste", /\b(crop )?waste (page|screen)\b|వ్యర్థాల పేజీ|अवशेष पेज|கழிவு பக்கம்|ತ್ಯಾಜ್ಯ ಪುಟ/],
  ["sprays", /\bspray (diary|record)\b|మందుల డైరీ|छिड़काव डायरी|மருந்துக் குறிப்பேடு|ಔಷಧಿ ಡೈರಿ/],
  ["history", /\b(history|past checks)\b|పాత పరీక్ష|చరిత్ర|पुरानी जाँच|पुरानी जांच|इतिहास|பழைய சோதனை|வரலாறு|ಹಿಂದಿನ ಪರೀಕ್ಷೆ|ಇತಿಹಾಸ/],
  ["library", /\b(crop problems|library)\b|పంట సమస్య|फसल की समस्या|பயிர் பிரச்சினை|ಬೆಳೆ ಸಮಸ್ಯೆ/],
  ["radar", /\bweather\b|వాతావరణ|मौसम|வானிலை|ಹವಾಮಾನ/],
  ["mycases", /\bexperts?\b|నిపుణ|विशेषज्ञ|நிபுண|ತಜ್ಞ/],
  ["farm", /\b(farm|field)\b|పొలం|खेत|வயல்|பண்ணை|ಹೊಲ|ಜಮೀನು/],
  ["profile", /\b(profile|settings)\b|ప్రొఫైల్|प्रोफाइल|சுயவிவர|ಪ್ರೊಫೈಲ್/],
  ["home", /\b(home|main page)\b|హోమ్|హోం|होम|முகப்பு|ஹோம்|ಮುಖಪುಟ|ಹೋಮ್/],
];

const LANGUAGE_NAMES = [
  ["te", "telugu|తెలుగు|तेलुगु|तेलुगू|தெலுங்க|ತೆಲುಗ"],
  ["hi", "hindi|హిందీ|हिंदी|हिन्दी|இந்தி|ஹிந்தி|ಹಿಂದಿ"],
  ["ta", "tamil|తమిళం|తమిళ|तमिल|தமிழ்|தமிழ|ತಮಿಳ"],
  ["kn", "kannada|కన్నడ|कन्नड़|कन्नड|கன்னட|ಕನ್ನಡ"],
  ["en", "english|ఇంగ్లీష్|ఇంగ్లీషు|ఇంగ్లీషులో|अंग्रेजी|इंग्लिश|ஆங்கில|இங்கிலீஷ்|ಇಂಗ್ಲಿಷ್|ಇಂಗ್ಲೀಷ್"],
];
const SWITCH = /\b(speak|talk|change|switch|answer|in)\b|మాట్లాడ|మార్చ|చెప్ప|భాష|बोल|बात|बदल|भाषा|பேசு|மாற்ற|சொல்|மொழி|ಮಾತನಾಡ|ಬದಲಾ|ಹೇಳ|ಭಾಷೆ/;

const CROPS = [
  ["Paddy (Rice)", /\b(paddy|rice)\b|వరి|धान|चावल|நெல்|ಭತ್ತ/], ["Tomato", /\btomato\b|టమాట|టమోటా|टमाटर|தக்காளி|ಟೊಮ|ಟೊಮೆಟೊ/],
  ["Potato", /\bpotato\b|బంగాళాదుంప|ఆలుగడ్డ|आलू|உருளை|ಆಲೂ/], ["Corn (Maize)", /\b(corn|maize)\b|మొక్కజొన్న|मक्का|மக்காச்சோள|ಮೆಕ್ಕೆಜೋಳ/],
  ["Pepper", /\b(chilli|chili|pepper|capsicum)\b|మిరప|మిర్చి|मिर्च|மிளகாய்|ಮೆಣಸಿನ/], ["Grape", /\bgrapes?\b|ద్రాక్ష|अंगूर|திராட்சை|ದ್ರಾಕ್ಷಿ/],
  ["Apple", /\bapple\b|యాపిల్|ఆపిల్|सेब|ஆப்பிள்|ಸೇಬು/], ["Orange", /\borange\b|నారింజ|బత్తాయి|संतरा|ஆரஞ்சு|ಕಿತ್ತಳೆ/],
  ["Soybean", /\bsoya ?bean|soybean\b|సోయా|सोयाबीन|சோயா|ಸೋಯಾ/],
];

/** What the farmer wants a photo for: "upload", "camera", or "" when they did not mention a photo. */
export function photoWish(text) {
  const said = normal(text);
  if (UPLOAD.test(said)) return "upload";
  return PHOTO.test(said) ? "camera" : "";
}

/**
 * @param now what is on the screen: `question` (a yes or no is awaited), `card` ("waiting", "refused", "done" or ""),
 *            `live` (the camera is on).
 * @returns {{name: string, value?: string} | null}
 */
export function readCommand(text, now = {}) {
  const said = normal(text);
  const words = said ? said.split(" ").length : 0;
  if (!words || words > 8) return null;
  if (REPEAT.test(said) && !(now.card === "refused" && !/ /.test(said))) return { name: "repeat" };
  if (SLOWER.test(said)) return { name: "slower" };
  if (FASTER.test(said)) return { name: "faster" };
  if (VOICE.test(said)) return { name: "voice" };
  if (now.question) return null;   // "no" and "stop" are the answer here, and the server reads it

  if (now.card === "waiting") {
    if (STOP.test(said) || CANCEL.test(said)) return { name: "cancel" };
    if (UPLOAD.test(said)) return { name: "upload" };
    if (now.live && words <= 4 && TAKE.test(said) && !NOT.test(said)) return { name: "take" };
    const crop = words <= 5 && CROPS.find(([, names]) => names.test(said));
    if (crop) return { name: "crop", value: crop[0] };
    if (!now.live && PHOTO.test(said) && words <= 5) return { name: "camera" };
  }
  if (RETAKE.test(said) || (now.card === "refused" && REPEAT.test(said))) return { name: "photo" };
  if (STOP.test(said)) return { name: "stop" };
  if (BACK.test(said)) return { name: "back" };
  if (words <= 5) {
    const language = LANGUAGE_NAMES.find(([, names]) => new RegExp(names).test(said) && !/tamil ?nadu|తమిళనాడు|तमिलनाडु|தமிழ்நாடு|ತಮಿಳುನಾಡು/.test(said));
    if (language && (words === 1 || SWITCH.test(said))) return { name: "language", value: language[0] };
  }
  if (words <= 6 && OPEN.test(said) && !PHOTO.test(said) && !UPLOAD.test(said)) {
    const page = PAGES.find(([, names]) => names.test(said));
    if (page) return { name: "page", value: page[0] };
  }
  return null;
}
