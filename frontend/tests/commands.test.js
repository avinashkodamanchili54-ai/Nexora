import assert from "node:assert/strict";
import test from "node:test";
import { photoWish, readCommand } from "../src/voice/commands.js";

const is = (now, table) => {
  for (const [name, value, ...said] of table) {
    for (const text of said) {
      const found = readCommand(text, now);
      assert.equal(found?.name ?? null, name, `${text} -> ${JSON.stringify(found)}`);
      if (value) assert.equal(found.value, value, text);
    }
  }
};

test("commands work in all five languages", () => is({}, [
  ["stop", "", "Stop", "stop listening.", "ఆపు", "ఆపండి", "रुको", "बंद करो", "நிறுத்து", "ನಿಲ್ಲಿಸಿ"],
  ["voice", "", "voice mode", "start voice mode", "వాయిస్ మోడ్", "वॉइस मोड चालू करो", "வாய்ஸ் மோட்", "ವಾಯ್ಸ್ ಮೋಡ್"],
  ["stop", "", "stop voice mode"],
  ["repeat", "", "say it again", "repeat", "మళ్ళీ చెప్పు", "మళ్లీ చెప్పండి", "फिर से बोलो", "மீண்டும் சொல்லுங்கள்", "ಮತ್ತೆ ಹೇಳಿ"],
  ["slower", "", "speak slower", "slow down", "నెమ్మదిగా చెప్పు", "धीरे बोलो", "மெதுவாக பேசுங்கள்", "ನಿಧಾನವಾಗಿ ಹೇಳಿ"],
  ["faster", "", "speak faster", "వేగంగా చెప్పండి", "तेज़ बोलो", "வேகமாக பேசு", "ವೇಗವಾಗಿ ಹೇಳಿ"],
  ["back", "", "go back", "వెనక్కి వెళ్ళు", "वापस जाओ", "பின்னால் செல்", "ಹಿಂದೆ ಹೋಗಿ"],
  ["language", "hi", "speak in Hindi", "hindi", "హిందీలో మాట్లాడు", "हिंदी में बोलो", "இந்தியில் பேசு", "ಹಿಂದಿಯಲ್ಲಿ ಮಾತನಾಡಿ"],
  ["language", "te", "speak Telugu", "తెలుగులో మాట్లాడండి", "तेलुगु में बात करो", "தெலுங்கில் பேசு", "ತೆಲುಗಿನಲ್ಲಿ ಮಾತನಾಡಿ", "ತೆಲುಗು"],
  ["language", "en", "change to English", "ఇంగ్లీషులో మాట్లాడు", "अंग्रेज़ी में बोलो", "ஆங்கிலத்தில் பேசு", "ಇಂಗ್ಲಿಷ್ ನಲ್ಲಿ ಮಾತನಾಡಿ"],
  ["page", "radar", "open the weather page", "వాతావరణం పేజీ తెరువు", "मौसम का पेज खोलो", "வானிலை பக்கத்தைத் திற", "ಹವಾಮಾನ ಪುಟ ತೆರೆಯಿರಿ"],
  ["page", "farm", "go to my farm", "నా పొలం తెరవండి", "मेरा खेत खोलो", "என் வயல் திற", "ನನ್ನ ಹೊಲ ತೆರೆ"],
  ["page", "history", "open past checks", "పాత పరీక్షలు తెరువు", "पुरानी जाँच खोलो", "பழைய சோதனைகள் திற", "ಹಿಂದಿನ ಪರೀಕ್ಷೆಗಳು ತೆರೆಯಿರಿ"],
  ["photo", "", "another photo", "మరో ఫోటో", "दूसरी फोटो लो", "மற்றொரு புகைப்படம்", "ಮತ್ತೊಂದು ಫೋಟೋ"],
]));

test("questions are left for the agent", () => is({}, [
  [null, "", "what is the weather today", "how do I stop blast disease", "is there rain in Tamil Nadu", "show me the weather", "why do my crops grow faster now",
    "open the camera", "నా పొలం ఎలా ఉంది", "వాతావరణం ఎలా ఉంది", "తమిళనాడులో వర్షం పడుతుందా", "मेरे खेत का मौसम कैसा है", "तेज हवा चल रही है",
    "என் வயல் எப்படி உள்ளது", "ನನ್ನ ಹೊಲ ಹೇಗಿದೆ", "అగ్గి తెగులు ఎలా ఆపాలి", "yes", "అవును", ""],
]));

test("the open camera listens for take, cancel, upload and the crop", () => is({ card: "waiting", live: true }, [
  ["take", "", "take it", "take the photo now", "ready", "తీయి", "ఫోటో తీయండి", "फोटो खींचो", "ले लो", "புகைப்படம் எடு", "ಫೋಟೋ ತೆಗೆಯಿರಿ"],
  ["cancel", "", "cancel", "stop", "వద్దు", "रहने दो", "வேண்டாம்", "ಬೇಡ"],
  ["upload", "", "upload instead", "గ్యాలరీ తెరువు", "अपलोड करो", "ಅಪ್‌ಲೋಡ್ ಮಾಡಿ"],
  ["crop", "Tomato", "this is tomato", "ఇది టమాటా", "यह टमाटर है", "இது தக்காளி", "ಇದು ಟೊಮೆಟೊ"],
  [null, "", "don't take it yet", "ఇప్పుడు తీయి వద్దు", "अभी मत खींचो"],
]));

test("a pending yes or no question gets the answer, not a command", () => is({ question: true }, [
  [null, "", "no", "stop", "cancel", "వద్దు", "नहीं", "yes", "అవును"],
  ["repeat", "", "say it again", "మళ్ళీ చెప్పు"],
]));

test("after a refused photo, 'again' means another photo", () => is({ card: "refused" }, [
  ["photo", "", "again", "మళ్ళీ", "दोबारा", "மீண்டும்", "ಮತ್ತೆ"], ["repeat", "", "say it again"],
]));

test("upload and camera are told apart", () => {
  for (const s of ["upload the photo", "ఫోటో అప్‌లోడ్ చేస్తాను", "मेरी फसल की फोटो अपलोड करो", "புகைப்படத்தைப் பதிவேற்று", "ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ"]) assert.equal(photoWish(s), "upload", s);
  for (const s of ["check my crop", "open the camera", "నా పంట ఫోటో చూడండి", "मेरी फ़सल की फ़ोटो देखो", "என் பயிர் புகைப்படத்தைப் பாருங்கள்", "ನನ್ನ ಬೆಳೆ ನೋಡಿ"]) assert.equal(photoWish(s), "camera", s);
  for (const s of ["what is the weather", "brown spots on my leaves", "వర్షం పడుతుందా"]) assert.equal(photoWish(s), "", s);
});
