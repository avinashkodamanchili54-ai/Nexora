"""The photo check as a conversation, on the web and on the phone. No AI words it or judges it.

It was tried with the AI first: one model made up its own questions, the other its own answers, and both then told the
farmer what the disease was. So the questions are said as written, one at a time, and one_check decides.
"""

import re
from typing import Dict, Optional, Tuple

from app.services import medicine_answer, one_check
from app.services.call_safety import normalise
from app.services.knowledge_terms import crop_keys, pest_keys

_PHOTO = re.compile(r"\bphoto|picture|\bscan\b|\bresult|ఫోటో|ఫొటో|ఫలిత|స్కాన్|फोटो|फ़ोटो|तस्वीर|नतीज|रिजल्ट|புகைப்பட|போட்டோ|முடிவு|ಫೋಟೋ|ಫಲಿತಾಂಶ", re.I)
_DOUBT = re.compile(
    r"\b(?:really|correct|right|true|sure|wrong|confirm|verify)\b|(?:check|test) (?:it|my|the) (?:last )?(?:photo |scan )?(?:result|again)|"
    r"నిజమే|సరిచూ|సరైన|కరెక్ట|ఖచ్చిత|కచ్చిత|నిర్ధార|తప్పా|सही|पक्का|सच|ग़लत|गलत|உறுதி|சரியா|உண்மை|ಖಚಿತ|ಸರಿಯೇ|ಸರಿಯಾ|ನಿಜ", re.I)

_UNSURE = re.compile(r"not sure|don'?t know|do not know|no idea|can'?t (?:say|tell)|తెలియ|తెలీ|पता नहीं|मालूम नहीं|नहीं पता|தெரிய(?:ாது|வில்லை|ல)|ಗೊತ್ತಿಲ್ಲ|ತಿಳಿದಿಲ್ಲ", re.I)
_NO = re.compile(r"\b(?:no|nope|not|isn'?t|aren'?t|don'?t)\b|కాదు|లేదు|లేవు|नहीं|(?<!\S)ना(?!\S)|இல்லை|இல்ல|ಇಲ್ಲ|ಅಲ್ಲ", re.I)
_YES = re.compile(r"\b(?:yes|yeah|yep|correct)\b|అవును|ఔను|ఉంది|ఉన్నాయి|हाँ|हां|(?<!\S)जी(?!\S)|ஆம்|ஆமா|இருக்கு|ಹೌದು|ಇದೆ|ಇವೆ", re.I)
SHORT = 7   # words. A longer sentence that is not plainly yes or no is a new question

TEXT = {
    "start": {
        "en": "Let us check the photo result, {disease}. Say yes, no or do not know.",
        "te": "ఫోటో ఫలితం {disease}. దీన్ని సరిచూద్దాం. అవును, కాదు లేదా తెలియదు అని చెప్పండి.",
        "hi": "फोटो का नतीजा {disease} है। इसे जाँचते हैं। हाँ, नहीं या पता नहीं कहें।",
        "ta": "புகைப்பட முடிவு {disease}. இதைச் சரிபார்ப்போம். ஆம், இல்லை அல்லது தெரியாது என்று சொல்லுங்கள்.",
        "kn": "ಫೋಟೋ ಫಲಿತಾಂಶ {disease}. ಇದನ್ನು ಪರಿಶೀಲಿಸೋಣ. ಹೌದು, ಇಲ್ಲ ಅಥವಾ ಗೊತ್ತಿಲ್ಲ ಎಂದು ಹೇಳಿ.",
    },
    "again": {
        "en": "Please say yes, no or do not know.", "te": "అవును, కాదు లేదా తెలియదు అని చెప్పండి.", "hi": "हाँ, नहीं या पता नहीं कहें।",
        "ta": "ஆம், இல்லை அல்லது தெரியாது என்று சொல்லுங்கள்.", "kn": "ಹೌದು, ಇಲ್ಲ ಅಥವಾ ಗೊತ್ತಿಲ್ಲ ಎಂದು ಹೇಳಿ.",
    },
    "none": {
        "en": "There is no leaf photo result yet.", "te": "ఇంకా ఆకు ఫోటో ఫలితం లేదు.", "hi": "अभी पत्ते की फोटो का कोई नतीजा नहीं है।",
        "ta": "இன்னும் இலைப் புகைப்பட முடிவு இல்லை.", "kn": "ಇನ್ನೂ ಎಲೆಯ ಫೋಟೋ ಫಲಿತಾಂಶ ಇಲ್ಲ.",
    },
    "healthy": {
        "en": "In the photo the leaf looked healthy.", "te": "ఫోటోలో ఆకు ఆరోగ్యంగా కనిపించింది.", "hi": "फोटो में पत्ता स्वस्थ दिखा।",
        "ta": "புகைப்படத்தில் இலை ஆரோக்கியமாகத் தெரிந்தது.", "kn": "ಫೋಟೋದಲ್ಲಿ ಎಲೆ ಆರೋಗ್ಯವಾಗಿ ಕಂಡಿತು.",
    },
    "agrees": {
        "en": "What you see fits the photo: {disease}.", "te": "మీరు చూసింది ఫోటో ఫలితంతో సరిపోతోంది: {disease}.", "hi": "आपने जो देखा वह फोटो से मेल खाता है: {disease}।",
        "ta": "நீங்கள் பார்த்தது புகைப்படத்துடன் பொருந்துகிறது: {disease}.", "kn": "ನೀವು ನೋಡಿದ್ದು ಫೋಟೋಗೆ ಹೊಂದುತ್ತದೆ: {disease}.",
    },
    "likely": {
        "en": "It still looks like {disease}, but this is not certain.", "te": "ఇది ఇంకా {disease} లాగానే కనిపిస్తోంది, కానీ ఖచ్చితం కాదు.", "hi": "यह अब भी {disease} जैसा दिखता है, पर पक्का नहीं है।",
        "ta": "இது இன்னும் {disease} போல் தெரிகிறது, ஆனால் உறுதி இல்லை.", "kn": "ಇದು ಇನ್ನೂ {disease} ತರಹ ಕಾಣುತ್ತಿದೆ, ಆದರೆ ಖಚಿತವಲ್ಲ.",
    },
    "doubt": {
        "en": "What you see does not fit {disease}. Do not spray yet. Say expert, and I will send this to an agriculture expert. Or call the Kisan Call Centre on 1800-180-1551.",
        "te": "మీరు చూసింది {disease} తో సరిపోవడం లేదు. ఇప్పుడే మందు కొట్టకండి. నిపుణుడు అని చెప్పండి, నేను వ్యవసాయ నిపుణుడికి పంపుతాను. లేదా కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "hi": "आपने जो देखा वह {disease} से मेल नहीं खाता। अभी दवा न छिड़कें। विशेषज्ञ कहें, मैं इसे कृषि विशेषज्ञ को भेजूँगी। या किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "ta": "நீங்கள் பார்த்தது {disease} உடன் பொருந்தவில்லை. இப்போது மருந்து தெளிக்காதீர்கள். கிசான் கால் சென்டர் 1800-180-1551 ஐ அழையுங்கள்.",
        "kn": "ನೀವು ನೋಡಿದ್ದು {disease} ಗೆ ಹೊಂದುತ್ತಿಲ್ಲ. ಈಗಲೇ ಔಷಧಿ ಸಿಂಪಡಿಸಬೇಡಿ. ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಗೆ ಕರೆ ಮಾಡಿ.",
    },
    "unsure": {
        "en": "The photo was not clear enough to be sure. Take another photo, or call the Kisan Call Centre on 1800-180-1551.",
        "te": "ఫోటో స్పష్టంగా లేదు, ఖచ్చితంగా చెప్పలేను. మరో ఫోటో తీయండి, లేదా కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "hi": "फोटो इतनी साफ नहीं थी कि पक्का कहा जाए। दूसरी फोटो लें, या किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "ta": "உறுதியாகச் சொல்லும் அளவுக்குப் புகைப்படம் தெளிவாக இல்லை. வேறு புகைப்படம் எடுங்கள், அல்லது கிசான் கால் சென்டர் 1800-180-1551 ஐ அழையுங்கள்.",
        "kn": "ಖಚಿತವಾಗಿ ಹೇಳುವಷ್ಟು ಫೋಟೋ ಸ್ಪಷ್ಟವಾಗಿರಲಿಲ್ಲ. ಇನ್ನೊಂದು ಫೋಟೋ ತೆಗೆಯಿರಿ, ಅಥವಾ ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಗೆ ಕರೆ ಮಾಡಿ.",
    },
}


def _say(name: str, language: str, disease: str = "") -> str:
    return TEXT[name].get(language, TEXT[name]["en"]).format(disease=disease)


def wants(text: str) -> bool:
    """"Is my photo result really right?" """
    clean = normalise(text)
    return bool(_PHOTO.search(clean) and _DOUBT.search(clean))


def understood(text: str) -> Optional[str]:
    """"yes", "no", "not_sure" or None. The first word decides; without one, only a short sentence with one meaning counts."""
    clean = normalise(text).strip()
    if not clean:
        return None
    if _UNSURE.search(clean):
        return "not_sure"
    first = clean.split()[0]
    if _NO.search(first):
        return "no"
    if _YES.search(first):
        return "yes"
    no, yes = bool(_NO.search(clean)), bool(_YES.search(clean))
    return ("no" if no else "yes") if no != yes and len(clean.split()) <= SHORT else None


def after_doubt(text: str) -> bool:
    """"Which medicine then?", with no other problem or crop named. The AI once offered one for a disease it had guessed."""
    return medicine_answer.asks_medicine(text, "Paddy (Rice) — Rice Blast") and not crop_keys(text) and not pest_keys(text)


def _result(found: Dict, language: str) -> str:
    return " ".join(p for p in (_say(found["status"], language, found["disease_name"]), found["medicine"]) if p)


def begin(user_id: str, language: str) -> Tuple[Optional[Dict], str]:
    """(what is left to ask, what to say now). A question nobody has written in this language is not asked."""
    try:
        found = one_check.run(user_id, language=language) if user_id else None
    except one_check.NotFound:
        found = None
    if not found:
        return None, _say("none", language)
    left = [{"key": q["key"], "question": q["question"]} for q in found["questions"] if q["translated"]]
    if not left or found["status"] == "unsure":
        return None, _result(found, language)
    return ({"scan_id": found["scan_id"], "left": left, "answers": {}, "missed": False},
            f'{_say("start", language, found["disease_name"])} {left[0]["question"]}')


def heard(state: Dict, user_id: str, text: str, language: str) -> Tuple[Optional[Dict], str]:
    """The next question or the result. ('' when the farmer has moved on to something else.)"""
    if "doubt" in state:   # the check is over, and it did not fit
        return (state, state["doubt"]) if after_doubt(text) else (None, "")
    answer = understood(text)
    if answer is None:
        if state["missed"] or len(text.split()) > SHORT or "?" in text:
            return None, ""
        return {**state, "missed": True}, f'{_say("again", language)} {state["left"][0]["question"]}'
    answers = {**state["answers"], state["left"][0]["key"]: answer}
    left = state["left"][1:]
    if left:
        return {**state, "left": left, "answers": answers, "missed": False}, left[0]["question"]
    try:
        found = one_check.run(user_id, state["scan_id"], language, answers)
        said = _result(found, language)
        return {"doubt": said} if found["status"] == "doubt" else None, said
    except one_check.NotFound:
        return None, _say("none", language)
