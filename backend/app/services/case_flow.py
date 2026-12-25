"""The fixed conversations around a case: permission, case number, the expert's reply, and "better or worse?".

Code runs these, not the AI model, so nothing is saved without a clear yes and the expert's words are never reworded.
"""
import asyncio
import logging
import re
from typing import Callable, Optional, Tuple

from app.data import case_store
from app.services import call_safety

log = logging.getLogger("call_agent")

DIGITS = 6
MAX_WRONG_NUMBERS = 3  # in one call
QUIET = object()  # the key was taken; say nothing yet

# A Telugu and a Hindi speaker must check these before real farmers call.
SAY = {
    "hint": {
        "te": "పాత కేసుకు జవాబు కోసం 1 నొక్కండి.",
        "hi": "पुराने केस का जवाब सुनने के लिए 1 दबाएँ।",
        "en": "To hear the reply to an earlier case, press 1.",
    },
    "consent": {
        "te": "దీన్ని వ్యవసాయ నిపుణుడికి పంపగలను. {summary} మీరు చెప్పిన వివరాలు, మీ ఫోన్ నంబర్ దాచి నిపుణుడికి చూపిస్తాం. పంపాలా? అవును అంటే 1, వద్దు అంటే 2 నొక్కండి, లేదా నోటితో చెప్పండి.",
        "hi": "मैं इसे कृषि विशेषज्ञ को भेज सकती हूँ। {summary} आपकी बताई जानकारी और आपका फोन नंबर सहेजकर विशेषज्ञ को दिखाया जाएगा। भेजूँ? हाँ के लिए 1, नहीं के लिए 2 दबाएँ, या बोलकर बताएँ।",
        "en": "I can send this to an agriculture expert. {summary} What you told me and your phone number will be saved and shown to the expert. Shall I send it? Press 1 for yes or 2 for no, or just say it.",
    },
    "yes_or_no": {
        "te": "నిపుణుడికి పంపడానికి 1 నొక్కండి. వద్దంటే 2 నొక్కండి.",
        "hi": "विशेषज्ञ को भेजने के लिए 1 दबाएँ। नहीं भेजने के लिए 2 दबाएँ।",
        "en": "Press 1 to send it to the expert, or 2 not to send it.",
    },
    "declined": {
        "te": "సరే, ఏమీ దాచలేదు. ఇంకేమైనా తెలుసుకోవాలా?",
        "hi": "ठीक है, कुछ भी सहेजा नहीं गया। और कुछ जानना है?",
        "en": "All right, nothing was saved. Is there anything else you want to know?",
    },
    "opened": {
        "te": "మీ కేసు నిపుణుడికి పంపాను. మీ కేసు నంబర్: {number}. మళ్ళీ చెబుతున్నాను: {number}. రాసుకోండి. జవాబు కోసం మళ్ళీ ఫోన్ చేసి 1 నొక్కండి. అప్పటి వరకు ఊహించి మందు కొట్టకండి.",
        "hi": "आपका केस विशेषज्ञ को भेज दिया है। आपका केस नंबर है: {number}। फिर से सुनिए: {number}। लिख लीजिए। जवाब के लिए फिर फोन करके 1 दबाएँ। तब तक अंदाज़े से दवा न छिड़कें।",
        "en": "Your case has been sent to the expert. Your case number is {number}. Once more: {number}. Please write it down. To hear the reply, call again and press 1. Until then, do not spray anything by guesswork.",
    },
    "not_saved": {
        "te": "క్షమించండి, ఇప్పుడు కేసు వివరాలు తెరవలేకపోతున్నాను. కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "hi": "माफ़ कीजिए, अभी केस की जानकारी नहीं खुल रही है। किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "en": "Sorry, I cannot open case records right now. Please call the Kisan Call Centre on 1800-180-1551.",
    },
    "enter": {
        "te": "మీ ఆరు అంకెల కేసు నంబర్ నొక్కండి.",
        "hi": "अपना छह अंकों का केस नंबर दबाएँ।",
        "en": "Please press your six digit case number.",
    },
    "wrong": {
        "te": "ఆ నంబర్‌తో కేసు దొరకలేదు. ఆరు అంకెల కేసు నంబర్ మళ్ళీ నొక్కండి.",
        "hi": "इस नंबर का केस नहीं मिला। छह अंकों का केस नंबर फिर से दबाएँ।",
        "en": "I could not find that case. Please press the six digit case number again.",
    },
    "too_many": {
        "te": "కేసు దొరకలేదు. నంబర్ సరిచూసుకుని మళ్ళీ ఫోన్ చేయండి. ఇప్పుడు మీ పంట గురించి ఏదైనా అడగవచ్చు.",
        "hi": "केस नहीं मिला। नंबर देखकर फिर से फोन करें। अभी आप अपनी फसल के बारे में कुछ भी पूछ सकते हैं।",
        "en": "I could not find the case. Please check the number and call again. You can still ask me about your crop now.",
    },
    "other_phone": {
        "te": "ఈ కేసుకు జవాబు చెప్పాలన్నా, మార్చాలన్నా, కేసు ఇచ్చిన ఫోన్ నుండే కాల్ చేయండి.",
        "hi": "इस केस में जवाब देने या बदलाव के लिए उसी फोन से कॉल करें जिससे केस दिया था।",
        "en": "To answer or change this case, please call from the phone that opened it.",
    },
    "waiting": {
        "te": "నిపుణుడు ఇంకా జవాబు ఇవ్వలేదు. దయచేసి తర్వాత మళ్ళీ ఫోన్ చేయండి. అత్యవసరమైతే కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "hi": "विशेषज्ञ ने अभी जवाब नहीं दिया है। कृपया बाद में फिर फोन करें। जल्दी हो तो किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "en": "The expert has not replied yet. Please call again later. If it is urgent, call the Kisan Call Centre on 1800-180-1551.",
    },
    "expert_says": {"te": "నిపుణుడి జవాబు: {text}", "hi": "विशेषज्ञ का जवाब: {text}", "en": "The expert's reply: {text}"},
    "expert_asks": {
        "te": "నిపుణుడు అడుగుతున్నారు: {text} దయచేసి ఇప్పుడు జవాబు చెప్పండి.",
        "hi": "विशेषज्ञ पूछ रहे हैं: {text} कृपया अभी जवाब बताएँ।",
        "en": "The expert asks: {text} Please tell me your answer now.",
    },
    "answer_sent": {
        "te": "మీ జవాబు నిపుణుడికి పంపాను. తర్వాత మళ్ళీ ఫోన్ చేయండి.",
        "hi": "आपका जवाब विशेषज्ञ को भेज दिया है। बाद में फिर फोन करें।",
        "en": "Your answer has been sent to the expert. Please call again later.",
    },
    "outcome": {
        "te": "పంట ఇప్పుడు ఎలా ఉంది? మెరుగైతే 1, అలాగే ఉంటే 2, ఎక్కువైతే 3 నొక్కండి.",
        "hi": "फसल अब कैसी है? बेहतर हो तो 1, वैसी ही हो तो 2, और खराब हो तो 3 दबाएँ।",
        "en": "How is the crop now? Press 1 if better, 2 if the same, 3 if worse.",
    },
    "better": {
        "te": "సంతోషం. ఈ కేసు ముగిస్తున్నాను. ధన్యవాదాలు.",
        "hi": "खुशी हुई। यह केस बंद कर रही हूँ। धन्यवाद।",
        "en": "I am glad. I will close this case. Thank you.",
    },
    "same": {
        "te": "సరే, నమోదు చేశాను. మార్పు ఉంటే మళ్ళీ ఫోన్ చేయండి.",
        "hi": "ठीक है, दर्ज कर लिया। कुछ बदले तो फिर फोन करें।",
        "en": "All right, I have noted that. Call again if anything changes.",
    },
    "worse": {
        "te": "కేసును మళ్ళీ నిపుణుడికి అత్యవసరంగా పంపాను. తర్వాత ఇదే నంబర్‌తో ఫోన్ చేయండి.",
        "hi": "केस फिर से विशेषज्ञ को ज़रूरी बताकर भेज दिया है। बाद में इसी नंबर के साथ फोन करें।",
        "en": "I have sent the case back to the expert as urgent. Please call again later with the same number.",
    },
}

TOOL = {
    "type": "function",
    "function": {
        "name": "offer_expert",
        "description": (
            "Offers to send the farmer's crop problem to a human agriculture expert. Use it when the cause is still unclear, "
            "when two causes fit, when the damage is spreading fast, or when the farmer asks for an expert. First learn the crop, "
            "its age and the symptoms from the farmer. It asks the farmer for permission itself, so do not ask."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "crop": {"type": "string", "description": "Only the crop the farmer named, in English. Example: rice. Empty if not said"},
                "crop_age": {"type": "string", "description": "Only what the farmer said, in English. Example: 40 days. Empty if not said"},
                "symptoms": {"type": "string", "description": "What the farmer described, in English"},
                "place": {"type": "string", "description": "Village and district if the farmer said it, or empty. Do not ask for it"},
                "urgent": {"type": "boolean", "description": "True when it is spreading fast or most of the field is affected"},
                "summary": {"type": "string", "description": "One short sentence in the farmer's language with the crop, age and symptoms, to read back"},
            },
            "required": ["crop", "crop_age", "symptoms", "summary"],
        },
    },
}

_WANTS_EXPERT = re.compile(r"\bexpert|human|real person|నిపుణ|మనిషితో|विशेषज्ञ|एक्सपर्ट|ఎక్స్‌?పర్ట్|इंसान से", re.I)
_MY_CASE = re.compile(r"\bcase number|\bmy case\b|నా కేసు|కేసు (?:నంబర|నెంబర|జవాబు)|మా కేసు|मेर[ाे] केस|केस (?:नंबर|का जवाब)", re.I)
_NO = re.compile(r"\b(?:no|not|don'?t)\b|వద్దు|కాదు|లేదు|नहीं|(?<!\S)(?:मत|ना)(?!\S)", re.I)
_YES = re.compile(r"\b(?:yes|yeah|ok|okay|sure|send)\b|అవును|ఔను|సరే|పంపు|పంపండి|పంపించ|ఓకే|हाँ|हां|(?<!\S)जी(?!\S)|ठीक|भेज", re.I)
_OUTCOMES = {
    "worse": re.compile(r"\bworse|spread|ఎక్కువ|పెరిగ|ముదిర|बढ़|ज़्यादा|ज्यादा|और खराब", re.I),
    "same": re.compile(r"\bsame\b|అలాగే|అలానే|वैस[ाेी]", re.I),
    "better": re.compile(r"\bbetter|\bgood\b|మెరుగ|తగ్గింది|బాగుంది|बेहतर|ठीक", re.I),
}


def wants_expert(text: str) -> bool:
    return bool(_WANTS_EXPERT.search(call_safety.normalise(text)))


def yes_or_no(text: str) -> Optional[str]:
    """Only a short, plain answer counts. A no anywhere wins, because saving without permission is the worse mistake."""
    clean = call_safety.normalise(text)
    if _NO.search(clean):
        return "no"
    return "yes" if _YES.search(clean) and len(clean.split()) <= 6 else None


def outcome(text: str) -> Optional[str]:
    clean = call_safety.normalise(text)
    found = [name for name, words in _OUTCOMES.items() if words.search(clean)]
    # "It has not reduced" has a good word and a no in it, so ask for a key press instead.
    return found[0] if len(found) == 1 and not _NO.search(clean) else None


def _say(session, name: str, **values) -> str:
    return SAY[name][session.language].format(**values)


def _step(session, name: str = "", **more) -> None:
    session.flow = {"step": name, **more} if name else {}


def offer(session, arguments: dict) -> Tuple[Optional[str], Optional[str]]:
    """(sentence to speak, None), or (None, what the model must do first)."""
    if session.case_number:
        return None, "A case was already sent in this call. Do not offer another."
    details = {k: " ".join(str(arguments.get(k) or "").split())[:n] for k, n in
               (("crop", 60), ("crop_age", 60), ("symptoms", 500), ("place", 100))}
    missing = [k.replace("_", " ") for k in ("crop", "crop_age", "symptoms") if len(details[k]) < 2 or "unknown" in details[k].lower()]
    if missing:
        return None, f"Ask the farmer for the {missing[0]} first, in one short question. Do not guess it."
    summary = call_safety.for_speech(str(arguments.get("summary") or ""), 200)
    if call_safety.problem_with(summary, session.language, call_safety.numbers_in(session.facts)):
        summary = ""
    if summary and summary[-1] not in ".?!।":
        summary += "."
    session.expert_asked = False
    _step(session, "consent", details={**details, "urgent": arguments.get("urgent") is True})
    return _say(session, "consent", summary=summary), None


async def _open(session) -> str:
    # A key press can cancel this while the case is being saved. The saving goes on, and a second yes gets the same case.
    if session.case_saving is None:
        words = "\n".join(m["content"] for m in session.messages if m["role"] == "user")[:2000]
        session.case_saving = asyncio.ensure_future(asyncio.to_thread(
            case_store.create, language=session.language, caller=session.caller, words=words, **session.flow["details"]))
    try:
        session.case_number = await asyncio.shield(session.case_saving)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error("case not saved error=%s", type(exc).__name__)
        session.case_saving = None
        _step(session)
        return _say(session, "not_saved")
    _step(session)
    return _say(session, "opened", number=", ".join(session.case_number))


async def _record(session, number: str, kind: str, text: str, reply: str) -> str:
    _step(session)
    try:
        await asyncio.to_thread(case_store.add_event, number, "farmer", kind, text)
    except Exception as exc:
        log.error("case not updated error=%s", type(exc).__name__)
        return _say(session, "not_saved")
    return _say(session, reply)


async def _look_up(session, number: str) -> str:
    _step(session)
    try:
        case = await asyncio.to_thread(case_store.get, number)
        if case is None:
            session.wrong_numbers += 1
            if session.wrong_numbers >= MAX_WRONG_NUMBERS:
                return _say(session, "too_many")
            _step(session, "number", digits="")
            return _say(session, "wrong")
        replies = [e for e in case["events"] if e["kind"] in case_store.EXPERT_KINDS]
        if case["status"] == "open" or not replies:
            return _say(session, "waiting")
        text = replies[-1]["text"]
        if case_store.same_phone(case["caller"], session.caller) is False:  # family may listen, but not change it
            return f'{_say(session, "expert_says", text=text)} {_say(session, "other_phone")}'
        if case["status"] == "needs_info":
            _step(session, "more_info", number=number)
            return _say(session, "expert_asks", text=text)
        await asyncio.to_thread(case_store.add_event, number, "farmer", "heard")
    except Exception as exc:
        log.error("case not read error=%s", type(exc).__name__)
        return _say(session, "not_saved")
    reply = _say(session, "expert_says", text=text)
    _step(session, "outcome", number=number)
    return f"{reply} {_say(session, 'outcome')}"


def _ask_number(session) -> str:
    if session.wrong_numbers >= MAX_WRONG_NUMBERS:
        return _say(session, "too_many")
    _step(session, "number", digits="")
    return _say(session, "enter")


async def heard(session, text: str) -> Optional[str]:
    """The reply when the farmer is in the middle of one of these conversations, else None."""
    flow, step = session.flow, session.flow.get("step")
    if step == "consent":
        answer = yes_or_no(text)
        if answer == "yes":
            return await _open(session)
        if answer == "no":
            _step(session)
            return _say(session, "declined")
    elif step == "number":
        digits = re.sub(r"\D", "", call_safety.normalise(text))
        if len(digits) == DIGITS:
            return await _look_up(session, digits)
    elif step == "more_info":
        return await _record(session, flow["number"], "farmer_answer", text[:1000], "answer_sent")
    elif step == "outcome":
        kind = outcome(text)
        if kind:
            return await _record(session, flow["number"], kind, text[:300], kind)
    elif _MY_CASE.search(call_safety.normalise(text)):
        return _ask_number(session)
    if not step:
        return None
    # Not understood: ask once for a key press, then go back to normal talk with nothing saved.
    if flow.get("asked"):
        _step(session)
        return None
    flow["asked"] = True
    return _say(session, {"consent": "yes_or_no", "number": "enter", "outcome": "outcome"}[step])


def press(session, digit: str):
    """What a key 1 to 9 does: a function that gives the reply, QUIET, or None when the key means nothing here."""
    flow, step = session.flow, session.flow.get("step")

    def now(text: str) -> Callable:
        async def reply():
            return text
        return reply

    if step == "number":
        flow["digits"] += digit
        if len(flow["digits"]) < DIGITS:
            return QUIET
        number, flow["digits"] = flow["digits"], ""
        return lambda: _look_up(session, number)
    if step == "consent" and digit == "1":
        return lambda: _open(session)
    if step == "consent" and digit == "2":
        _step(session)
        return now(_say(session, "declined"))
    if step == "outcome" and digit in "123":
        kind, number = ("better", "same", "worse")[int(digit) - 1], flow["number"]
        return lambda: _record(session, number, kind, "", kind)
    if not step and digit == "1":
        return now(_ask_number(session))
    return None
