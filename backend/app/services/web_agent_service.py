"""The Krishi Sakhi web agent.

One turn: emergency check -> pending confirmation -> model (may use tools) -> reply check -> speak.
The model answers in its own words. Code decides what may be spoken.

This mirrors call_agent_service deliberately rather than inventing a second shape, because that one
has already been through a safety review. Four things differ, each on purpose:

- **Five languages** instead of three. call_safety only knows the Telugu and Hindi scripts, so for
  Tamil and Kannada the wrong-language check cannot fire. That is stated in the reply from
  `language_checked`, not hidden.
- **Client actions.** Opening the camera or a page happens in the browser. The loop stops, hands the
  action to the frontend, and resumes when the frontend posts the outcome back as the tool result.
  This is what makes a spoken "check my crop" end in a real diagnosis.
- **Confirmation before any write.** The farmer hears the change read back and must agree out loud.
  A no cancels and writes nothing.
- **An audit row per tool call**, in agent_actions. An agent that can write is only safe to run if
  what it did can be read back.
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Dict, List, Optional

from app.config import DATA_DIR
from app.data.store import DatabaseUnavailable, database
from app.services import spoken_language
from app.data import chat_store
from app.services import agent_tools, call_safety, call_tools, evidence_service, farm_context, field_amount, field_answer_service, field_monitor, medicine_answer, photo_talk, spray_diary, waste_market
from app.services.agent_model import chat
from app.services.gemini_agent import ModelUnavailable
from app.services.recommendation_service import recommendation_service

log = logging.getLogger("web_agent")

SESSION_SECONDS = 30 * 60
MAX_SESSIONS = 300
MAX_TURNS_PER_SESSION = 60
MAX_TOOL_ROUNDS = 3
TURN_SECONDS = 25
HISTORY_MESSAGES = 12

LANGUAGE_NAMES = {"te": "Telugu", "hi": "Hindi", "en": "English", "ta": "Tamil", "kn": "Kannada"}
# Read from call_safety rather than written out here, so this cannot quietly go stale when a
# language is added to one and not the other. A language with no script pattern still works; the
# frontend is simply told that its replies were not checked for language.
LANGUAGES_WITHOUT_SCRIPT_CHECK = {code for code in LANGUAGE_NAMES
                                  if code != "en" and code not in call_safety._SCRIPT}

SYSTEM_PROMPT = """Today is {today}. You are Krishi Sakhi, an assistant for small farmers in India.
You are talking to a farmer through their phone or computer, and your words are read aloud.

Answer only in {language}, even if earlier answers were in another language. The farmer's words may be
English written in Telugu or Hindi letters, because of the microphone. Keep it to two or three short sentences a farmer can act on.

Use your tools. Never answer a question about this farmer's own fields, scans or weather from
memory: call the tool and use what it returns. If a tool gives you nothing, say you do not know.
When a question needs more than one lookup, call all of those tools together in one step.
For the weather at the farmer's own farm, call get_weather without a place.
To register a farm you need the village and mandal, the old survey number and the acres. Ask for what is
missing, one thing at a time, and never ask for a name or a crop. Then call register_land once.
Do the work yourself. Never tell the farmer to go to another screen for something a tool can do.

Think before you advise on a crop problem. In the same step, call recall_farm_history and
weather_against_normal alongside whatever else you need, then say how they fit together: whether
this has happened on this farm before, and whether the last fortnight has been wetter or muggier
than usual, which is what gives a fungus its chance. Say the connection out loud in one sentence -
"blast was on this field in October, and the last two weeks have been 40 mm wetter than usual" -
rather than listing facts separately. If the record contradicts what you were about to say, say so
plainly instead of quietly changing your advice. Weather and history explain a problem; they never
change which disease was found or what dose a tool gave you.

When the farmer asks for a medicine, a spray or a dose, call find_registered_medicine. If the crop or
the problem is missing, ask for it. Never give a medicine, a dose or a fertiliser amount from memory. Give
one only when a tool returned it: the name in English letters, the number in digits, and the same unit
and "per acre", "per hectare" or "per litre". Never convert. After other advice about a named insect or disease, ask if they
want to hear the approved medicine; if they say yes, call it.

Never state a number that a tool did not give you. Do not round, estimate or carry a number over
from an earlier answer.

Never name a disease from a description alone. If the farmer describes spots, insects or damage,
use start_leaf_scan so a photo can be taken, or find_crop_problem. A photo is the only thing that
diagnoses. start_leaf_scan shows buttons to take or upload a photo; you cannot see the camera yourself.

If you are not sure, or the photo result is not sure, offer to send the problem to an agriculture
expert with ask_expert.

If the farmer says someone has swallowed pesticide or wants to harm themselves, reply with only the
word [POISONING] or [SELFHARM].

This farmer: {profile}"""

# Said when the model cannot be trusted or reached. Short, and in the farmer's own language.
TEXT = {
    "poisoning": {
        "en": "This is an emergency. Call 112 now and go to hospital. Take the pesticide container or label with you. Do not make the person vomit. If it is an animal, call a veterinary doctor at once.",
        "te": "ఇది అత్యవసరం. వెంటనే 112 కు ఫోన్ చేసి ఆసుపత్రికి వెళ్ళండి. మందు డబ్బా లేదా లేబుల్ తీసుకెళ్ళండి. వాంతి చేయించవద్దు. పశువు అయితే వెంటనే పశువైద్యుడికి ఫోన్ చేయండి.",
        "hi": "यह आपातकाल है। तुरंत 112 पर फोन करें और अस्पताल जाएँ। दवा का डिब्बा या लेबल साथ ले जाएँ। उल्टी न करवाएँ। अगर पशु है, तो तुरंत पशु चिकित्सक को फोन करें।",
        "ta": "இது அவசரநிலை. உடனே 112 ஐ அழைத்து மருத்துவமனைக்குச் செல்லுங்கள். மருந்து டப்பா அல்லது லேபிளை எடுத்துச் செல்லுங்கள். வாந்தி எடுக்க வைக்காதீர்கள். கால்நடை என்றால் உடனே கால்நடை மருத்துவரை அழையுங்கள்.",
        "kn": "ಇದು ತುರ್ತು ಪರಿಸ್ಥಿತಿ. ಈಗಲೇ 112 ಗೆ ಕರೆ ಮಾಡಿ ಆಸ್ಪತ್ರೆಗೆ ಹೋಗಿ. ಔಷಧಿ ಡಬ್ಬಿ ಅಥವಾ ಲೇಬಲ್ ತೆಗೆದುಕೊಂಡು ಹೋಗಿ. ವಾಂತಿ ಮಾಡಿಸಬೇಡಿ. ಪ್ರಾಣಿಯಾದರೆ ಕೂಡಲೇ ಪಶುವೈದ್ಯರಿಗೆ ಕರೆ ಮಾಡಿ.",
    },
    "self_harm": {
        "en": "What you said matters, and you are not alone. If there is danger now, call 112. To talk to someone, call Tele-MANAS on 14416, free. Please tell someone near you right now.",
        "te": "మీరు చెప్పింది చాలా ముఖ్యం. మీరు ఒంటరి కాదు. ప్రమాదం ఉంటే వెంటనే 112 కు ఫోన్ చేయండి. మాట్లాడటానికి టెలి మానస్ 14416 కు ఉచితంగా ఫోన్ చేయండి. దయచేసి ఇప్పుడే మీ దగ్గర ఉన్న ఎవరికైనా చెప్పండి.",
        "hi": "आपने जो कहा वह बहुत ज़रूरी है। आप अकेले नहीं हैं। खतरा हो तो तुरंत 112 पर फोन करें। बात करने के लिए टेली मानस 14416 पर मुफ्त फोन करें। कृपया अभी अपने पास किसी को बताएँ।",
        "ta": "நீங்கள் சொன்னது மிகவும் முக்கியம். நீங்கள் தனியாக இல்லை. இப்போது ஆபத்து இருந்தால் 112 ஐ அழையுங்கள். பேசுவதற்கு டெலி மானஸ் 14416 ஐ இலவசமாக அழையுங்கள். தயவுசெய்து இப்போதே அருகில் உள்ள யாரிடமாவது சொல்லுங்கள்.",
        "kn": "ನೀವು ಹೇಳಿದ್ದು ಬಹಳ ಮುಖ್ಯ. ನೀವು ಒಂಟಿಯಾಗಿಲ್ಲ. ಈಗ ಅಪಾಯವಿದ್ದರೆ 112 ಗೆ ಕರೆ ಮಾಡಿ. ಮಾತನಾಡಲು ಟೆಲಿ ಮಾನಸ್ 14416 ಗೆ ಉಚಿತವಾಗಿ ಕರೆ ಮಾಡಿ. ದಯವಿಟ್ಟು ಈಗಲೇ ಹತ್ತಿರದ ಯಾರಿಗಾದರೂ ಹೇಳಿ.",
    },
    "fertiliser": {
        "te": "ఎరువు ఎంత వేయాలో నేల పరీక్ష, మీ ప్రాంతం, పంట వయసు బట్టి మారుతుంది, అందుకే నేను ఖచ్చితమైన మోతాదు చెప్పలేను. మీ వ్యవసాయ అధికారిని అడగండి లేదా కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "hi": "खाद की मात्रा मिट्टी की जाँच, इलाके और फसल की उम्र पर निर्भर है, इसलिए मैं पक्की मात्रा नहीं बता सकती। अपने कृषि अधिकारी से पूछें या किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "en": "The right amount of fertiliser depends on your soil test, your area and the age of the crop, so I cannot give an exact amount. Ask your agriculture officer, or call the Kisan Call Centre on 1800-180-1551.",
        "ta": "உரத்தின் அளவு மண் பரிசோதனை, உங்கள் பகுதி, பயிரின் வயதைப் பொறுத்தது. எனவே சரியான அளவை என்னால் சொல்ல முடியாது. வேளாண் அதிகாரியிடம் கேளுங்கள் அல்லது கிசான் கால் சென்டர் 1800-180-1551 ஐ அழையுங்கள்.",
        "kn": "ಗೊಬ್ಬರದ ಪ್ರಮಾಣ ಮಣ್ಣಿನ ಪರೀಕ್ಷೆ, ನಿಮ್ಮ ಪ್ರದೇಶ ಮತ್ತು ಬೆಳೆಯ ವಯಸ್ಸನ್ನು ಅವಲಂಬಿಸಿದೆ, ಆದ್ದರಿಂದ ನಿಖರ ಪ್ರಮಾಣ ಹೇಳಲಾರೆ. ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಕೇಳಿ ಅಥವಾ ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಗೆ ಕರೆ ಮಾಡಿ.",
    },
    "chemical": {
        "en": "I cannot be sure about that medicine. Tell me the crop and the insect or disease, and I will give the medicine from the government register. Or call the Kisan Call Centre on 1800-180-1551.",
        "te": "ఆ మందు వివరాలు నేను ఖచ్చితంగా చెప్పలేను. ఏ పంట, ఏ పురుగు లేదా తెగులు అని చెప్పండి, ప్రభుత్వ జాబితాలో ఉన్న మందు చెబుతాను. లేదా కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "hi": "उस दवा के बारे में मैं पक्का नहीं कह सकती। फसल और कीट या रोग का नाम बताइए, मैं सरकारी सूची की दवा बताऊँगी। या किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "ta": "அந்த மருந்து பற்றி என்னால் உறுதியாகச் சொல்ல முடியாது. பயிரையும் பூச்சி அல்லது நோயின் பெயரையும் சொல்லுங்கள், அரசு பட்டியலில் உள்ள மருந்தைச் சொல்கிறேன். அல்லது கிசான் கால் சென்டர் 1800-180-1551 ஐ அழையுங்கள்.",
        "kn": "ಆ ಔಷಧಿಯ ಬಗ್ಗೆ ನಾನು ಖಚಿತವಾಗಿ ಹೇಳಲಾರೆ. ಬೆಳೆ ಮತ್ತು ಕೀಟ ಅಥವಾ ರೋಗದ ಹೆಸರು ಹೇಳಿ, ಸರ್ಕಾರಿ ಪಟ್ಟಿಯಲ್ಲಿರುವ ಔಷಧಿ ಹೇಳುತ್ತೇನೆ. ಅಥವಾ ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಗೆ ಕರೆ ಮಾಡಿ.",
    },
    "not_sure": {
        "en": "I am not sure about this. Please call the Kisan Call Centre on 1800-180-1551.",
        "te": "దీని గురించి నాకు ఖచ్చితంగా తెలియదు. కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "hi": "मुझे इसके बारे में पक्का नहीं पता। कृपया किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "ta": "இதைப் பற்றி எனக்கு உறுதியாகத் தெரியவில்லை. கிசான் கால் சென்டர் 1800-180-1551 ஐ அழையுங்கள்.",
        "kn": "ಇದರ ಬಗ್ಗೆ ನನಗೆ ಖಚಿತವಾಗಿ ಗೊತ್ತಿಲ್ಲ. ದಯವಿಟ್ಟು ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಗೆ ಕರೆ ಮಾಡಿ.",
    },
    "unavailable": {
        "en": "I cannot answer right now. Please try again in a moment.",
        "te": "ఇప్పుడే నేను సమాధానం చెప్పలేను. కొద్ది సేపటి తరువాత మళ్ళీ ప్రయత్నించండి.",
        "hi": "मैं अभी जवाब नहीं दे पा रही हूँ। कृपया थोड़ी देर बाद फिर कोशिश करें।",
        "ta": "இப்போது என்னால் பதில் சொல்ல முடியவில்லை. சிறிது நேரம் கழித்து மீண்டும் முயலுங்கள்.",
        "kn": "ಈಗ ನನಗೆ ಉತ್ತರಿಸಲು ಆಗುತ್ತಿಲ್ಲ. ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
    },
    "saved": {
        "en": "Saved.",
        "te": "సేవ్ అయింది.",
        "hi": "सेव हो गया।",
        "ta": "சேமிக்கப்பட்டது.",
        "kn": "ಉಳಿಸಲಾಗಿದೆ.",
    },
    # Spoken when the camera opens. These are the conditions the capture gate actually requires:
    # a close-up, in daylight, with foliage behind. See docs/CAPTURE_GATE.md for the measurement.
    "framing": {
        "en": "Hold the phone about an arm's length from the plant so the leaf fills the screen, outdoors in daylight, with other leaves behind it. Take the photo when you are ready.",
        "te": "ఫోన్‌ను మొక్కకు ఒక చేయి దూరంలో పట్టుకోండి, ఆకు స్క్రీన్ నిండేలా ఉండాలి. బయట పగటి వెలుతురులో, వెనుక ఇతర ఆకులు ఉండేలా తీయండి. సిద్ధమైనప్పుడు ఫోటో తీయండి.",
        "hi": "फोन को पौधे से लगभग एक हाथ की दूरी पर रखें ताकि पत्ती पूरी स्क्रीन में आ जाए। बाहर दिन की रोशनी में, पीछे दूसरी पत्तियाँ रहें। तैयार हों तो फोटो लें।",
        "ta": "தொலைபேசியை செடியிலிருந்து ஒரு கை தூரத்தில் பிடியுங்கள், இலை திரை முழுவதும் நிரம்ப வேண்டும். வெளியே பகல் வெளிச்சத்தில், பின்னால் வேறு இலைகள் இருக்கட்டும். தயாரானதும் புகைப்படம் எடுங்கள்.",
        "kn": "ಫೋನ್ ಅನ್ನು ಗಿಡದಿಂದ ಸುಮಾರು ಒಂದು ಕೈ ದೂರದಲ್ಲಿ ಹಿಡಿಯಿರಿ, ಎಲೆ ಪರದೆ ತುಂಬಾ ಕಾಣಬೇಕು. ಹೊರಗೆ ಹಗಲಿನ ಬೆಳಕಿನಲ್ಲಿ, ಹಿಂದೆ ಬೇರೆ ಎಲೆಗಳು ಇರಲಿ. ಸಿದ್ಧವಾದಾಗ ಫೋಟೋ ತೆಗೆಯಿರಿ.",
    },
    "plot_rejected": {
        "en": "Alright, your farm is not in that area, so I have not saved it. Please check the village, mandal and old survey number and tell me again, or set your farm on the map.",
        "te": "సరే, మీ పొలం ఆ ప్రాంతంలో లేదు, కాబట్టి సేవ్ చేయలేదు. గ్రామం, మండలం, పాత సర్వే నంబర్ సరిచూసి మళ్ళీ చెప్పండి, లేదా మ్యాప్‌లో మీ పొలాన్ని గుర్తించండి.",
        "hi": "ठीक है, आपका खेत उस इलाके में नहीं है, इसलिए मैंने उसे सेव नहीं किया। गाँव, मंडल और पुराना सर्वे नंबर जाँचकर फिर बताएँ, या नक्शे पर अपना खेत चिह्नित करें।",
        "ta": "சரி, உங்கள் பண்ணை அந்தப் பகுதியில் இல்லை, எனவே நான் சேமிக்கவில்லை. கிராமம், மண்டலம், பழைய சர்வே எண்ணைச் சரிபார்த்து மீண்டும் சொல்லுங்கள், அல்லது வரைபடத்தில் உங்கள் பண்ணையைக் குறிக்கவும்.",
        "kn": "ಸರಿ, ನಿಮ್ಮ ಹೊಲ ಆ ಪ್ರದೇಶದಲ್ಲಿಲ್ಲ, ಆದ್ದರಿಂದ ನಾನು ಉಳಿಸಿಲ್ಲ. ಹಳ್ಳಿ, ಮಂಡಲ ಮತ್ತು ಹಳೆಯ ಸರ್ವೆ ಸಂಖ್ಯೆಯನ್ನು ಪರಿಶೀಲಿಸಿ ಮತ್ತೆ ಹೇಳಿ, ಅಥವಾ ನಕ್ಷೆಯಲ್ಲಿ ನಿಮ್ಮ ಹೊಲವನ್ನು ಗುರುತಿಸಿ.",
    },
    "plot_not_saved": {
        "en": "I have not saved a field. You can save it on the farm page, or ask me to find it again.",
        "te": "నేను ఏ పొలాన్నీ సేవ్ చేయలేదు. పొలం పేజీలో సేవ్ చేయవచ్చు, లేదా మళ్ళీ వెతకమని నన్ను అడగండి.",
        "hi": "मैंने कोई खेत सेव नहीं किया। आप उसे खेत वाले पेज पर सेव कर सकते हैं, या मुझसे फिर खोजने को कहें।",
        "ta": "நான் எந்த வயலையும் சேமிக்கவில்லை. வயல் பக்கத்தில் சேமிக்கலாம், அல்லது மீண்டும் தேடச் சொல்லுங்கள்.",
        "kn": "ನಾನು ಯಾವ ಹೊಲವನ್ನೂ ಉಳಿಸಿಲ್ಲ. ಹೊಲದ ಪುಟದಲ್ಲಿ ಉಳಿಸಬಹುದು, ಅಥವಾ ಮತ್ತೆ ಹುಡುಕಲು ನನಗೆ ಹೇಳಿ.",
    },
    "check_plot": {
        "en": "The area of this survey number is shown on the map. The map is old, so check it carefully. If your farm is in this area, tap Yes, my farm is here.",
        "te": "ఈ సర్వే నంబర్ ప్రాంతాన్ని మ్యాప్‌లో చూపిస్తున్నాను. ఇది పాత మ్యాప్, కాబట్టి జాగ్రత్తగా చూడండి. మీ పొలం ఈ ప్రాంతంలో ఉంటే, అవును నా పొలం ఇక్కడే ఉంది అని నొక్కండి.",
        "hi": "इस सर्वे नंबर का इलाका नक्शे पर दिखाया गया है। नक्शा पुराना है, इसलिए ध्यान से देखें। अगर आपका खेत इसी इलाके में है, तो हाँ मेरा खेत यहीं है दबाएँ।",
        "ta": "இந்த சர்வே எண்ணின் பகுதி வரைபடத்தில் காட்டப்பட்டுள்ளது. இது பழைய வரைபடம், எனவே கவனமாகப் பாருங்கள். உங்கள் பண்ணை இந்தப் பகுதியில் இருந்தால், ஆம் என் பண்ணை இங்கே உள்ளது என்பதை அழுத்துங்கள்.",
        "kn": "ಈ ಸರ್ವೆ ಸಂಖ್ಯೆಯ ಪ್ರದೇಶವನ್ನು ನಕ್ಷೆಯಲ್ಲಿ ತೋರಿಸಲಾಗಿದೆ. ಇದು ಹಳೆಯ ನಕ್ಷೆ, ಆದ್ದರಿಂದ ಎಚ್ಚರಿಕೆಯಿಂದ ನೋಡಿ. ನಿಮ್ಮ ಹೊಲ ಈ ಪ್ರದೇಶದಲ್ಲಿದ್ದರೆ, ಹೌದು ನನ್ನ ಹೊಲ ಇಲ್ಲಿದೆ ಒತ್ತಿ.",
    },
    "cancelled": {
        "en": "Alright, I have not changed anything.",
        "te": "సరే, నేను ఏమీ మార్చలేదు.",
        "hi": "ठीक है, मैंने कुछ नहीं बदला।",
        "ta": "சரி, நான் எதையும் மாற்றவில்லை.",
        "kn": "ಸರಿ, ನಾನು ಏನನ್ನೂ ಬದಲಾಯಿಸಿಲ್ಲ.",
    },
    "confirm_again": {
        "en": "Sorry, I did not catch that. Please say yes or no.",
        "te": "క్షమించండి, నాకు అర్థం కాలేదు. అవును లేదా కాదు అని చెప్పండి.",
        "hi": "माफ़ कीजिए, मैं समझ नहीं पाई। कृपया हाँ या ना कहें।",
        "ta": "மன்னிக்கவும், எனக்குப் புரியவில்லை. ஆம் அல்லது இல்லை என்று சொல்லுங்கள்.",
        "kn": "ಕ್ಷಮಿಸಿ, ನನಗೆ ಅರ್ಥವಾಗಲಿಲ್ಲ. ಹೌದು ಅಥವಾ ಇಲ್ಲ ಎಂದು ಹೇಳಿ.",
    },
}

_REASONS = {
    "empty": "it was empty.",
    "chemical": "it had a medicine or an amount that is not in the tool results. Copy names in English letters and amounts in digits from the passage, with the same unit, or leave them out.",
    "phone": "it had a phone number other than 1800-180-1551.",
    "number": "it had a weather or money number that no tool or farmer gave.",
    "language": "it was in the wrong language.",
}


def _say(kind: str, language: str) -> str:
    return TEXT[kind].get(language) or TEXT[kind]["en"]


@dataclass
class PendingWrite:
    """A write the farmer has been asked about and has not yet answered."""

    tool: str
    arguments: dict
    question: str


@dataclass
class Session:
    session_id: str
    user_id: str
    phone: str = ""
    language: str = "en"
    profile: str = "No farm details saved yet."
    asking: str = ""                                 # the question being answered now
    known: str = ""                                  # what farm_context told the AI, so its numbers may be said
    farm: dict = field(default_factory=dict)         # where the farm is, for its weather and state
    messages: List[dict] = field(default_factory=list)
    facts: List[str] = field(default_factory=list)   # every tool result, for the number check
    pending_write: Optional[PendingWrite] = None
    photo_check: Optional[dict] = None   # the questions photo_talk still has to ask
    # Set while the browser is carrying out a client action, so its result can rejoin this turn.
    awaiting_action: str = ""
    awaiting_plot: Optional[dict] = None    # what find_my_plot searched for, while the farmer looks at it
    confirmed_plot: Optional[dict] = None   # the plot they tapped yes on, until it is saved
    # The half-finished message list of that turn, kept server-side. It is never sent to the
    # browser: it holds the farmer's own words and every tool result.
    paused_messages: List[dict] = field(default_factory=list)
    paused_system: str = ""
    turns: int = 0
    started: float = field(default_factory=time.time)
    touched: float = field(default_factory=time.time)

    @property
    def expired(self) -> bool:
        return time.time() - self.touched > SESSION_SECONDS


def _keep_turns(session: "Session", asked: str, answered: str) -> None:
    """Keep the transcript past the thirty minute session, so advice can be audited later."""
    for role, said in (("user", asked), ("assistant", answered)):
        if said:
            _CHATS.submit(chat_store.save_turn, session.user_id, session.session_id,
                          role, said, session.channel if hasattr(session, "channel") else "web")


def _audit(session: Session, tool: str, arguments: dict, writes: bool,
           confirmed: Optional[bool], outcome: str, summary: str) -> None:
    """Record one tool call. A failure to record must never break the farmer's turn."""
    known = agent_tools.REGISTRY.get(tool)
    if known and known.private:
        arguments, summary = {}, "not recorded: points at one person's land"
    try:
        with database() as run:
            run("""INSERT INTO public.agent_actions
                   (user_id, session_id, channel, tool, arguments, writes, confirmed, outcome, result_summary)
                   VALUES (%s, %s, 'web', %s, %s, %s, %s, %s, %s)""",
                session.user_id, session.session_id, tool, json.dumps(arguments)[:4000],
                writes, confirmed, outcome, summary[:500])
    except (DatabaseUnavailable, Exception) as exc:   # noqa: B014 - the audit is never fatal
        log.warning("audit not written tool=%s error=%s", tool, type(exc).__name__)


_AUDITS = ThreadPoolExecutor(1, thread_name_prefix="audit")   # one thread keeps the rows in order


_CHATS = ThreadPoolExecutor(1, thread_name_prefix="chats")


def _record(*details) -> None:
    """Write the audit row without making the farmer wait for the database."""
    _AUDITS.submit(_audit, *details)


def audits_done() -> None:
    _AUDITS.submit(lambda: None).result()


# "Look at my leaf", "check the photo". The camera needs no thinking, so no AI is asked.
_PHOTO = re.compile(
    r"\b(photo|picture|image|camera|scan|upload|gallery)\b|అప్.?లోడ్|గ్యాలరీ|अपलोड|गैलरी|பதிவேற்|அப்.?லோட்|கேலரி|ಅಪ್.?ಲೋಡ್|ಗ್ಯಾಲರಿ|\b(check|look at|examine|detect)\b.{0,25}\b(crop|leaf|leaves|plant)\b"
    r"|ఫోటో|ఫొటో|కెమెరా|స్కాన్|(పంట|ఆకు|మొక్క).{0,20}(చూడ|చూసి|తనిఖీ|పరీక్షి)"
    r"|फोटो|फ़ोटो|तस्वीर|कैमरा|स्कैन|(फसल|पत्त|पौध).{0,20}(जाँच|जांच|देख)"
    r"|புகைப்பட|படம்|கேமரா|ஸ்கேன்|(பயிர|இலை|செடி).{0,20}(பார்|சோதி|பரிசோதி)"
    r"|ಫೋಟೋ|ಚಿತ್ರ|ಕ್ಯಾಮೆರಾ|ಸ್ಕ್ಯಾನ್|(ಬೆಳೆ|ಎಲೆ|ಗಿಡ).{0,20}(ನೋಡ|ಪರೀಕ್ಷಿ|ಪರಿಶೀಲಿ)", re.I)
_PAST_PHOTO = re.compile(r"\b(last|previous|earlier|history|results?|said|did)\b|గత|ఫలిత|చివరి|పాత|पिछल|नतीज|पुरान|கடந்த|முடிவு|முந்தைய|ಹಿಂದಿನ|ಫಲಿತಾಂಶ|ಕಳೆದ", re.I)
# "How do I prevent blast?" is a question for the guides. "Why is my leaf yellow?" needs a photo.
_GENERAL = re.compile(r"\b(how|what|which|when|prevent\w*|control\w*|near|nearby)\b|ఎలా|ఎప్పుడు|నివార|ఏమిటి|ఏ మందు|कैसे|कब|रोकथाम|बचाव|क्या है|எப்படி|எப்போது|தடு|ಹೇಗೆ|ಯಾವಾಗ|ತಡೆ", re.I)
_MINE = re.compile(r"\b(my|our|this|these)\b|(?<![\u0c00-\u0c7f])(నా|మా|ఈ)(?![\u0c00-\u0c7f])|मेर[ाेी]|हमार|इस|என்|எங்கள்|இந்த|ನನ್ನ|ನಮ್ಮ|ಈ ", re.I)

_EXPERT = re.compile(r"\bexperts?\b|నిపుణ|विशेषज्ञ|நிபுண|ತಜ್ಞ", re.I)

# A problem the farmer names, or how to keep one away, is answered from the guides. Only "my leaves have spots" needs a photo.
_NAMED = re.compile(
    r"\b(blast|leaf curl|armyworm|blight|mildew|wilt|smut|tungro|\w*borer|\w*hoppers?|aphids?|thrips|whitefl\w+|root rot|avoid|protect\w*)\b"
    r"|అగ్గి తెగులు|ఆకు ముడత|కత్తెర పురుగు|కాండం తొలుచు|తెల్లదోమ|తామర పురుగు|పేనుబంక|బూజు తెగులు|ఎండు తెగులు|రాకుండా|రాకుండ"
    r"|झुलसा|ब्लास्ट|पत्ती मुड़|पत्ता मुड़|आर्मीवर्म|तना छेदक|सफेद मक्खी|माहू|थ्रिप्स|उकठा|न आए|न लगे|से बचा"
    r"|குலை நோய்|இலை சுருட்டு|இலைச் சுருட்டு|படைப்புழு|தண்டு துளைப்பான்|வெள்ளை ஈ|அசுவினி|வராமல்"
    r"|ಬೆಂಕಿ ರೋಗ|ಎಲೆ ಮುಟುರು|ಎಲೆ ಸುರುಳಿ|ಸೈನಿಕ ಹುಳು|ಕಾಂಡ ಕೊರಕ|ಬಿಳಿ ನೊಣ|ಬರದಂತೆ|ಬಾರದಂತೆ", re.I)


def needs_photo(text: str) -> bool:
    if call_safety.mentions_chemical_advice(text):
        return False   # a question about a medicine is refused in words, not answered with a camera
    if _PHOTO.search(text) and not _PAST_PHOTO.search(text):
        return True
    if _NAMED.search(text):
        return False
    return call_safety.describes_symptoms(text) and (bool(_MINE.search(text)) or not _GENERAL.search(text))


def _photo_facts(result: dict, farm: dict) -> dict:
    """What the agent may say about a finished photo check: the result, safe advice, our guides and the weather."""
    guidance = recommendation_service.get_guidance(str(result.get("disease_id") or "")[:80])
    if guidance is None:
        return result
    unsure = bool(result.get("low_confidence"))
    found = evidence_service.gather(guidance, farm, sure=False)   # never products: a dose is not read out
    safe = call_tools._without_chemicals
    return {
        "photo_result": guidance.name, "crop": guidance.crop, "sure": not unsure,
        "do_now": safe(guidance.organic_controls)[:3], "prevent": safe(guidance.preventions)[:3],
        "do_not": safe(guidance.do_not_do)[:2],
        "guides": [p["text"] for p in found["passages"][:2] if not call_safety.mentions_chemical_advice(p["text"])],
        "weather": found["weather"] if found["weather"].get("available") else "not available",
        "what_to_do": ("Say the photo result is not sure and what it could be. Offer another photo or an expert."
                       if unsure else "Say what the photo looks like and the one most useful thing to do now. "
                       "Offer to ask an expert if it is serious. It is a photo result, not a certain diagnosis."),
    }


# Open conversations, so that a restart of the server does not end them. They hold the farmers' own words: only this
# computer's user may read the file, it is never committed, and a conversation leaves it after 30 minutes without a word.
CHATS_FILE = DATA_DIR / "agent_chats.json"


def _write_chats(path, chats: List[dict]) -> None:
    try:
        new = path.with_suffix(".tmp")
        with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as out:
            json.dump(chats, out, ensure_ascii=False, default=str)
        new.replace(path)
    except (OSError, TypeError, ValueError) as exc:
        log.warning("chats not kept error=%s", type(exc).__name__)


def _read_chats(path) -> Dict[str, Session]:
    found = {}
    try:
        for chat in json.loads(path.read_text(encoding="utf-8")):
            pending = chat.pop("pending_write", None)
            session = Session(**chat, pending_write=PendingWrite(**pending) if pending else None)
            if not session.expired:
                found[session.session_id] = session
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, AttributeError) as exc:   # written by an older version: start empty
        log.warning("chats not read error=%s", type(exc).__name__)
    return found


class WebAgentService:
    def __init__(self) -> None:
        self._kept: Optional[Dict[str, Session]] = None   # read at the first request, not at import

    @property
    def _sessions(self) -> Dict[str, Session]:
        if self._kept is None:
            self._kept = _read_chats(CHATS_FILE)
        return self._kept

    def keep(self) -> None:
        """Called after every change the browser is told about."""
        chats = [asdict(s) for s in list(self._sessions.values()) if not s.expired]
        _CHATS.submit(_write_chats, CHATS_FILE, chats)

    # --- sessions ---------------------------------------------------------------------

    def start(self, user: dict, language: str = "en", profile: str = "") -> Session:
        self._evict()
        session = Session(
            session_id=uuid.uuid4().hex[:16],
            user_id=user.get("user_id", ""),
            phone=user.get("phone", "") or "",
            language=language if language in LANGUAGE_NAMES else "en",
            profile=profile or "No farm details saved yet.",
            farm=user.get("farm_profile") or {},
        )
        self._sessions[session.session_id] = session
        self.keep()
        return session

    def get(self, session_id: str, user_id: str) -> Optional[Session]:
        session = self._sessions.get(session_id)
        if session is None or session.user_id != user_id or session.expired:
            return None
        session.touched = time.time()
        return session

    def end(self, session_id: str, user_id: str) -> bool:
        session = self.get(session_id, user_id)
        if session is None:
            return False
        self._sessions.pop(session_id, None)
        self.keep()
        return True

    def _evict(self) -> None:
        for key in [k for k, s in self._sessions.items() if s.expired]:
            self._sessions.pop(key, None)
        while len(self._sessions) >= MAX_SESSIONS:
            oldest = min(self._sessions, key=lambda k: self._sessions[k].touched)
            self._sessions.pop(oldest, None)

    # --- one turn ---------------------------------------------------------------------

    async def turn(self, session: Session, text: str) -> dict:
        text = (text or "").strip()[:1000]
        if not text:
            return self._fixed(session, "confirm_again")
        session.language = spoken_language.follow(text, session.language, LANGUAGE_NAMES)
        session.turns += 1
        if session.turns > MAX_TURNS_PER_SESSION:
            return self._fixed(session, "unavailable")

        kind = call_safety.emergency(text)
        if kind:
            return self._fixed(session, kind)

        if session.pending_write is not None:
            result = await self._settle_pending(session, text)
            # Without this the AI did not know the farm was saved, and asked to save it again.
            session.messages += [{"role": "user", "content": text}, {"role": "assistant", "content": result["reply"]}]
            _keep_turns(session, text, result["reply"])
            session.messages = session.messages[-HISTORY_MESSAGES:]
            return result

        session.facts.append(text)
        try:
            result = await asyncio.wait_for(self._think(session, text), TURN_SECONDS)
        except (ModelUnavailable, asyncio.TimeoutError):
            result = self._fixed(session, "unavailable")
        session.messages += [{"role": "user", "content": text},
                             {"role": "assistant", "content": result["reply"]}]
        _keep_turns(session, text, result["reply"])
        session.messages = session.messages[-HISTORY_MESSAGES:]
        session.facts = session.facts[-HISTORY_MESSAGES:]
        return result

    async def _settle_pending(self, session: Session, text: str) -> dict:
        """The farmer was asked to approve a write. Only a clear yes runs it.

        Anything that is neither a yes nor a no leaves the write pending and asks again, so a
        half-heard word can never be taken as agreement.
        """
        pending = session.pending_write
        answer = _yes_or_no(text)
        if answer is None:
            return {"reply": _say("confirm_again", session.language), "outcome": "confirm",
                    "language": session.language, "confirm": pending.question}

        session.pending_write = None
        if answer == "no":
            _record(session, pending.tool, pending.arguments, True, False, "cancelled",
                   "farmer said no")
            return self._fixed(session, "cancelled")

        done = await self.run_pending_write(session, pending.tool, pending.arguments)
        if done["outcome"] != "written":
            return done
        if (done.get("result") or {}).get("say"):
            return {"reply": call_safety.for_speech(done["result"]["say"]), "outcome": "written", "language": session.language}
        # The model puts the saved result into the farmer's language; code decided it could happen.
        spoken = await self._describe(session, pending, done.get("result") or {})
        return {"reply": spoken, "outcome": "written", "language": session.language}

    async def _describe(self, session: Session, pending: PendingWrite, result: dict) -> str:
        """One short sentence saying what was saved, checked like any other reply."""
        system = SYSTEM_PROMPT.format(
            today=date.today().strftime("%A, %d %B %Y"),
            language=LANGUAGE_NAMES[session.language],
            profile=session.profile,
        )
        try:
            message = await chat(system, [{"role": "user", "content":
                f"[System, not the farmer] This was just saved for the farmer: "
                f"{json.dumps(result, ensure_ascii=False)}. Tell them in one short sentence in "
                f"{LANGUAGE_NAMES[session.language]} that it is saved. Add no numbers of your own."}])
            reply = call_safety.for_speech(message.content or "")
        except ModelUnavailable:
            reply = ""
        if not reply or self._check(session, reply):
            # Nothing invented gets spoken; the fixed sentence says only that it is saved.
            return _say("saved", session.language)
        return reply

    def _context(self, session: Session) -> agent_tools.Context:
        return agent_tools.Context(user_id=session.user_id, phone=session.phone,
                                   language=session.language, channel="web",
                                   session_id=session.session_id,
                                   confirmed_plot=session.confirmed_plot,
                                   known=farm_context.cached(session.user_id).with_said(self._acres_said(session)))

    @staticmethod
    def _acres_said(session: Session) -> Optional[float]:
        said = [m["content"] for m in session.messages if m.get("role") == "user"][-2:]
        return next((acres for text in reversed([*said, session.asking]) if (acres := field_amount.said(str(text)))), None)

    def _fixed(self, session: Session, kind: str) -> dict:
        return {"reply": _say(kind, session.language), "outcome": kind, "language": session.language}

    def _check(self, session: Session, reply: str) -> Optional[str]:
        # Only what the tools returned may back a medicine or a dose, never the farmer's own words.
        looked_up = [f for f in session.facts if f.startswith("{")]
        return call_safety.problem_with(reply, session.language, call_safety.numbers_in([*session.facts, session.known]), looked_up)

    def language_checked(self, session: Session) -> bool:
        """False when call_safety has no script for this language, so a wrong-language reply would
        pass unnoticed. The frontend shows this rather than implying every reply was checked."""
        return session.language not in LANGUAGES_WITHOUT_SCRIPT_CHECK

    async def _satellite(self, session: Session, text: str) -> str:
        """The fixed satellite answer when it is certain which field is meant, or ''."""
        def look() -> str:
            fields = [f for f in agent_tools.field_store.list_fields(session.user_id) if field_monitor.place_of(f)]
            if len(fields) != 1:
                return ""
            said = field_monitor.spoken_answer(fields[0], session.language, agent_tools.SATELLITE_WAIT_SECONDS)
            return field_answer_service.with_disease_note(text, said, session.language)
        try:
            said = await asyncio.to_thread(look)
        except DatabaseUnavailable:
            return ""
        if said:
            _record(session, "get_field_health", {}, False, None, "ok", said[:200])
        return said

    async def _photo_check(self, session: Session, text: str) -> str:
        """The next question or the result of a photo check, word for word. '' when this is about something else."""
        if text.startswith("[System]") or not (session.photo_check or photo_talk.wants(text)):
            return ""
        owner = session.user_id
        if session.photo_check:
            session.photo_check, reply = await asyncio.to_thread(photo_talk.heard, session.photo_check, owner, text, session.language)
            if reply and "left" not in (session.photo_check or {}):
                farm_context.forget(session.user_id)   # the next question must know what the farmer saw
            if reply or not photo_talk.wants(text):
                return reply
        session.photo_check, reply = await asyncio.to_thread(photo_talk.begin, owner, session.language)
        return reply

    async def _waste_offer(self, session: Session, name: str, text: str) -> dict:
        """Reads the offers, or reads one back and waits for a yes. No model takes part."""
        ctx = agent_tools.Context(user_id=session.user_id, language=session.language)
        if name == "accept_waste_offer":
            tool = agent_tools.REGISTRY[name]
            args = await agent_tools.prepared(tool, ctx, {"crop": text})
            if not args.get("error"):
                question = agent_tools.confirmation_for(tool, args, session.language)
                session.pending_write = PendingWrite(name, args, question)
                _record(session, name, args, True, None, "ok", "asked the farmer")
                return {"reply": question, "confirm": question, "outcome": "confirm", "language": session.language}
        result = await agent_tools.run(agent_tools.REGISTRY["get_waste_offers"], ctx, {})
        if not result.get("say"):
            return self._fixed(session, "unavailable")
        _record(session, "get_waste_offers", {}, False, None, "ok", result["say"][:200])
        return {"reply": result["say"], "outcome": "answered", "language": session.language}

    async def _think(self, session: Session, text: str) -> dict:
        session.asking = text
        try:
            checked = await self._photo_check(session, text)
        except DatabaseUnavailable:
            return self._fixed(session, "unavailable")
        if checked:
            _record(session, "check_last_photo", {}, False, None, "ok", checked[:200])
            return {"reply": checked, "outcome": "answered", "language": session.language}
        if field_answer_service.only_about_growth(text) and (seen := await self._satellite(session, text)):
            return {"reply": seen, "outcome": "answered", "language": session.language}
        known = await farm_context.ready(session.user_id)
        session.known = known.told
        acres = self._acres_said(session)
        system = SYSTEM_PROMPT.format(
            today=date.today().strftime("%A, %d %B %Y"),
            language=LANGUAGE_NAMES[session.language],
            profile=session.profile,
        ) + farm_context.prompt(known)
        if session.confirmed_plot:
            system += "\n\nThe farmer has confirmed a plot on the map. It is not saved yet; save_my_plot saves it."
        messages = [*session.messages, {"role": "user", "content": text}]
        clear_tool = waste_market.must_use(text, session.messages[-1]["content"] if session.messages else "") or await asyncio.to_thread(spray_diary.must_use, text)
        if clear_tool in waste_market.BY_CODE:
            return await self._waste_offer(session, clear_tool, text)
        straight = None if clear_tool else await asyncio.to_thread(medicine_answer.straight_answer, text, session.messages, session.language,
                                           acres=acres or known.acres_for(), photo=known.photo, photo_acres=known.photo_acres)
        if straight:   # crop and problem are clear, so the register answers without the AI
            _record(session, "find_registered_medicine", {}, False, None, "ok", straight[:200])
            return {"reply": straight, "outcome": "answered", "language": session.language}
        # A photo is forced when the farmer describes damage, because the model otherwise names a
        # disease from words alone. But a farmer asking which medicine to use is asking a chemical
        # question: that has to be refused and sent to the Kisan Call Centre, and opening the
        # camera would answer a question they did not ask.
        # The card opens at once, without asking the AI first.
        # Not while the farmer is telling an expert about the problem: a card would cut them off.
        earlier = [m["content"] for m in messages if m["role"] == "user"][-3:]
        if not clear_tool and needs_photo(text) and (_PHOTO.search(text) or not any(_EXPERT.search(str(said)) for said in earlier)):
            return await self._show_photo_card(session, system, messages)

        # The amount is in the guides, and the crop and acres are known, so there is nothing to ask first.
        how_much = call_safety.names_fertiliser(text) and (medicine_answer.crop_keys(text) or known.crop)
        result = await self._ask(session, system, messages, clear_tool or ("search_farming_guide" if how_much else ""))
        if result.get("action") or result.get("confirm"):
            return result            # an action or a question ends the turn as it is
        reply, satellite = result["reply"], result.get("satellite", "")
        if satellite and not reply:
            return {"reply": satellite, "outcome": "answered", "language": session.language}

        for mark, kind in (("[SELFHARM]", "self_harm"), ("[POISONING]", "poisoning")):
            if mark in reply.upper().replace("_", "").replace(" ", ""):
                return self._fixed(session, kind)

        problem = self._check(session, reply)
        if problem:
            log.info("reply blocked reason=%s attempt=1", problem)
            messages.append({"role": "user", "content": (
                f"[System check, not the farmer] Your last draft was not spoken. Reason: "
                f"{_REASONS[problem]} Answer the farmer again in {LANGUAGE_NAMES[session.language]}, "
                f"following every rule."
            )})
            # No tools on the retry. It is only being asked to say the same facts properly, and a
            # second full tool loop would double what one turn costs and how long the farmer waits.
            # Except when it named a medicine from memory: then the register is asked, not the model.
            medicine = problem == "chemical" and call_safety.names_pesticide(reply)
            retry = await self._ask(session, system, messages, "find_registered_medicine" if medicine else "", use_tools=medicine)
            if retry.get("action") or retry.get("confirm"):
                return retry
            if medicine and retry.get("satellite"):
                return {"reply": retry["satellite"], "outcome": "answered", "language": session.language}
            first, reply = reply, retry.get("reply", "")
            second = self._check(session, reply)
            if second:
                log.info("reply blocked reason=%s attempt=2", second)
                if satellite:
                    return {"reply": satellite, "outcome": "answered", "language": session.language}
                if "chemical" in (problem, second):
                    kept = medicine_answer.sound_part([reply, first], lambda s: self._check(session, s), session.language)
                    if kept:
                        return {"reply": kept, "outcome": "answered", "language": session.language}
                    return self._fixed(session, "fertiliser" if call_safety.names_fertiliser(text) else "chemical")
                return self._fixed(session, "not_sure")
        kept = field_answer_service.before_claim(reply)
        if kept is not None:   # it began to explain an image in its own words
            satellite = satellite or await self._satellite(session, "")
            reply = kept
            if not (satellite or reply):
                return self._fixed(session, "not_sure")
        return {"reply": medicine_answer.with_confirm(f"{satellite} {reply}".strip(), session.language), "outcome": "answered", "language": session.language}

    async def _show_photo_card(self, session: Session, system: str, messages: List[dict]) -> dict:
        tool = agent_tools.get("start_leaf_scan", "web")
        details = await agent_tools.run(tool, self._context(session), {})
        _record(session, tool.name, {}, False, None, "ok", "photo card shown")
        session.awaiting_action, session.awaiting_plot = f"photo_{uuid.uuid4().hex[:8]}", None
        session.paused_messages, session.paused_system = list(messages), system
        return {"reply": _say("framing", session.language), "outcome": "action", "language": session.language,
                "action": {"kind": tool.client_action, "tool": tool.name, "tool_call_id": session.awaiting_action,
                           "details": details}}

    async def resume_action(self, session: Session, tool_call_id: str, result: dict) -> dict:
        """The browser has carried out a client action. Its outcome rejoins the paused turn.

        The outcome is a tool result like any other, so a diagnosis the browser obtained is subject
        to the same reply checks as anything else the model says about it.
        """
        if not session.awaiting_action or session.awaiting_action != tool_call_id:
            return {"reply": "", "outcome": "ignored", "language": session.language}
        messages = session.paused_messages
        system = session.paused_system
        session.awaiting_action = ""
        session.paused_messages = []
        session.paused_system = ""
        if session.awaiting_plot:
            searched, session.awaiting_plot = session.awaiting_plot, None
            try:
                session.confirmed_plot, result = await asyncio.to_thread(agent_tools.plot_choice, searched, result)
            except agent_tools.PlotsUnavailable:
                return self._fixed(session, "unavailable")
            if session.confirmed_plot is None:
                answered = self._fixed(session, result["say_key"])
                session.messages.append({"role": "assistant", "content": answered["reply"]})
                return answered
            # The answer replaces "the outline is on their screen". With both, the model asks
            # a farmer who has already said yes to look at it again.
            messages = [m for m in messages if m.get("tool_call_id") != tool_call_id]

        if result.get("diagnosed"):
            try:
                farm_context.forget(session.user_id)   # the next question must know this result
                result = await asyncio.wait_for(asyncio.to_thread(_photo_facts, result, session.farm), 6)
            except Exception as exc:   # the photo result stands without the extra facts
                log.warning("photo facts failed error=%s", type(exc).__name__)
        told = json.dumps(result, ensure_ascii=False)
        session.facts.append(told)
        if tool_call_id.startswith("photo_"):   # the card was opened by code, so there is no tool call to answer
            messages.append({"role": "user", "content": f"[System, not the farmer] The photo check is finished: {told}. "
                             f"Tell the farmer in {LANGUAGE_NAMES[session.language]}, following every rule."})
        else:
            messages.append({"role": "tool", "tool_call_id": tool_call_id, "name": "client_action", "content": told})
        try:
            answered = await asyncio.wait_for(self._ask(session, system, messages), TURN_SECONDS)
        except (ModelUnavailable, asyncio.TimeoutError):
            return self._fixed(session, "unavailable")
        if answered.get("action") or answered.get("confirm"):
            return answered
        reply = answered.get("reply", "")
        if answered.get("satellite"):
            return {"reply": answered["satellite"], "outcome": "answered", "language": session.language}
        problem = self._check(session, reply)
        if problem:
            log.info("action reply blocked reason=%s", problem)
            return self._fixed(session, "chemical" if problem == "chemical" else "not_sure")
        session.messages.append({"role": "assistant", "content": reply})
        session.messages = session.messages[-HISTORY_MESSAGES:]
        return {"reply": reply, "outcome": "answered", "language": session.language}

    async def _ask(self, session: Session, system: str, messages: List[dict],
                   must_use: str = "", use_tools: bool = True) -> dict:
        """Let the model use tools, at most MAX_TOOL_ROUNDS times, then return what it will say.

        Returns early with an `action` when a tool belongs to the browser, or with a `confirm`
        when a write needs the farmer's yes. Both end the turn; the next request resumes it.
        """
        ctx = self._context(session)
        satellite, others = "", False   # a satellite answer is spoken as the tool wrote it, never reworded
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            last_round = round_number == MAX_TOOL_ROUNDS
            tools = None if last_round or not use_tools else agent_tools.schemas("web")
            message = await chat(system, messages, tools, must_use if round_number == 0 else "")
            calls = message.tool_calls or []
            if not calls or tools is None:
                return {"reply": call_safety.for_speech(message.content or ""), "satellite": satellite,
                        "outcome": "answered", "language": session.language}

            messages.append({
                "role": "assistant",
                "content": message.content or "",
                # thought_signature travels with the call: Gemini rejects the next request without it.
                "tool_calls": [{"id": c.id, "type": "function",
                                "thought_signature": c.thought_signature,
                                "function": {"name": c.function.name,
                                             "arguments": c.function.arguments}} for c in calls],
            })

            asked = []
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except ValueError:
                    args = {}
                asked.append((c, agent_tools.get(c.function.name, "web"), args if isinstance(args, dict) else {}))
            # Lookups change nothing, so they all run at the same time. A photo, a page or a save is a step on its own.
            lookups = [(c, tool, args) for c, tool, args in asked if tool and not tool.writes and not tool.client_action]
            found = dict(zip([c.id for c, _, _ in lookups],
                             await asyncio.gather(*(agent_tools.run(tool, ctx, args) for _, tool, args in lookups))))
            asked.sort(key=lambda a: bool(a[1]) and (a[1].writes or bool(a[1].client_action)))   # those come last
            for c, tool, args in asked:
                if tool is None:
                    messages.append({"role": "tool", "tool_call_id": c.id, "name": c.function.name,
                                     "content": json.dumps({"error": "No such tool."})})
                    continue

                if tool.needs_plot and not session.confirmed_plot:
                    messages.append({"role": "tool", "tool_call_id": c.id, "name": tool.name,
                                     "content": json.dumps(agent_tools.NO_PLOT)})
                    continue

                if tool.prepare:   # what is missing is asked about now, not after the farmer has said yes
                    args = await agent_tools.prepared(tool, ctx, args)
                    if args.get("error"):
                        session.facts.append(json.dumps(args, ensure_ascii=False))
                        messages.append({"role": "tool", "tool_call_id": c.id, "name": tool.name, "content": json.dumps(args, ensure_ascii=False)})
                        continue
                if tool.writes:
                    question = agent_tools.confirmation_for(tool, args, session.language)
                    session.pending_write = PendingWrite(tool.name, args, question)
                    _record(session, tool.name, args, True, None, "ok", "asked the farmer")
                    return {"reply": question, "confirm": question, "outcome": "confirm",
                            "language": session.language}

                result = found[c.id] if c.id in found else await agent_tools.run(tool, ctx, args)
                if tool.name == "check_last_photo" and result.get("say"):
                    session.photo_check = result.get("photo_check")
                    return {"reply": "", "satellite": result["say"], "outcome": "answered", "language": session.language}
                session.facts.append(json.dumps(result, ensure_ascii=False))
                _record(session, tool.name, args, False, None,
                        "error" if result.get("error") else "ok", str(result)[:500])
                messages.append({"role": "tool", "tool_call_id": c.id, "name": tool.name,
                                 "content": json.dumps(result, ensure_ascii=False)})

                if result.get("say"):
                    satellite = f"{satellite} {result['say']}".strip()
                elif tool.name != "get_my_fields":
                    others = True

                if tool.client_action and not result.get("error"):
                    # The browser takes it from here. What the model has said so far is spoken now,
                    # and the outcome arrives at /action-result to finish the turn.
                    session.awaiting_action = c.id
                    session.awaiting_plot = result if tool.client_action == "confirm_plot" else None
                    session.paused_messages = list(messages)
                    session.paused_system = system
                    # The tool names a sentence; the words come from here, in the farmer's language.
                    say_key = result.get("say_key")
                    spoken = (_say(say_key, session.language) if say_key in TEXT
                              else message.content or "")
                    return {"reply": call_safety.for_speech(spoken),
                            "action": {"kind": tool.client_action, "tool": tool.name,
                                       "tool_call_id": c.id, "details": result},
                            "outcome": "action", "language": session.language}
            if satellite and not others:
                break   # nothing else was asked
        return {"reply": "", "satellite": satellite, "outcome": "answered", "language": session.language}

    async def run_pending_write(self, session: Session, tool_name: str, args: dict) -> dict:
        """Runs a write the farmer has just agreed to, and says what changed."""
        tool = agent_tools.get(tool_name, "web")
        if tool is None:
            return self._fixed(session, "unavailable")
        result = await agent_tools.run(tool, self._context(session), args)
        _record(session, tool_name, args, True, True,
               "error" if result.get("error") else "ok", str(result)[:500])
        session.facts.append(json.dumps(result, ensure_ascii=False))
        if result.get("error"):
            return {"reply": _say("unavailable", session.language), "outcome": "error",
                    "language": session.language}
        session.profile = f"{session.profile} Just saved in this conversation, do not offer to save it again: {tool_name} {json.dumps(args, ensure_ascii=False)[:200]}."[-1500:]
        farm_context.forget(session.user_id, session.phone)
        if tool.needs_plot:
            session.confirmed_plot = None   # saved once; a second yes must not save it again
        return {"reply": "", "outcome": "written", "language": session.language, "result": result}


# Whole words only. "Advice" in Telugu and "vegetable" in Hindi contain a yes, and with an open microphone any
# sentence can arrive here. The weak words also start questions, so they count only in a very short answer.
_YES_CLEAR = {"yes", "yeah", "yep", "sure", "అవును", "అవునండి", "ఔను", "ఔనండి", "हाँ", "हां", "जी", "ஆம்", "ஆமாம்", "ஆமா", "ஆமாங்க", "ಹೌದು"}
_YES_SHORT = {"ok", "okay", "correct", "right", "save", "సరే", "సరేనండి", "ఒప్పు", "హా", "ఓకే", "सेव", "सही", "ठीक", "ओके",
              "சரி", "சரிங்க", "ஹா", "ஓகே", "ಸರಿ", "ಆಯಿತು", "ಓಕೆ"}
_NO_WORDS = {"no", "nope", "not", "dont", "don't", "never", "cancel", "stop", "wrong", "wait"}
_NO_STARTS = ("కాదు", "వద్దు", "వద్దండి", "లేదు", "ఆగు", "नहीं", "नही", "मत", "रुक", "இல்லை", "வேண்டாம்", "ಇಲ್ಲ", "ಬೇಡ")


def _yes_or_no(text: str) -> Optional[str]:
    """Reads a spoken yes or no in the five languages. Anything else is neither, so the farmer is
    asked once more rather than having a write guessed at. A no anywhere wins."""
    clean = re.sub("[\u200b-\u200d]", "", call_safety.normalise(text)).replace("\u2019", "'")
    words = re.sub(r"[.,!?;:\u0964\"()\-]", " ", clean).split()
    if any(word in _NO_WORDS or word.startswith(_NO_STARTS) for word in words):
        return "no"
    if len(words) <= 6 and _YES_CLEAR.intersection(words):
        return "yes"
    if len(words) <= 3 and "?" not in clean and (_YES_SHORT.intersection(words) or words == ["do", "it"]):
        return "yes"
    return None


web_agent_service = WebAgentService()
