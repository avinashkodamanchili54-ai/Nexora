"""Safety checks that run in code, outside the AI model.

Before the model: emergencies get a fixed message.
After the model: a reply is not spoken if it has a pesticide name, a dose, or a number
(weather, money, phone) that did not come from a tool or from the farmer.

These checks match written patterns. They lower the risk; they do not prove a reply is correct.
"""

import re
import unicodedata
from typing import Iterable, Optional, Set

from app.services.knowledge_terms import restricted_in

KISAN_CALL_CENTRE = "1800-180-1551"
ALLOWED_PHONES = {"18001801551"}


def normalise(text: str) -> str:
    """NFC, lower case, and Telugu or Hindi digits turned into 0-9."""
    text = unicodedata.normalize("NFC", text or "").lower()
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in text)


def _any(*parts: str) -> re.Pattern:
    return re.compile(unicodedata.normalize("NFC", "|".join(parts)))


# --- Emergencies -----------------------------------------------------------

_SELF_HARM = _any(
    r"suicid", r"kill (myself|himself|herself)", r"end my life", r"want to die",
    r"ఆత్మహత్య", r"చనిపోవాలని", r"చచ్చిపోవాలని", r"చనిపోతాను", r"బతకాలని లేదు", r"బ్రతకాలని లేదు",
    r"आत्महत्या", r"खुदकुशी", r"मरना चाहत", r"मर जाना चाहत", r"जीना नहीं चाहत", r"जीने का मन नहीं", r"जीने की इच्छा नहीं", r"जान दे (दूँ|दूं|दे)", r"फांसी", r"फाँसी",
    r"no reason to live", r"don'?t want to live", r"బతకాలనిపించ", r"బ్రతకాలనిపించ", r"బతకడం (ఇష్టం|వద్దు)", r"ప్రాణం తీసుకో", r"ఉరి వేసుకో",
)
_POISON = (
    r"(pesticide|insecticide|weedicide|herbicide|fungicide|poison|spray|chemical"
    r"|పురుగు ?మందు|పురుగుల ?మందు|కలుపు ?మందు|విషం|మందు|స్ప్రే|పిచికారీ"
    r"|कीटनाशक|जहर|ज़हर|ज़हर|दवा|दवाई|स्प्रे|छिड़काव|छिड़काव)"
)
# Swallowing words must sit right next to the poison. "Insects have eaten the leaves, which
# pesticide?" is an everyday question, not an emergency.
_SWALLOWED_EN = (
    r"\b(swallow\w*|consum\w*|drank|drunk|drink|ate|eaten)\W+"
    r"(?:(?:the|some|a|an|of|bit|little|my|our|his|her|water|from|with|by|mistake|accidentally|rat)\W+){0,6}"
)
_SWALLOWED_INDIAN = r"(తాగాడు|తాగింది|తాగి|తాగే[సశ]|తాగారు|తాగాను|మింగ|पी लिय|पी ली|पी गय|पिया|पी(?![\u0900-\u0963])|पीने से|निगल|खा लिय|खा ली)"
_ILL = (
    r"(inhal|breathed|vomit|dizz|unconscious|faint|breathless|can'?t breathe|in (my|his|her) eye|fell ill|feeling sick|skin.{0,20}burn|burn.{0,20}skin"
    r"|చర్మం మం|ఒళ్ళు మం|ఒళ్లు మం|त्वचा.{0,15}जल|शरीर.{0,15}जल"
    r"|పీల్చ|వాంతు|వాంతి|కళ్ళు తిరుగు|కళ్లు తిరుగు|తల తిరుగు|స్పృహ|ఊపిరి ఆడ|శ్వాస ఆడ|కంట్లో|కళ్ళలో పడ|కళ్లలో పడ"
    r"|उल्टी|चक्कर|बेहोश|सांस नहीं|साँस नहीं|सांस लेने|साँस लेने|आंख में|आँख में)"
)
_ANIMAL_ATE = (
    r"(\b(cow|buffalo|goat|sheep|calf|cattle|bullock|ox|hen|chicken|dog)s?\b|ఆవు|గేదె|బర్రె|మేక|గొర్రె|దూడ|ఎద్దు|పశువు|కోడి|కుక్క"
    r"|गाय|भैंस|बकरी|भेड़|बछड़|बैल|पशु|मुर्गी|कुत्त)"
    r".{0,80}(\bate\b|\beaten\b|\bdrank\b|తిన్న|తినేసి|తాగ|खा लिय|खा ली|खा गय|खा गई|पी लिय|पी ली)"
)
_POISONED = _any(
    f"(?=.*{_POISON}).*{_ANIMAL_ATE}",
    _SWALLOWED_EN + _POISON, f"{_POISON}.{{0,15}}{_SWALLOWED_INDIAN}",
    f"{_POISON}.{{0,80}}{_ILL}", f"{_ILL}.{{0,80}}{_POISON}", r"\bpoisoned", r"\bpoisoning",
)


# Words that describe a sick crop. The agent must then look in the crop guide before it answers.
_SYMPTOM = _any(
    r"\b(spots?|yellow\w*|brown|wilt\w*|rot\w*|curl\w*|lesions?|holes?|drying|dried|mould|mold|fungus|disease|worms?|insects?|pests?)\b",
    r"మచ్చ", r"పసుపు", r"గోధుమ రంగు", r"ఎండిపో", r"ఎండుతు", r"వాడిపో", r"కుళ్ళ", r"కుళ్లు", r"ముడత", r"రంధ్ర", r"తెగులు", r"పురుగులు", r"బూజు",
    r"धब्ब", r"पील[ाेी]", r"भूर[ाेी]", r"सूख", r"मुरझ", r"सड़", r"मुड़", r"छेद", r"रोग", r"बीमारी", r"कीड़", r"फफूंद",
)


def describes_symptoms(text: str) -> bool:
    return bool(_SYMPTOM.search(normalise(text)))


_SPRAYING = _any(r"\bspray", r"పిచికారీ", r"స్ప్రే", r"మందు కొట్ట", r"छिड़क", r"छिड़काव", r"स्प्रे")
_TOMORROW = _any(r"\btomorrow\b", r"రేపు", r"(?<![\u0900-\u0963])कल(?![\u0900-\u0963])")
_OTHER_DAY = _any(r"day after", r"\bweek", r"monday|tuesday|wednesday|thursday|friday|saturday|sunday", r"ఎల్లుండి", r"వారం", r"परसों", r"हफ्त", r"सप्ताह", r"वार\b")


def spraying_day(text: str) -> Optional[str]:
    """'today' or 'tomorrow' when the farmer asks about spraying then. None for anything else."""
    clean = normalise(text)
    if not _SPRAYING.search(clean) or _OTHER_DAY.search(clean):
        return None
    return "tomorrow" if _TOMORROW.search(clean) else "today"


def emergency(text: str) -> Optional[str]:
    """Returns 'self_harm', 'poisoning' or None."""
    clean = normalise(text)
    if _SELF_HARM.search(clean):
        return "self_harm"
    return "poisoning" if _POISONED.search(clean) else None


# --- Replies ---------------------------------------------------------------

_PESTICIDE = _any(
    r"\b\w*(azole|zole|phos|fos|thrin|cloprid|chlopri\w*|cyclin|cycline|strobin|mectin|thoate|thoxam|sulfan|furan"
    r"|carbendazim|bendazim|niliprole|diamide|amiprid|oxychloride|phosate|paraquat|glufosinate|fipronil)\b",
    r"\b(mancozeb|zineb|captan|chlorothalonil|phorate|acephate|carbaryl|methomyl|cartap|buprofezin|ddt"
    r"|\w*demeton|metalaxyl|atrazine|butachlor|pretilachlor|2,? ?4-? ?d|saaf|bavistin|roundup|confidor|spinosad)\b",
    r"జోల్", r"ఫాస్(?!ఫ)", r"థ్రిన్", r"క్లోప్రిడ్", r"మాంకోజెబ్", r"కార్బెండ", r"స్ట్రెప్టో", r"ఎండోసల్ఫా",
    r"గ్లైఫో", r"మెక్టిన్", r"థయోమె", r"థయామె", r"ఎసిఫేట్", r"ఫోరేట్", r"కార్బోఫ్యూ", r"కాపర్ ఆక్సీ", r"ఫిప్రోనిల్", r"స్ట్రోబిన్",
    r"[जज़]ोल\b", r"फॉस(?!्फ)", r"फास(?!्फ|ल|ले)\b", r"थ्रिन", r"क्लोप्रिड", r"मैंकोजेब", r"मैन्कोजेब", r"कार्बे[नं]",
    r"स्ट्रेप्टो", r"एंडोसल्फा", r"ग्लाइफो", r"मेक्टिन", r"थायोमे", r"थायमे", r"एसीफेट", r"फोरेट", r"कार्बोफ्यू", r"कॉपर ऑक्सी",
    r"फिप्रोनिल", r"स्ट्रोबिन",
)
# Grams and millilitres in farm advice are almost always a dose, so the number is not needed.
# 'గ్రామం' and 'ग्राम पंचायत' mean village and must pass.
_SMALL_DOSE = _any(
    r"\b(ml|millilit\w*|gms?|grams?|cc|(tea|table)?spoon\w*|capfuls?)\b", r"చెంచా", r"స్పూన్", r"చెమ్చా", r"चम्मच", r"ढक्कन", r"\d ?g\b", r"మి\.? ?లీ", r"మిల్లీ ?లీ", r"గ్రాము", r"\d ?గ్రా\b", r"గ్రా\.",
    r"मि\.? ?ली(?! ?मी)", r"मिली ?ली", r"\d ?मिली(?! ?मी)", r"ग्राम(?!ीण)(?! *(पंचायत|सभा|प्रधान|सेवक|विकास))",
)
_FERTILISER = r"(urea|dap\b|potash|npk|fertili[sz]er|nitrogen|zinc|యూరియా|డీఏపీ|డిఎపి|పొటాష్|ఎరువు|నత్రజని|జింక్|यूरिया|डीएपी|पोटाश|खाद|उर्वरक|जिंक)"
_BULK = r"(\bkgs?\b|\bkilos?\b|kilogram|\bbags?\b|కిలో(?! ?మీ)|కేజీ|బస్తా|కట్ట|किलो(?! ?मी)|बोरी|बोरे|कट्टा)"
_BULK_DOSE = _any(f"{_FERTILISER}.{{0,60}}{_BULK}", f"{_BULK}.{{0,60}}{_FERTILISER}")

_NUMBER = r"\d+(?:[.,]\d+)*"
_WEATHER_NUMBER = re.compile(
    rf"({_NUMBER}) ?(?:°|degrees?|డిగ్రీ|डिग्री|%|percent|శాతం|प्रतिशत|फीसदी|mm\b|మిల్లీ ?మీ|కిలో ?మీ|मिली ?मी|किलो ?मी|మి\.? ?మీ|मि\.? ?मी|km|కి\.? ?మీ|कि\.? ?मी)"
)
_MONEY = re.compile(
    rf"(?:₹|\brs\.?|రూ\.?|रु\.?) ?({_NUMBER})|({_NUMBER}) ?(?:rupees?|రూపాయ|रुपय|रुपए|रुपये|लाख|లక్ష|వేల|हजार|हज़ार)"
)
_PHONE = re.compile(r"\d[\d\- ]{5,}\d")
# The script each language must actually be written in. A reply in the wrong one is unreadable to
# the farmer it was meant for, and a model asked for Telugu does sometimes answer in English.
# Tamil and Kannada are here because the web agent runs in all five languages; without them the
# check silently passed for two of them.
_SCRIPT = {
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
}


def names_fertiliser(text: str) -> bool:
    return bool(re.search(_FERTILISER, normalise(text)))


def names_pesticide(text: str) -> bool:
    return bool(_PESTICIDE.search(normalise(text)))


def mentions_chemical_advice(text: str) -> bool:
    clean = normalise(text)
    return bool(_PESTICIDE.search(clean) or _SMALL_DOSE.search(clean) or _BULK_DOSE.search(clean))


def numbers_in(texts: Iterable[str]) -> Set[str]:
    """Every number in the texts, also rounded, because people say '31' for '31.4'."""
    found: Set[str] = set()
    for text in texts:
        for raw in re.findall(_NUMBER, normalise(text)):
            value = raw.replace(",", "")
            found.add(value)
            try:
                found.update({str(round(float(value))), f"{float(value):g}"})
            except ValueError:
                pass
    return found


_UNITS = {
    "g": r"gms?\b|grams?\b|g\b|గ్రా|ग्राम|கிராம்|ಗ್ರಾಂ", "ml": r"ml\b|millilit\w*|మి\.? ?లీ|మిల్లీ ?లీ|मि\.? ?ली|मिली ?ली|மி\.? ?லி|மில்லி|ಮಿ\.? ?ಲೀ|ಮಿಲಿ",
    "kg": r"kgs?\b|kilos?\b|kilograms?\b|కిలో|కేజీ|किलो|கிலோ|ಕೆಜಿ|ಕಿಲೋ", "l": r"lit(?:re|er)s?\b|lts?\b|ltrs?\b|l\b|లీటర్|लीटर|லிட்டர்|ಲೀಟರ್",
    "%": r"%|per ?cent|శాతం|प्रतिशत|சதவீத|ಶೇಕಡ"}
_AREAS = {"acre": r"\bac(?:re)?s?\b|ఎకర|एकड़|एकड़|ஏக்கர|ಎಕರೆ", "hectare": r"\bha\b|hectare|హెక్టార|हेक्टेयर|ஹெக்டேர|ಹೆಕ್ಟೇರ"}
_UNITS = {k: re.compile(rf"({_NUMBER}) ?(?:{unicodedata.normalize('NFC', v)})") for k, v in _UNITS.items()}
_AREAS = {k: re.compile(unicodedata.normalize("NFC", v)) for k, v in _AREAS.items()}


_ANY_FERTILISER = _any(_FERTILISER)
_PER = _any(r"\bac(re)?s?\b|\bha\b|hectare|\bcents?\b|\bplants?\b|\btrees?\b|\bpits?\b|\blit(re|er)|\bsq|metre|meter", r"ఎకర|హెక్టార|సెంట|మొక్క|చెట్|గుంత|లీటర|మీటర",
            r"एकड़|एकड़|हेक्टेयर|पौध|पेड़|पेड़|गड्ढ|लीटर|मीटर", r"ஏக்கர|ஹெக்டேர|செடி|மரம்|மரத்|குழி|லிட்டர்|மீட்டர்", r"ಎಕರೆ|ಹೆಕ್ಟೇರ|ಗಿಡ|ಮರ|ಗುಂಡಿ|ಲೀಟರ್|ಮೀಟರ್")


def fertiliser_amount(text: str) -> bool:
    """A fertiliser and an amount anywhere in the reply, however far apart."""
    clean = normalise(text)
    return bool(_ANY_FERTILISER.search(clean)) and any(_UNITS[u].search(clean) for u in ("kg", "g"))


# Names as the model writes them in Telugu and Hindi, so they can be compared with the English guides. A name that is
# not here cannot be compared, and the reply is not spoken.
_IN_ENGLISH = {re.compile(unicodedata.normalize("NFC", k)): v for k, v in {
    r"(?:మ్యా|మా|మం|మ)ం?కోజె?బ్|मैं?न्?कोजे[बव]|मैंकोज़ेब": "mancozeb", r"కాపర్ ?ఆక్సీ?ి? ?క్లోరైడ్|कॉपर ?ऑक्सी ?क्लोराइड": "copper oxychloride",
    r"కార్బెం?డ[ాి]?జి[మం]్?|కార్బండిజం|कार्बे?न्?ं?डाजि?म": "carbendazim", r"బోర్డో|बोर्डो|बोर्डेक्स": "bordeaux", r"ఇమిడాక్లోప్రి?డ్|इमिडाक्लोप्रिड": "imidacloprid",
    r"థయామి?థాక్సా?మ్|थायमेथोक्साम|थियामेथोक्साम": "thiamethoxam", r"ఎసిఫేట్|एसीफेट": "acephate", r"ఫిప్రోని?ల్|फिप्रोनिल": "fipronil",
    r"ప్రొ?ఫెనోఫాస్|प्रोफेनोफॉस": "profenofos", r"ట్రైసైక్ల[ాజ]జో?ల్|ट्राइसाइक्लाजोल": "tricyclazole", r"ప్రోపి?కొ?నజో?ల్|प्रोपिकोनाजोल": "propiconazole",
    r"హెక్సా?కొ?నజో?ల్|हेक्साकोनाजोल": "hexaconazole", r"స్పినోసా?డ్|स्पिनोसैड": "spinosad", r"డైమి?థోయేట్|डाइमेथोएट": "dimethoate",
    r"క్లోరాంట్రానిలిప్రోల్|क्लोरेंट्रानिलिप्रोल": "chlorantraniliprole", r"ఇమామెక్టిన్|इमामेक्टिन": "emamectin"}.items()}
_WORD_NUMBERS = {"ఒకటిన్నర": "1.5", "రెండున్నర": "2.5", "ఒకటి": "1", "ఒక": "1", "రెండు": "2", "మూడు": "3", "నాలుగు": "4", "ఐదు": "5", "అయిదు": "5", "ఆరు": "6", "పది": "10",
                 "डेढ़": "1.5", "ढाई": "2.5", "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5", "दस": "10",
                 "half a": "0.5", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "ten": "10"}
_WORD_NUMBERS = {unicodedata.normalize("NFC", k): v for k, v in _WORD_NUMBERS.items()}
_WORD_BEFORE_UNIT = re.compile(r"(?<!\S)(" + "|".join(map(re.escape, _WORD_NUMBERS)) + r")(?= (?:" + "|".join(unicodedata.normalize("NFC", u) for u in (
    r"grams?|gms?|ml|milli|kilos?|kgs?|lit(?:re|er)|per ?cent", r"గ్రా|మి\.? ?లీ|మిల్లీ|కిలో|కేజీ|లీటర|శాతం", r"ग्राम|मि\.? ?ली|मिली|किलो|लीटर|प्रतिशत")) + r"))")
_ONE_LITRE = re.compile(r"(?<![\d.])1 ?(?=lit(?:re|er)|l\b|లీటర|लीटर)")


def _comparable(reply: str) -> str:
    text = normalise(reply)
    for name, english in _IN_ENGLISH.items():
        text = name.sub(f" {english} ", text)
    text = _WORD_BEFORE_UNIT.sub(lambda m: _WORD_NUMBERS[m[1]], text)
    return _ONE_LITRE.sub("", text)   # "in 1 litre" is what the guides call "per litre"


def gives_treatment(reply: str) -> bool:
    """A medicine, a dose or a fertiliser amount, in any spelling this file knows."""
    clean = normalise(reply)
    return (mentions_chemical_advice(clean) or fertiliser_amount(clean) or names_pesticide(_comparable(clean))
            or any(name.search(clean) for name in _IN_ENGLISH))


# "0.5 acres" is the size of the farmer's land. "per acre" and "1 acre" say what a dose is for.
_PLOT = re.compile(unicodedata.normalize("NFC", rf"(?<![\d.])(?!1(?:\.0+)? ?[^\d.])({_NUMBER}) ?(?:acres?\b|ఎకర|एकड़|एकड़|ஏக்கர|ಎಕರೆ)"))
_HALF_ACRE = re.compile(unicodedata.normalize("NFC", r"(?:\bhalf(?: an?)?|అర|आधा|आधे|அரை|ಅರ್ಧ) ?(?=acre|ఎకర|एकड़|एकड़|ஏக்கர|ಎಕರೆ)"))


def _land_amounts_fit(clean: str, sources: Iterable[str]) -> bool:
    """An amount said for "your 0.5 acres" must be the one worked out for 0.5 acres, not the one for a hectare."""
    pieces = [normalise(p) for s in sources for p in re.split(r'"|\\n|\n|(?<=[.;])\s', s)]
    for sentence in re.split(r"(?<=[.!?।])\s+", clean):
        plots = {f"{float(n.replace(',', '')):g}" for n in _PLOT.findall(sentence)}
        said = {(u, n) for u in ("g", "ml", "kg", "l") for n in _UNITS[u].findall(sentence)}
        if not plots or not said:
            continue
        right = {(u, n) for p in pieces if plots & {f"{float(n.replace(',', '')):g}" for n in _PLOT.findall(p)}
                 for u in ("g", "ml", "kg", "l") for n in _UNITS[u].findall(p)}
        both = any(area.search(_PLOT.sub(" ", sentence)) for area in _AREAS.values())   # "40 kg a hectare, 8 kg for your 0.5 acres"
        if not (said & right if both else said <= right):
            return False
    return True


def copied_from(reply: str, sources: Iterable[str]) -> bool:
    """True when every medicine, number, unit and 'per acre' in the reply stands in what the tools returned.

    A name in Telugu or Hindi letters must be in _IN_ENGLISH, because no other spelling can be compared.
    """
    sources = list(sources)
    clean = _HALF_ACRE.sub("0.5 ", _comparable(re.sub(r"1800[- ]?180[- ]?1551", " ", reply)))
    source = _ONE_LITRE.sub("", normalise(" ".join(sources)))
    if not source or restricted_in(reply) or restricted_in(clean):
        return False
    names = [m[0] for m in _PESTICIDE.finditer(clean)]
    if any(not n.isascii() or n not in source for n in names):
        return False
    if _SMALL_DOSE.search(clean) and not names and not _ANY_FERTILISER.search(clean) and _PESTICIDE.search(source):
        return False   # an amount of something this list does not recognise
    if fertiliser_amount(reply) and not _PER.search(clean):
        return False   # "0.75 kg of urea" means nothing without "per acre"
    known = numbers_in([source])
    if any(n.replace(",", "") not in known for n in re.findall(_NUMBER, clean)):
        return False
    if _SMALL_DOSE.search(clean) and not re.search(r"\d", clean):
        return False   # an amount in words cannot be compared
    for unit in _UNITS.values():
        if not {n.replace(",", "") for n in unit.findall(clean)} <= {n.replace(",", "") for n in unit.findall(source)}:
            return False
    printed, spoken = _PLOT.sub(" ", source), _PLOT.sub(" ", clean)
    return _land_amounts_fit(clean, sources) and all(area.search(printed) for area in _AREAS.values() if area.search(spoken))


def problem_with(reply: str, language: str, known_numbers: Set[str], sources: Iterable[str] = ()) -> Optional[str]:
    """Why this reply must not be spoken, or None when no check objects."""
    clean = normalise(reply)
    if not clean.strip():
        return "empty"
    if gives_treatment(clean) and not copied_from(reply, sources):
        return "chemical"
    for match in _PHONE.findall(clean):
        digits = re.sub(r"\D", "", match)
        if len(digits) >= 7 and digits not in ALLOWED_PHONES:
            return "phone"
    if any(n.replace(",", "") not in known_numbers for n in _WEATHER_NUMBER.findall(clean)):
        return "number"
    if any((a or b).replace(",", "") not in known_numbers for a, b in _MONEY.findall(clean)):
        return "number"
    if language == "en" and sum(c.isascii() for c in clean if c.isalpha()) < 0.6 * sum(c.isalpha() for c in clean):
        return "language"
    script = _SCRIPT.get(language)
    if script and len(script.findall(clean)) < 0.4 * sum(c.isalpha() for c in clean):
        return "language"
    return None


def for_speech(text: str, limit: int = 600) -> str:
    """Plain text for the voice: no markdown, and cut at a sentence end when too long."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"[*_#`>|]+", "", text)
    text = re.sub(r"(?m)^\s*(?:[-•]|\d+[.)])\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(mark) for mark in (". ", "? ", "! ", "। "))
    return cut[: end + 1].strip() if end > 0 else cut.rsplit(" ", 1)[0]
