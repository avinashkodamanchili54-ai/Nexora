"""Which medicine for this problem on this crop: answered from the CIB&RC register, in words written by code.

The AI model only finds the crop and the problem. It never words the answer, because a changed digit in a dose can
destroy a crop or harm a person. Restricted products are left out. A dose is spoken only when the row agrees with
itself: product dose x strength = the active ingredient printed beside it. That catches misread numbers and rows
printed in another unit (some granule rows are in kg with no unit). Otherwise the farmer is sent to the label.
"""
import re
import unicodedata
from typing import List, NamedTuple, Optional

from app.services import field_amount
from app.services.call_safety import gives_treatment
from app.services.knowledge_service import knowledge_service
from app.services.knowledge_store import connect
from app.services.export_rules import MARKETS, market_for
from app.services.knowledge_terms import _CROPS, _PEST_ANY, crop_keys, pest_keys, restricted_in, target_keys, wants_organic
from app.services.register_service import NO_CHEMICAL_CURE, TARGETS

TOOL = {
    "type": "function",
    "function": {
        "name": "find_registered_medicine",
        "description": (
            "Medicines (pesticide, insecticide, fungicide, weed killer) that the government register allows for a problem on a crop, with "
            "the dose and the waiting days. Use it whenever the farmer asks for a medicine, a spray or a dose, or says yes to hearing one. "
            "Both the crop and the insect or disease must be known; ask for the missing one first. The answer is spoken by the system."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "crop": {"type": "string", "description": "Crop in English, e.g. chilli"},
                "problem": {"type": "string", "description": "The insect, disease or weed in English, e.g. thrips, blast, fall armyworm"},
            },
            "required": ["crop", "problem"],
        },
    },
}

_SPRAYED = "EC|SC|SL|WSC|EW|OD|CS|SE|ZC|ME|DC|WP|SP|WG|WDG|SG"
_SOLID = {"WP", "SP", "WG", "WDG", "SG"}
_FORM = re.compile(rf"\b({_SPRAYED})\b[\s.]*$", re.I)
_NUM = r"\d+(?:\.\d+)?"
_AMOUNT = re.compile(rf"^({_NUM})(?:-({_NUM}))?(ml|gms?|grams?|g|kgs?|lit(?:er|re)?s?|ltrs?|l)?\.?$", re.I)


class Medicine(NamedTuple):
    product: str
    dose: str       # "" when it could not be confirmed
    unit: str       # "ml" or "g", or "kg" or "l" when the register prints those
    days: str       # "" when not printed
    page: int
    market: str = ""  # who may refuse the crop because of it
    water: str = ""  # litres for a hectare, when printed plainly


def _plain(text: str) -> str:
    """Spaces go, but never between two numbers: '715 715 715' is three rows run together, not one huge dose."""
    text = (text or "").replace("–", "-").replace("—", "-").strip()
    return "" if re.search(r"\d\s+\d|\d,\s*\d", text) else re.sub(r"\s+", "", text)


def _strength(product: str) -> Optional[float]:
    percents = re.findall(rf"({_NUM})\s*%", product)
    if percents:
        return sum(map(float, percents)) / 100
    per_litre = re.search(rf"({_NUM})\s*g/l", product, re.I)
    return float(per_litre[1]) / 1000 if per_litre else None


def _active(text: str) -> Optional[tuple]:
    """Active ingredient in grams, lowest and highest. '50+25' is a mixture of two."""
    clean = _plain(text).lower()
    if "+" in clean:
        parts = [_active(p) for p in clean.strip("()").split("+")]
        return (sum(p[0] for p in parts), sum(p[1] for p in parts)) if all(parts) else None
    m = _AMOUNT.match(clean)
    if not m or (m[3] or "g")[0] == "l":
        return None
    times = 1000 if (m[3] or "").startswith("k") else 1
    return float(m[1]) * times, float(m[2] or m[1]) * times


def _confirmed_dose(product: str, dose: str, active: str) -> tuple:
    """(amount, unit) exactly as printed, or ('', '') when the row does not agree with itself."""
    form, amount, grams = _FORM.search(re.sub(r"\(.*?\)", "", product)), _AMOUNT.match(_plain(dose)), _active(active)
    strength = _strength(re.sub(r"\(.*?\)", "", product))
    if not (form and amount and grams and strength):
        return "", ""
    unit = (amount[3] or ("g" if form[1].upper() in _SOLID else "ml")).lower()
    unit = {"g": "g", "k": "kg", "m": "ml", "l": "l"}[unit[0]]
    if (unit in ("g", "kg")) != (form[1].upper() in _SOLID):
        return "", ""
    times = 1000 if unit in ("kg", "l") else 1
    low, high = float(amount[1]) * times * strength, float(amount[2] or amount[1]) * times * strength
    if not all(0.88 <= found / printed <= 1.12 if printed else False for found, printed in ((low, grams[0]), (high, grams[1]))):
        return "", ""
    return amount[1] + (f"-{amount[2]}" if amount[2] else ""), unit


def _problem(crop: str, text: str) -> str:
    """The one problem named, or ''. The Telugu word for leaf curl also means leaf folder, which is a rice pest."""
    found = pest_keys(text)
    if "leaf curl" in found and "leaf folder" in found:
        found.remove("leaf curl" if crop == "rice" else "leaf folder")
    return found[0] if len(found) == 1 else ""


def _water(text: str) -> str:
    """'500 – 1000' or '750-1000 Lt'. Anything else, such as a second amount for a drone, is not used."""
    m = re.fullmatch(rf"({_NUM})(?:-({_NUM}))?(?:l|lt|ltrs?|lit(?:re|er)s?)?\.?(?:/ha)?", _plain(text), re.I)
    if not m or not all(200 <= float(n) <= 1500 for n in m.groups() if n):
        return ""
    return m[1] + (f"-{m[2]}" if m[2] else "")


def medicines(crop: str, problem: str, limit: int, disease_id: str = "") -> List[Medicine]:
    """With a disease_id from a leaf photo, the rows are those register_service lists for that disease."""
    rule = TARGETS.get(disease_id)
    conn = connect(knowledge_service.db_path)
    try:
        rows = conn.execute("SELECT category, product, crop, target, ai_dose, product_dose, waiting_days, page, water "
                            "FROM pesticide_uses WHERE reliable = 1").fetchall()
    finally:
        conn.close()
    found = {}
    for category, product, crops, target, active, dose, days, page, water in rows:
        product = " ".join(product.split())
        if (crop not in crop_keys(crops) or not (re.search(rule[1], target or "", re.I) if rule else problem in target_keys(target, category)) or restricted_in(product)
                or (problem == "armyworm" and not re.search(r"army ?worm|frugiperda", target, re.I))   # not its cousin, the tobacco caterpillar
                or not _FORM.search(re.sub(r"\(.*?\)", "", product))):   # seed treatments and granules are not sprays
            continue
        amount, unit = _confirmed_dose(product, dose or "", active or "")
        wait = [int(n) for n in re.findall(r"\d+", days or "")]
        one = Medicine(product, amount, unit, str(max(wait)) if wait and 0 < max(wait) <= 365 else "", page, market_for(crop, product), _water(water or ""))
        # A medicine that can cost the farmer an export sale comes last.
        # Confirmed doses first, then a printed waiting period, single products before mixtures, then the shortest wait.
        rank = (bool(one.market), not one.dose, not one.days, "+" in product, int(one.days or 999), product)
        key = re.sub(r"[^a-z+]", "", re.split(r"\d", product.lower())[0]) if "+" not in product else product.lower()   # one choice per chemical
        if key not in found or rank < found[key][0]:
            found[key] = (rank, one)
    return [one for _, one in sorted(found.values())[:limit]]


EXPORT_WARNING = {
    "en": "But {market} may refuse the crop because of it, so ask your buyer first.",
    "te": "కానీ దీని వల్ల {market} పంటను తిరస్కరించవచ్చు, ముందు మీ కొనుగోలుదారుని అడగండి.",
    "hi": "लेकिन इसकी वजह से {market} फसल लौटा सकता है, पहले अपने खरीदार से पूछें।",
    "ta": "ஆனால் இதனால் {market} பயிரை நிராகரிக்கலாம், முதலில் வாங்குபவரிடம் கேளுங்கள்.",
    "kn": "ಆದರೆ ಇದರಿಂದ {market} ಬೆಳೆಯನ್ನು ತಿರಸ್ಕರಿಸಬಹುದು, ಮೊದಲು ನಿಮ್ಮ ಖರೀದಿದಾರರನ್ನು ಕೇಳಿ.",
}

# Always said last, after any answer with a medicine or an amount in it.
CONFIRM = {
    "en": "To be sure, call the Kisan Call Centre on 1800-180-1551 before you use it.",
    "te": "వాడే ముందు ఖచ్చితంగా తెలుసుకోవడానికి కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
    "hi": "इस्तेमाल से पहले पक्का करने के लिए किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
    "ta": "பயன்படுத்தும் முன் உறுதி செய்ய கிசான் கால் சென்டர் 1800-180-1551 ஐ அழையுங்கள்.",
    "kn": "ಬಳಸುವ ಮೊದಲು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಲು ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಗೆ ಕರೆ ಮಾಡಿ.",
}


def with_confirm(reply: str, language: str) -> str:
    """Adds the number to call at the end of an answer that names a medicine or an amount."""
    if not gives_treatment(reply) or "1800-180-1551" in reply:
        return reply
    return f"{reply.rstrip()} {CONFIRM.get(language, CONFIRM['en'])}"


# A speaker of each language must check these before real farmers rely on them.
TEXT = {
    "en": {
        "field": "For your {acres} acres: about {amount} {unit}.",
        "field_water": "For your {acres} acres: about {amount} {unit}, in about {water} litres of water.",
        "ask_acres": "Tell me how many acres you have, and I will work out the amount for your field.",
        "no_cure": "No medicine cures {problem}. Pull out the sick plants and ask the Kisan Call Centre on 1800-180-1551 what to do next.",
        "wait1": "Do not harvest for one day after it.",
        "weed": "The right day depends on the age of the crop and the weed, so check the label or ask the agriculture officer first.",
        "intro": "For {problem} in {crop}, the government register allows these medicines.", "dose": "{product}: {dose} {unit} per hectare.",
        "label": "{product}: take the dose from the label.", "wait": "Do not harvest for {days} days after it.",
        "end": "One hectare is about two and a half acres. Use only one of them, read the label first, and wear gloves and a mask.",
        "none": "I found no spray for {problem} in {crop} in the government register. Please ask the Kisan Call Centre on 1800-180-1551 before buying anything.",
        "curl": "Leaf curl is usually spread by small insects, and no medicine cures a plant that already has it. Remove those plants. Do you see whitefly, thrips or mites under the leaves? Tell me which, and I will give the medicine.",
        "ml": "ml", "g": "grams", "kg": "kg", "l": "litres"},
    "te": {
        "field": "మీ {acres} ఎకరాలకు: సుమారు {amount} {unit}.",
        "field_water": "మీ {acres} ఎకరాలకు: సుమారు {amount} {unit}, సుమారు {water} లీటర్ల నీటిలో కలపండి.",
        "ask_acres": "మీకు ఎన్ని ఎకరాలు ఉన్నాయో చెప్పండి, మీ పొలానికి ఎంత కావాలో లెక్క చెబుతాను.",
        "no_cure": "{problem}: దీన్ని ఏ మందూ నయం చేయదు. సోకిన మొక్కలు తీసేయండి. తర్వాత ఏం చేయాలో కిసాన్ కాల్ సెంటర్ 1800-180-1551 ను అడగండి.",
        "wait1": "కొట్టిన తర్వాత ఒక రోజు వరకు కోత కోయవద్దు.",
        "weed": "ఏ రోజు కొట్టాలో పంట వయసు, కలుపు రకం బట్టి మారుతుంది. ముందు లేబుల్ చూడండి లేదా వ్యవసాయ అధికారిని అడగండి.",
        "intro": "పంట: {crop}. సమస్య: {problem}. ప్రభుత్వ జాబితాలో దీనికి అనుమతి ఉన్న మందులు ఇవి.", "dose": "{product}: హెక్టారుకు {dose} {unit}.",
        "label": "{product}: మోతాదు డబ్బా లేబుల్ చూసి తీసుకోండి.", "wait": "కొట్టిన తర్వాత {days} రోజుల వరకు కోత కోయవద్దు.",
        "end": "ఒక హెక్టారు అంటే సుమారు రెండున్నర ఎకరాలు. వీటిలో ఒక్క మందే వాడండి. ముందు లేబుల్ చదవండి, చేతి తొడుగులు, మాస్క్ వేసుకోండి.",
        "none": "పంట: {crop}. సమస్య: {problem}. ప్రభుత్వ జాబితాలో దీనికి పిచికారీ మందు నాకు దొరకలేదు. ఏదైనా కొనే ముందు కిసాన్ కాల్ సెంటర్ 1800-180-1551 కు ఫోన్ చేయండి.",
        "curl": "ఆకు ముడతను ఎక్కువగా చిన్న పురుగులు వ్యాపింపజేస్తాయి. ఇప్పటికే సోకిన మొక్కను ఏ మందూ నయం చేయదు, ఆ మొక్కలు తీసేయండి. ఆకుల కింద తెల్లదోమ, తామర పురుగు లేదా నల్లి కనిపిస్తున్నాయా? ఏదో చెప్పండి, దానికి మందు చెబుతాను.",
        "ml": "మిల్లీ లీటర్లు", "g": "గ్రాములు", "kg": "కిలోలు", "l": "లీటర్లు"},
    "hi": {
        "field": "आपके {acres} एकड़ के लिए: लगभग {amount} {unit}।",
        "field_water": "आपके {acres} एकड़ के लिए: लगभग {amount} {unit}, लगभग {water} लीटर पानी में मिलाएँ।",
        "ask_acres": "बताइए आपके पास कितने एकड़ हैं, मैं आपके खेत के लिए मात्रा बता दूँगी।",
        "no_cure": "{problem}: इसे कोई दवा ठीक नहीं करती। रोगी पौधे हटा दें। आगे क्या करें, यह किसान कॉल सेंटर 1800-180-1551 से पूछें।",
        "wait1": "छिड़काव के बाद एक दिन तक कटाई न करें।",
        "weed": "छिड़काव का सही दिन फसल की उम्र और खरपतवार पर निर्भर है। पहले लेबल देखें या कृषि अधिकारी से पूछें।",
        "intro": "फसल: {crop}. समस्या: {problem}. सरकारी सूची में इसके लिए ये दवाएँ मंज़ूर हैं।", "dose": "{product}: प्रति हेक्टेयर {dose} {unit}।",
        "label": "{product}: मात्रा डिब्बे के लेबल से देखें।", "wait": "छिड़काव के बाद {days} दिन तक कटाई न करें।",
        "end": "एक हेक्टेयर यानी लगभग ढाई एकड़। इनमें से एक ही दवा इस्तेमाल करें। पहले लेबल पढ़ें, दस्ताने और मास्क पहनें।",
        "none": "फसल: {crop}. समस्या: {problem}. सरकारी सूची में मुझे इसके लिए छिड़काव की दवा नहीं मिली। कुछ भी खरीदने से पहले किसान कॉल सेंटर 1800-180-1551 पर फोन करें।",
        "curl": "पत्ती मुड़ने का रोग ज़्यादातर छोटे कीट फैलाते हैं। रोगी पौधे को कोई दवा ठीक नहीं करती, ऐसे पौधे हटा दें। क्या पत्तों के नीचे सफेद मक्खी, थ्रिप्स या माइट दिखते हैं? बताइए कौन सा, मैं उसकी दवा बताऊँगी।",
        "ml": "मिलीलीटर", "g": "ग्राम", "kg": "किलो", "l": "लीटर"},
    "ta": {
        "field": "உங்கள் {acres} ஏக்கருக்கு: சுமார் {amount} {unit}.",
        "field_water": "உங்கள் {acres} ஏக்கருக்கு: சுமார் {amount} {unit}, சுமார் {water} லிட்டர் தண்ணீரில் கலக்கவும்.",
        "ask_acres": "உங்களிடம் எத்தனை ஏக்கர் உள்ளது என்று சொல்லுங்கள், உங்கள் வயலுக்கான அளவைச் சொல்கிறேன்.",
        "no_cure": "{problem}: இதை எந்த மருந்தும் குணமாக்காது. பாதித்த செடிகளை அகற்றுங்கள். அடுத்து என்ன செய்வது என்று கிசான் கால் சென்டர் 1800-180-1551 இல் கேளுங்கள்.",
        "wait1": "தெளித்த பிறகு ஒரு நாள் அறுவடை செய்ய வேண்டாம்.",
        "weed": "எந்த நாளில் தெளிப்பது என்பது பயிரின் வயதையும் களையையும் பொறுத்தது. முதலில் லேபிளைப் பாருங்கள் அல்லது வேளாண் அதிகாரியிடம் கேளுங்கள்.",
        "intro": "பயிர்: {crop}. பிரச்சினை: {problem}. அரசு பட்டியலில் இதற்கு அனுமதிக்கப்பட்ட மருந்துகள் இவை.", "dose": "{product}: ஒரு ஹெக்டேருக்கு {dose} {unit}.",
        "label": "{product}: அளவை டப்பா லேபிளில் பாருங்கள்.", "wait": "தெளித்த பிறகு {days} நாட்கள் அறுவடை செய்ய வேண்டாம்.",
        "end": "ஒரு ஹெக்டேர் என்பது சுமார் இரண்டரை ஏக்கர். இவற்றில் ஒன்றை மட்டும் பயன்படுத்துங்கள். முதலில் லேபிளைப் படியுங்கள், கையுறையும் முகக்கவசமும் அணியுங்கள்.",
        "none": "பயிர்: {crop}. பிரச்சினை: {problem}. அரசு பட்டியலில் இதற்குத் தெளிக்கும் மருந்து கிடைக்கவில்லை. எதையும் வாங்கும் முன் கிசான் கால் சென்டர் 1800-180-1551 ஐ அழையுங்கள்.",
        "curl": "இலை சுருட்டை நோயைப் பெரும்பாலும் சிறு பூச்சிகள் பரப்புகின்றன. பாதித்த செடியை எந்த மருந்தும் குணமாக்காது, அவற்றை அகற்றுங்கள். இலைகளின் அடியில் வெள்ளை ஈ, இலைப்பேன் அல்லது சிலந்தி தெரிகிறதா? எது என்று சொல்லுங்கள், அதற்கான மருந்தைச் சொல்கிறேன்.",
        "ml": "மில்லி லிட்டர்", "g": "கிராம்", "kg": "கிலோ", "l": "லிட்டர்"},
    "kn": {
        "field": "ನಿಮ್ಮ {acres} ಎಕರೆಗೆ: ಸುಮಾರು {amount} {unit}.",
        "field_water": "ನಿಮ್ಮ {acres} ಎಕರೆಗೆ: ಸುಮಾರು {amount} {unit}, ಸುಮಾರು {water} ಲೀಟರ್ ನೀರಿನಲ್ಲಿ ಬೆರೆಸಿ.",
        "ask_acres": "ನಿಮಗೆ ಎಷ್ಟು ಎಕರೆ ಇದೆ ಎಂದು ಹೇಳಿ, ನಿಮ್ಮ ಹೊಲಕ್ಕೆ ಬೇಕಾದ ಪ್ರಮಾಣ ಹೇಳುತ್ತೇನೆ.",
        "no_cure": "{problem}: ಇದನ್ನು ಯಾವ ಔಷಧಿಯೂ ಗುಣಪಡಿಸುವುದಿಲ್ಲ. ರೋಗ ಬಂದ ಗಿಡಗಳನ್ನು ತೆಗೆದುಹಾಕಿ. ಮುಂದೆ ಏನು ಮಾಡಬೇಕೆಂದು ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಅನ್ನು ಕೇಳಿ.",
        "wait1": "ಸಿಂಪಡಿಸಿದ ನಂತರ ಒಂದು ದಿನ ಕೊಯ್ಲು ಮಾಡಬೇಡಿ.",
        "weed": "ಯಾವ ದಿನ ಸಿಂಪಡಿಸಬೇಕು ಎಂಬುದು ಬೆಳೆಯ ವಯಸ್ಸು ಮತ್ತು ಕಳೆಯನ್ನು ಅವಲಂಬಿಸಿದೆ. ಮೊದಲು ಲೇಬಲ್ ನೋಡಿ ಅಥವಾ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಕೇಳಿ.",
        "intro": "ಬೆಳೆ: {crop}. ಸಮಸ್ಯೆ: {problem}. ಸರ್ಕಾರಿ ಪಟ್ಟಿಯಲ್ಲಿ ಇದಕ್ಕೆ ಅನುಮತಿ ಇರುವ ಔಷಧಿಗಳು ಇವು.", "dose": "{product}: ಒಂದು ಹೆಕ್ಟೇರ್‌ಗೆ {dose} {unit}.",
        "label": "{product}: ಪ್ರಮಾಣವನ್ನು ಡಬ್ಬಿಯ ಲೇಬಲ್‌ನಲ್ಲಿ ನೋಡಿ.", "wait": "ಸಿಂಪಡಿಸಿದ ನಂತರ {days} ದಿನ ಕೊಯ್ಲು ಮಾಡಬೇಡಿ.",
        "end": "ಒಂದು ಹೆಕ್ಟೇರ್ ಎಂದರೆ ಸುಮಾರು ಎರಡೂವರೆ ಎಕರೆ. ಇವುಗಳಲ್ಲಿ ಒಂದನ್ನು ಮಾತ್ರ ಬಳಸಿ. ಮೊದಲು ಲೇಬಲ್ ಓದಿ, ಕೈಗವಸು ಮತ್ತು ಮಾಸ್ಕ್ ಧರಿಸಿ.",
        "none": "ಬೆಳೆ: {crop}. ಸಮಸ್ಯೆ: {problem}. ಸರ್ಕಾರಿ ಪಟ್ಟಿಯಲ್ಲಿ ಇದಕ್ಕೆ ಸಿಂಪಡಿಸುವ ಔಷಧಿ ಸಿಗಲಿಲ್ಲ. ಏನನ್ನಾದರೂ ಖರೀದಿಸುವ ಮೊದಲು ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ 1800-180-1551 ಗೆ ಕರೆ ಮಾಡಿ.",
        "curl": "ಎಲೆ ಮುದುಡು ರೋಗವನ್ನು ಹೆಚ್ಚಾಗಿ ಸಣ್ಣ ಕೀಟಗಳು ಹರಡುತ್ತವೆ. ರೋಗ ಬಂದ ಗಿಡವನ್ನು ಯಾವ ಔಷಧಿಯೂ ಗುಣಪಡಿಸುವುದಿಲ್ಲ, ಅವನ್ನು ತೆಗೆದುಹಾಕಿ. ಎಲೆಗಳ ಕೆಳಗೆ ಬಿಳಿ ನೊಣ, ಥ್ರಿಪ್ಸ್ ಅಥವಾ ನುಸಿ ಕಾಣುತ್ತಿದೆಯೇ? ಯಾವುದು ಎಂದು ಹೇಳಿ, ಅದರ ಔಷಧಿ ಹೇಳುತ್ತೇನೆ.",
        "ml": "ಮಿಲಿ ಲೀಟರ್", "g": "ಗ್ರಾಂ", "kg": "ಕೆಜಿ", "l": "ಲೀಟರ್"},
}
_LETTERS = {"te": ("\u0c00", "\u0c7f"), "hi": ("\u0900", "\u097f"), "ta": ("\u0b80", "\u0bff"), "kn": ("\u0c80", "\u0cff")}


def _crop_name(crop: str, language: str) -> str:
    low, high = _LETTERS.get(language, ("", ""))
    return next((name for name in _CROPS[crop].split("|") if low and low <= name[0] <= high), crop)


def _said(m: Medicine, words: dict, acres: Optional[float]) -> List[str]:
    """One medicine: its dose as printed, the amount for this farmer's land, and the waiting days."""
    lines = [words["dose"].format(product=m.product, dose=m.dose, unit=words[m.unit]) if m.dose else words["label"].format(product=m.product)]
    if m.dose and acres:
        water = field_amount.needed(m.water, acres) if m.water else ""
        amount, unit = field_amount.needed(m.dose, acres), m.unit
        if unit in ("kg", "l") and float(amount.split("-")[-1]) < 1:   # nobody can measure 0.15 litres
            amount = field_amount.needed("-".join(f"{float(p) * 1000:g}" for p in m.dose.split("-")), acres)
            unit = {"kg": "g", "l": "ml"}[unit]
        lines.append(words["field_water" if water else "field"].format(acres=f"{acres:g}", amount=amount, unit=words[unit], water=water))
    if m.days:
        lines.append(words["wait1"] if m.days == "1" else words["wait"].format(days=m.days))
    if m.market:
        language = next((k for k, v in TEXT.items() if v is words), "en")
        lines.append(EXPORT_WARNING[language].format(market=MARKETS[m.market][language]))
    return lines


def for_disease(disease_id: str, name: str, language: str, acres: Optional[float] = None, limit: int = 2, crop_name: str = "") -> str:
    """The medicines for a disease a leaf photo found, for this farmer's land. '' for a healthy leaf."""
    if disease_id == "normal" or "healthy" in disease_id:
        return ""
    words = TEXT.get(language, TEXT["en"])
    if "virus" in NO_CHEMICAL_CURE.get(disease_id, ""):
        return words["no_cure"].format(problem=name)
    crop = TARGETS[disease_id][0] if disease_id in TARGETS else next(iter(crop_keys(crop_name)), "")
    found = medicines(crop, "", limit, disease_id) if disease_id in TARGETS else []
    if not found:
        return words["none"].format(crop=_crop_name(crop, language) if crop else crop_name or "-", problem=name)
    lines = [line for m in found for line in _said(m, words, acres)]
    return " ".join([*lines, words["end"], *([] if acres else [words["ask_acres"]]), CONFIRM.get(language, CONFIRM["en"])])


def _answer(crop: str, problem: str, spoken_problem: str, language: str, limit: int, acres: Optional[float] = None) -> str:
    words = TEXT.get(language, TEXT["en"])
    if problem == "leaf curl":
        return words["curl"]
    names = {"crop": _crop_name(crop, language), "problem": spoken_problem or problem}
    found = medicines(crop, problem, limit)
    if not found:
        return words["none"].format(**names)
    lines = [words["intro"].format(**names)]
    for m in found:
        lines += _said(m, words, acres)
    if problem == "weed":
        lines.append(words["weed"])
    ask = [words["ask_acres"]] if not acres and any(m.dose for m in found) else []
    return " ".join([*lines, words["end"], *ask, CONFIRM.get(language, CONFIRM["en"])])


def look_up(crop: str, problem: str, language: str = "en", limit: int = 3, acres: Optional[float] = None) -> dict:
    """The tool. 'say' is spoken exactly as written here."""
    crops = crop_keys(crop)
    if len(crops) != 1:
        return {"error": "The crop is not clear.", "what_to_do": "Ask which one crop it is, or give the crop name in English."}
    named = _problem(crops[0], problem)
    if not named:
        return {"error": "The insect or disease is not clear.", "what_to_do": "Ask what one insect or disease it is, or give its English name. "
                "If the farmer does not know, suggest a leaf photo. Do not guess, and do not name a medicine."}
    return {"say": _answer(crops[0], named, "", language, limit, acres)}


_ASKS = re.compile(unicodedata.normalize("NFC", r"\b(medicines?|pesticides?|insecticides?|fungicides?|herbicides?|weedicides?|chemicals?|dos(e|es|age))\b|\b(what|which)\b.{0,25}\bspray"
                   r"|మందు|మోతాదు|పిచికారీ|స్ప్రే|दवा|कीटनाशक|छिड़क|स्प्रे|மருந்து|பூச்சிக்கொல்லி|ಔಷಧ|ಕೀಟನಾಶಕ|ಸಿಂಪಡ"), re.I)
# When to spray, what to mix and doing without medicine are other questions, so the agent answers those.
_OTHER = re.compile(unicodedata.normalize("NFC", r"\b(today|tomorrow|rain\w*|wind\w*|weather|mix\w*|combine|without|avoid|safe|expired?)\b|రేపు|ఈ ?రోజు|వర్షం|వాన|గాలి|కలిప|కలప|లేకుండా"
                    r"|आज|कल(?![\u0900-\u0963])|बारिश|हवा|मिला|बिना|நாளை|இன்று|மழை|கலந்து|இல்லாமல்|ನಾಳೆ|ಇಂದು|ಮಳೆ|ಬೆರೆಸ|ಇಲ್ಲದೆ"), re.I)


def sound_part(drafts: List[str], check, language: str) -> str:
    """Of a rejected answer, the sentences that pass the check by themselves, with the number to call after them. A farmer
    is better served by the advice that stands than by "I cannot say". '' when too little is left."""
    for draft in drafts:
        kept = [s for s in re.split(r"(?<=[.!?।])\s+", draft or "") if s.strip() and check(s) is None]
        # A question alone, or a promise to look something up, is not an answer.
        if len(" ".join(s for s in kept if not s.endswith("?"))) >= 60:
            return f"{' '.join(kept)} {CONFIRM.get(language, CONFIRM['en'])}"
    return ""


def not_in_register(said: str) -> bool:
    return any(said.endswith(words["none"].rsplit("}", 1)[1]) for words in TEXT.values())


def asks_medicine(text: str, photo: str = "") -> bool:
    """A medicine is asked for and the crop is named or known from the last photo, so the lookup must run before anything is said."""
    clean = unicodedata.normalize("NFC", text or "")
    return bool(_ASKS.search(clean) and (crop_keys(clean) or photo) and not _OTHER.search(clean) and not wants_organic(clean))


def names_a_disease(text: str) -> bool:
    """'Canker in my lemon': a disease or an insect by name with its crop. The guides may have it even when our own list does not."""
    clean = unicodedata.normalize("NFC", text or "")
    return bool(crop_keys(clean) and (pest_keys(clean) or re.search(r"\b(disease|canker|wilt|blight|rot|rust|smut|mildew|sigatoka|scab)\b|తెగులు|रोग|நோய்|ರೋಗ", clean, re.I)))


def straight_answer(text: str, earlier: List[dict], language: str, limit: int = 3, acres: Optional[float] = None, photo: str = "",
                    photo_acres: Optional[float] = None) -> Optional[str]:
    """Answers at once, without the AI model, when the farmer asks for a medicine and the crop and problem are clear.

    `earlier` is the conversation so far; it fills in a crop or problem named a moment ago.
    `photo` is the sure result of the farmer's last leaf photo, such as "Paddy (Rice) — Rice Blast". It answers a bare
    "which medicine?" when nothing was named before. None means: ask the model.
    """
    clean = unicodedata.normalize("NFC", text or "")
    last = next((m.get("content") or "" for m in reversed(earlier) if m.get("role") == "assistant"), "")
    acres_told = bool(field_amount.said(clean)) and any(t["ask_acres"] in last for t in TEXT.values())
    if _OTHER.search(clean) or wants_organic(clean) or not (acres_told or _ASKS.search(clean) or last in [t["curl"] for t in TEXT.values()]):
        return None
    said = [clean, *[unicodedata.normalize("NFC", m.get("content") or "") for m in reversed(earlier) if m.get("role") == "user"][:3]]
    crops = next((keys for keys in map(crop_keys, said) if keys), [])
    if photo and not any(crop_keys(s) or pest_keys(s) for s in said):
        said, crops = [clean, photo], crop_keys(photo)
        acres = acres or photo_acres   # the farm that photo is from
    if len(crops) != 1:
        return None
    # A problem named earlier is used only for a bare "which medicine?". Otherwise the farmer may be asking about a new
    # problem that this list does not know, and would be given the medicine for the old one.
    source = next((s for s in (said if acres_told or len(clean.split()) <= 4 and not crop_keys(clean) else said[:1]) if pest_keys(s)), "")
    named = _problem(crops[0], source)
    if not named:
        return None
    match = _PEST_ANY[named].search(source)
    spoken = match[0].strip() if match and (language == "en") == match[0].isascii() else ""
    said = _answer(crops[0], named, spoken, language, limit, acres)
    return None if not_in_register(said) else said   # the guides may still know something
