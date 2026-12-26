"""What is said about a spray: is it a risk for export, and from which day may the crop be harvested.

Every sentence here comes from code: the register, export_rules and the buyer's own list. The AI only fills in what was said.
"""
import re
import sqlite3
from datetime import date, timedelta
from functools import lru_cache
from typing import Dict, List, Optional

from app.data import spray_store
from app.services import medicine_answer
from app.services.export_rules import MARKETS, letters, market_for, refused_by
from app.services.knowledge_service import knowledge_service
from app.services.knowledge_terms import crop_keys

OLDEST_DAYS = 365
_NOT_NAMES = {"sprayed", "spray", "medicine", "powder", "liquid", "sodium", "sulphate", "sulfate", "chloride", "hydrochloride", "acid", "water"}


@lru_cache(maxsize=1)
def _register() -> List[tuple]:
    """(crops, chemical names, longest waiting days or 0) for each row that was read reliably."""
    conn = sqlite3.connect(f"file:{knowledge_service.db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT product, crop, waiting_days FROM pesticide_uses WHERE reliable = 1").fetchall()
    finally:
        conn.close()
    out = []
    for product, crops, days in rows:
        wait = [int(n) for n in re.findall(r"\d+", days or "")]
        names = frozenset(w for w in letters(product).split() if len(w) >= 5 and w not in _NOT_NAMES)
        out.append((frozenset(crop_keys(crops or "")), names, max(wait) if wait and max(wait) <= 365 else 0))
    return out


def look_up(crop: str, product: str) -> Dict:
    """names: chemicals the register knows. listed: allowed on this crop. days: the longest printed waiting period of any product with them."""
    rows = _register()
    known = frozenset().union(*(names for _, names, _ in rows)) if rows else frozenset()
    said = frozenset(letters(product).split()) & known
    same = [(crops, days) for crops, names, days in rows if said and said <= names and crop in crops]
    return {"names": sorted(said), "listed": bool(same), "days": max((d for _, d in same), default=0)}


def judge(crop: str, product: str, buyers: List[dict]) -> Dict:
    """status: avoid, check or no_warning. no_warning never means safe."""
    found = look_up(crop, product)
    market, refused = market_for(crop, product), refused_by(product, buyers)
    status = "avoid" if market or refused else "no_warning" if found["listed"] else "check"
    return {**found, "status": status, "market": market, "refused_by": refused}


def harvest_from(sprayed_on: date, days: int) -> Optional[date]:
    return sprayed_on + timedelta(days=days) if days else None


def shown(d: date) -> str:
    return f"{d.day}-{d.month}-{d.year}"


# A speaker of each language must check these before real farmers rely on them.
TEXT = {
    "en": {"saved": "Written in your spray diary: {product}, {crop}, {day}.",
           "market": "Warning: {product} is allowed in India, but {market} may refuse a {crop} crop because of it. Talk to your buyer about it.",
           "refused": "Warning: your buyer {buyer} does not accept {product}. Speak to them.",
           "wait": "Do not harvest before {day}. Check the label too.",
           "check": "I did not find {product} for {crop} in the government register. Show the label to the agriculture officer.",
           "none": "I have no export warning for {product} on {crop}. That does not mean it is safe for export, so ask your buyer.",
           "no_wait": "The register does not print the waiting days, so read them on the label.",
           "empty": "Your spray diary is empty. Tell me what you sprayed, on which crop and on which day.",
           "list": "Your last sprays: {items}.",
           "joined": "{buyer} can now see your name and your spray diary. You can stop this at any time.",
           "stopped": "Stopped. No buyer can see your spray diary now."},
    "te": {"saved": "మీ మందుల డైరీలో రాశాను: {product}, {crop}, {day}.",
           "market": "హెచ్చరిక: {product} భారతదేశంలో అనుమతి ఉన్న మందే. కానీ దీని వల్ల {market} {crop} పంటను తిరస్కరించవచ్చు. దీని గురించి మీ కొనుగోలుదారుతో మాట్లాడండి.",
           "refused": "హెచ్చరిక: మీ కొనుగోలుదారు {buyer} {product} వాడిన పంటను తీసుకోరు. వారితో మాట్లాడండి.",
           "wait": "{day} కంటే ముందు కోత కోయవద్దు. లేబుల్ కూడా చూడండి.",
           "check": "{crop} పంటకు {product} ప్రభుత్వ జాబితాలో నాకు కనిపించలేదు. లేబుల్‌ను వ్యవసాయ అధికారికి చూపించండి.",
           "none": "{crop} పంటపై {product} గురించి నా దగ్గర ఎగుమతి హెచ్చరిక లేదు. అంటే అది ఎగుమతికి సురక్షితం అని కాదు, మీ కొనుగోలుదారుని అడగండి.",
           "no_wait": "కోతకు ఎన్ని రోజులు ఆగాలో జాబితాలో లేదు, లేబుల్ మీద చూడండి.",
           "empty": "మీ మందుల డైరీ ఖాళీగా ఉంది. ఏ మందు, ఏ పంటకు, ఏ రోజు కొట్టారో చెప్పండి.",
           "list": "మీరు ఇటీవల కొట్టిన మందులు: {items}.",
           "joined": "ఇప్పుడు {buyer} మీ పేరు, మీ మందుల డైరీ చూడగలరు. దీన్ని ఎప్పుడైనా ఆపవచ్చు.",
           "stopped": "ఆపేశాను. ఇప్పుడు ఏ కొనుగోలుదారూ మీ మందుల డైరీ చూడలేరు."},
    "hi": {"saved": "आपकी छिड़काव डायरी में लिख दिया: {product}, {crop}, {day}.",
           "market": "चेतावनी: {product} भारत में मंज़ूर है, लेकिन इसकी वजह से {market} {crop} की फसल लौटा सकता है। इसके बारे में अपने खरीदार से बात करें।",
           "refused": "चेतावनी: आपके खरीदार {buyer} {product} वाली फसल नहीं लेते। उनसे बात करें।",
           "wait": "{day} से पहले कटाई न करें। लेबल भी देखें।",
           "check": "{crop} के लिए {product} मुझे सरकारी सूची में नहीं मिला। लेबल कृषि अधिकारी को दिखाएँ।",
           "none": "{crop} पर {product} के बारे में मेरे पास निर्यात की कोई चेतावनी नहीं है। इसका मतलब यह नहीं कि यह निर्यात के लिए सुरक्षित है, अपने खरीदार से पूछें।",
           "no_wait": "कटाई से पहले कितने दिन रुकना है, यह सूची में नहीं है, लेबल पर देखें।",
           "empty": "आपकी छिड़काव डायरी खाली है। बताइए कौन सी दवा, किस फसल पर और किस दिन छिड़की।",
           "list": "आपके पिछले छिड़काव: {items}.",
           "joined": "अब {buyer} आपका नाम और आपकी छिड़काव डायरी देख सकते हैं। आप इसे कभी भी रोक सकते हैं।",
           "stopped": "रोक दिया। अब कोई खरीदार आपकी छिड़काव डायरी नहीं देख सकता।"},
    "ta": {"saved": "உங்கள் மருந்துக் குறிப்பேட்டில் எழுதிவிட்டேன்: {product}, {crop}, {day}.",
           "market": "எச்சரிக்கை: {product} இந்தியாவில் அனுமதிக்கப்பட்டது. ஆனால் இதனால் {market} {crop} பயிரை நிராகரிக்கலாம். இதைப் பற்றி வாங்குபவரிடம் பேசுங்கள்.",
           "refused": "எச்சரிக்கை: உங்கள் வாங்குபவர் {buyer} {product} தெளித்த பயிரை ஏற்பதில்லை. அவர்களிடம் பேசுங்கள்.",
           "wait": "{day} க்கு முன் அறுவடை செய்ய வேண்டாம். லேபிளையும் பாருங்கள்.",
           "check": "{crop} பயிருக்கு {product} அரசு பட்டியலில் கிடைக்கவில்லை. லேபிளை வேளாண் அதிகாரியிடம் காட்டுங்கள்.",
           "none": "{crop} பயிரில் {product} பற்றி என்னிடம் ஏற்றுமதி எச்சரிக்கை இல்லை. அது ஏற்றுமதிக்குப் பாதுகாப்பானது என்று அர்த்தமல்ல, வாங்குபவரிடம் கேளுங்கள்.",
           "no_wait": "அறுவடைக்கு எத்தனை நாள் காத்திருக்க வேண்டும் என்பது பட்டியலில் இல்லை, லேபிளில் பாருங்கள்.",
           "empty": "உங்கள் மருந்துக் குறிப்பேடு காலியாக உள்ளது. எந்த மருந்து, எந்தப் பயிர், எந்த நாள் என்று சொல்லுங்கள்.",
           "list": "நீங்கள் சமீபத்தில் தெளித்தவை: {items}.",
           "joined": "இப்போது {buyer} உங்கள் பெயரையும் மருந்துக் குறிப்பேட்டையும் பார்க்கலாம். இதை எப்போது வேண்டுமானாலும் நிறுத்தலாம்.",
           "stopped": "நிறுத்திவிட்டேன். இப்போது எந்த வாங்குபவரும் உங்கள் மருந்துக் குறிப்பேட்டைப் பார்க்க முடியாது."},
    "kn": {"saved": "ನಿಮ್ಮ ಔಷಧಿ ಡೈರಿಯಲ್ಲಿ ಬರೆದಿದ್ದೇನೆ: {product}, {crop}, {day}.",
           "market": "ಎಚ್ಚರಿಕೆ: {product} ಭಾರತದಲ್ಲಿ ಅನುಮತಿ ಇರುವ ಔಷಧಿ. ಆದರೆ ಇದರಿಂದ {market} {crop} ಬೆಳೆಯನ್ನು ತಿರಸ್ಕರಿಸಬಹುದು. ಇದರ ಬಗ್ಗೆ ನಿಮ್ಮ ಖರೀದಿದಾರರೊಂದಿಗೆ ಮಾತನಾಡಿ.",
           "refused": "ಎಚ್ಚರಿಕೆ: ನಿಮ್ಮ ಖರೀದಿದಾರ {buyer} {product} ಬಳಸಿದ ಬೆಳೆಯನ್ನು ತೆಗೆದುಕೊಳ್ಳುವುದಿಲ್ಲ. ಅವರೊಂದಿಗೆ ಮಾತನಾಡಿ.",
           "wait": "{day} ಕ್ಕಿಂತ ಮೊದಲು ಕೊಯ್ಲು ಮಾಡಬೇಡಿ. ಲೇಬಲ್ ಕೂಡ ನೋಡಿ.",
           "check": "{crop} ಬೆಳೆಗೆ {product} ಸರ್ಕಾರಿ ಪಟ್ಟಿಯಲ್ಲಿ ಸಿಗಲಿಲ್ಲ. ಲೇಬಲ್ ಅನ್ನು ಕೃಷಿ ಅಧಿಕಾರಿಗೆ ತೋರಿಸಿ.",
           "none": "{crop} ಬೆಳೆಯಲ್ಲಿ {product} ಬಗ್ಗೆ ನನ್ನ ಬಳಿ ರಫ್ತು ಎಚ್ಚರಿಕೆ ಇಲ್ಲ. ಅದು ರಫ್ತಿಗೆ ಸುರಕ್ಷಿತ ಎಂದು ಅರ್ಥವಲ್ಲ, ನಿಮ್ಮ ಖರೀದಿದಾರರನ್ನು ಕೇಳಿ.",
           "no_wait": "ಕೊಯ್ಲಿಗೆ ಎಷ್ಟು ದಿನ ಕಾಯಬೇಕು ಎಂದು ಪಟ್ಟಿಯಲ್ಲಿ ಇಲ್ಲ, ಲೇಬಲ್ ನೋಡಿ.",
           "empty": "ನಿಮ್ಮ ಔಷಧಿ ಡೈರಿ ಖಾಲಿ ಇದೆ. ಯಾವ ಔಷಧಿ, ಯಾವ ಬೆಳೆಗೆ, ಯಾವ ದಿನ ಸಿಂಪಡಿಸಿದಿರಿ ಎಂದು ಹೇಳಿ.",
           "list": "ನೀವು ಇತ್ತೀಚೆಗೆ ಸಿಂಪಡಿಸಿದವು: {items}.",
           "joined": "ಈಗ {buyer} ನಿಮ್ಮ ಹೆಸರು ಮತ್ತು ಔಷಧಿ ಡೈರಿಯನ್ನು ನೋಡಬಹುದು. ಇದನ್ನು ಯಾವಾಗ ಬೇಕಾದರೂ ನಿಲ್ಲಿಸಬಹುದು.",
           "stopped": "ನಿಲ್ಲಿಸಿದ್ದೇನೆ. ಈಗ ಯಾವ ಖರೀದಿದಾರರೂ ನಿಮ್ಮ ಔಷಧಿ ಡೈರಿಯನ್ನು ನೋಡಲಾಗದು."},
}


def words(language: str) -> dict:
    return TEXT.get(language, TEXT["en"])


def crop_name(crop: str, language: str) -> str:
    return medicine_answer._crop_name(crop, language)


def warnings(crop: str, product: str, verdict: Dict, language: str) -> List[str]:
    said, names = words(language), {"product": product, "crop": crop_name(crop, language)}
    lines = [said["refused"].format(buyer=b, **names) for b in verdict["refused_by"]]
    if verdict["market"]:
        lines.append(said["market"].format(market=MARKETS[verdict["market"]].get(language, MARKETS[verdict["market"]]["en"]), **names))
    if not verdict["listed"]:
        lines.append(said["check"].format(**names))
    return lines


def details(args: Dict, need_day: bool = True) -> Dict:
    """Checks what was said before the farmer is asked for a yes. Returns clean details, or an error the model can ask about."""
    product = " ".join(str(args.get("product") or "").split())[:80]
    crops = crop_keys(str(args.get("crop") or ""))
    if not letters(product) and not product:
        return {"error": "The medicine is not known.", "what_to_do": "Ask for the name on the packet. Never guess it."}
    if len(crops) != 1:
        return {"error": "The crop is not clear.", "what_to_do": "Ask which one crop it was sprayed on."}
    found = look_up(crops[0], product)
    out = {"crop": crops[0], "product": " + ".join(found["names"]) or product}
    if not need_day:
        return out
    try:
        day = date.fromisoformat(str(args.get("sprayed_on") or ""))
    except ValueError:
        return {"error": "The day of the spray is not known.", "what_to_do": "Ask on which day they sprayed. Never guess it."}
    if not 0 <= (date.today() - day).days <= OLDEST_DAYS:
        return {"error": "The day is in the future or more than a year ago.", "what_to_do": "Ask for the day again."}
    try:
        acres = float(args["acres"]) if args.get("acres") not in (None, "") else None
    except (TypeError, ValueError):
        acres = None
    return {**out, "sprayed_on": day.isoformat(), "acres": acres if acres and 0 < acres <= 1000 else None}


def record(user_id: str, args: Dict, language: str, source: str) -> Dict:
    clean = details(args)
    if clean.get("error"):
        return clean
    day = date.fromisoformat(clean["sprayed_on"])
    spray_id = spray_store.save(user_id, clean["crop"], clean["product"], day, clean["acres"], source)
    verdict = judge(clean["crop"], clean["product"], spray_store.shared_with(user_id))
    said, until = words(language), harvest_from(day, verdict["days"])
    lines = [said["saved"].format(product=clean["product"], crop=crop_name(clean["crop"], language), day=shown(day)),
             *warnings(clean["crop"], clean["product"], verdict, language)]
    if until and until > date.today():
        lines.append(said["wait"].format(day=shown(until)))
    elif verdict["listed"] and not until:
        lines.append(said["no_wait"])
    return {"saved": True, "spray_id": spray_id, "status": verdict["status"], "say": " ".join(lines)}


def ask_export(user_id: str, args: Dict, language: str) -> Dict:
    clean = details(args, need_day=False)
    if clean.get("error"):
        return clean
    crop, product = clean["crop"], clean["product"]
    verdict = judge(crop, product, spray_store.shared_with(user_id) if user_id else [])
    lines = warnings(crop, product, verdict, language)
    if not lines:
        lines = [words(language)["none"].format(product=product, crop=crop_name(crop, language))]
    return {"status": verdict["status"], "say": " ".join(lines)}


def with_verdict(spray: Dict, buyers: List[dict]) -> Dict:
    """One diary entry for a page, with what is known about it."""
    day = spray["sprayed_on"] if isinstance(spray["sprayed_on"], date) else date.fromisoformat(spray["sprayed_on"])
    verdict = judge(spray["crop"], spray["product"], buyers)
    until = harvest_from(day, verdict["days"])
    return {**spray, "sprayed_on": day.isoformat(), "status": verdict["status"], "market": verdict["market"], "refused_by": verdict["refused_by"],
            "harvest_from": until.isoformat() if until else None, "waiting": bool(until and until > date.today())}


def read_out(user_id: str, language: str) -> Dict:
    rows = spray_store.of_farmer(user_id, 3) if user_id else []
    said = words(language)
    if not rows:
        return {"say": said["empty"]}
    items = "; ".join(f"{r['product']}, {crop_name(r['crop'], language)}, {shown(r['sprayed_on'])}" for r in rows)
    return {"say": said["list"].format(items=items)}


def for_buyer(buyer: Dict) -> List[Dict]:
    """Each farmer who agreed, worst first. risk: avoid, check, waiting, empty or no_warning. It is only what the farmer told us."""
    order = ["avoid", "check", "waiting", "empty", "no_warning"]
    out = []
    for farmer in spray_store.farmers_of(buyer["buyer_id"]):
        sprays = [with_verdict(s, [buyer]) for s in farmer["sprays"]]
        found = {s["status"] for s in sprays}
        risk = ("avoid" if "avoid" in found else "check" if "check" in found or farmer["removed"] else "waiting" if any(s["waiting"] for s in sprays)
                else "no_warning" if sprays else "empty")
        out.append({**farmer, "sprays": sprays, "risk": risk})
    return sorted(out, key=lambda f: (order.index(f["risk"]), f["name"]))


_DONE = re.compile(r"\b(sprayed|i applied|we applied)\b|కొట్టాను|కొట్టాం|కొట్టాము|కొట్టేశా|(?:పిచికారీ|స్ప్రే) ?చేశా|मारी|मारा|छिड़का(?!व)|(?:छिड़काव|स्प्रे) (?:किया|कर दिया|की)", re.I)
_ASKING = re.compile(r"\?|\b(what|which|when|how|why|should|can|but|still)\b|ఏమి|ఏం |ఎప్పుడు|ఎలా|ఎందుకు|ఇంకా|కానీ|क्या|कब|कैसे|क्यों|लेकिन|फिर भी", re.I)
_EXPORT = re.compile(r"\bexport\w*\b|ఎగుమతి|निर्यात|एक्सपोर्ट|ఎక్స్‌?పోర్ట్|ஏற்றுமதி|ರಫ್ತು", re.I)


def must_use(text: str) -> str:
    """The tool a sentence clearly needs, or ''. Without this, "I sprayed acephate" was answered with more medicines."""
    names = [n for n in letters(text).split() if any(n in row[1] for row in _register())]
    if not names:
        return ""
    if _EXPORT.search(text):
        return "check_export_risk"
    return "record_spray" if _DONE.search(text) and not _ASKING.search(text) else ""
