"""Selling crop waste by voice. The farmer gets the whole price; the buyer pays our commission on top of it.

No price is ever estimated here: the only prices said are the ones a buyer has offered.
"""
import re
from datetime import date
from typing import Dict, Optional

from app.data import field_store, waste_store
from app.services.case_flow import yes_or_no
from app.services.knowledge_terms import crop_keys
from app.services.spray_diary import crop_name, shown

COMMISSION = 0.05   # of the farmer's price, paid by the buyer
MIN_PRICE, MAX_PRICE = 100, 50000   # rupees a tonne; anything else is a typing mistake

# A speaker of each language must check these before real farmers rely on them.
KINDS = {
    "straw": {"en": "straw", "te": "గడ్డి", "hi": "पुआल", "ta": "வைக்கோல்", "kn": "ಹುಲ್ಲು"},
    "stalks": {"en": "stalks", "te": "కట్టెలు", "hi": "डंठल", "ta": "தண்டுகள்", "kn": "ಕಡ್ಡಿಗಳು"},
    "husk": {"en": "husk or shells", "te": "పొట్టు", "hi": "भूसी या छिलका", "ta": "உமி", "kn": "ಹೊಟ್ಟು"},
    "cobs": {"en": "cobs", "te": "కండెలు", "hi": "भुट्टे की गुल्ली", "ta": "சக்கைகள்", "kn": "ದಿಂಡುಗಳು"},
    "leaves": {"en": "leaves", "te": "ఆకులు", "hi": "पत्तियाँ", "ta": "இலைகள்", "kn": "ಎಲೆಗಳು"},
    "other": {"en": "crop waste", "te": "పంట వ్యర్థాలు", "hi": "फसल का कचरा", "ta": "பயிர்க் கழிவு", "kn": "ಬೆಳೆ ತ್ಯಾಜ್ಯ"},
}
TEXT = {
    "en": {"listed": "Your waste is listed for sale: {what}, {place}. When a buyer offers a price, you can hear it here. Please keep it dry and do not burn it.",
           "none": "You have no crop waste for sale. Tell me the crop, how many acres and your village.",
           "waiting": "{what}: no offer yet.", "best": "{what}: {buyer} offers {price} rupees a tonne.",
           "how": "To accept, say: accept the offer.", "agreed": "{what}: you agreed with {buyer} at {price} rupees a tonne.",
           "accepted": "Agreed with {buyer} at {price} rupees a tonne. They will call you. Check the weight yourself, and take the money before the load leaves."},
    "te": {"listed": "మీ వ్యర్థాలను అమ్మకానికి పెట్టాను: {what}, {place}. కొనుగోలుదారు ధర చెప్పినప్పుడు ఇక్కడే వినవచ్చు. తడవకుండా ఉంచండి, కాల్చవద్దు.",
           "none": "మీ పంట వ్యర్థాలు ఏవీ అమ్మకానికి లేవు. పంట, ఎన్ని ఎకరాలు, మీ ఊరు చెప్పండి.",
           "waiting": "{what}: ఇంకా ఎవరూ ధర చెప్పలేదు.", "best": "{what}: {buyer} టన్నుకు {price} రూపాయలు ఇస్తామంటున్నారు.",
           "how": "ఒప్పుకోవాలంటే, ధర ఒప్పుకుంటున్నాను అని చెప్పండి.", "agreed": "{what}: {buyer} తో టన్నుకు {price} రూపాయలకు ఒప్పుకున్నారు.",
           "accepted": "{buyer} తో టన్నుకు {price} రూపాయలకు ఒప్పందం అయింది. వారు మీకు ఫోన్ చేస్తారు. బరువు మీరే చూసుకోండి, బండి వెళ్ళే ముందే డబ్బు తీసుకోండి."},
    "hi": {"listed": "आपका फसल अवशेष बिक्री के लिए लिख दिया: {what}, {place}. खरीदार दाम बताएगा तो आप यहीं सुन सकते हैं। इसे सूखा रखें, जलाएँ नहीं।",
           "none": "आपका कोई फसल अवशेष बिक्री के लिए नहीं है। फसल, कितने एकड़ और अपना गाँव बताइए।",
           "waiting": "{what}: अभी कोई दाम नहीं आया।", "best": "{what}: {buyer} {price} रुपये प्रति टन दे रहे हैं।",
           "how": "मंज़ूर हो तो कहें, दाम मंज़ूर है।", "agreed": "{what}: {buyer} से {price} रुपये प्रति टन पर बात पक्की है।",
           "accepted": "{buyer} से {price} रुपये प्रति टन पर बात पक्की हुई। वे आपको फोन करेंगे। वज़न खुद देखें और गाड़ी जाने से पहले पैसे ले लें।"},
    "ta": {"listed": "உங்கள் பயிர்க் கழிவை விற்பனைக்குப் பதிவு செய்தேன்: {what}, {place}. வாங்குபவர் விலை சொன்னால் இங்கே கேட்கலாம். நனையாமல் வையுங்கள், எரிக்க வேண்டாம்.",
           "none": "விற்பனைக்கு உங்கள் பயிர்க் கழிவு எதுவும் இல்லை. பயிர், எத்தனை ஏக்கர், உங்கள் ஊர் சொல்லுங்கள்.",
           "waiting": "{what}: இன்னும் யாரும் விலை சொல்லவில்லை.", "best": "{what}: {buyer} ஒரு டன்னுக்கு {price} ரூபாய் தருகிறார்கள்.",
           "how": "ஏற்க, விலையை ஏற்கிறேன் என்று சொல்லுங்கள்.", "agreed": "{what}: {buyer} உடன் ஒரு டன்னுக்கு {price} ரூபாய்க்கு ஒப்புக்கொண்டீர்கள்.",
           "accepted": "{buyer} உடன் ஒரு டன்னுக்கு {price} ரூபாய்க்கு ஒப்பந்தம் ஆனது. அவர்கள் உங்களை அழைப்பார்கள். எடையை நீங்களே பாருங்கள், வண்டி செல்லும் முன் பணம் வாங்குங்கள்."},
    "kn": {"listed": "ನಿಮ್ಮ ಬೆಳೆ ತ್ಯಾಜ್ಯವನ್ನು ಮಾರಾಟಕ್ಕೆ ಇಟ್ಟಿದ್ದೇನೆ: {what}, {place}. ಖರೀದಿದಾರರು ಬೆಲೆ ಹೇಳಿದಾಗ ಇಲ್ಲಿಯೇ ಕೇಳಬಹುದು. ಒಣಗಿಸಿ ಇಡಿ, ಸುಡಬೇಡಿ.",
           "none": "ಮಾರಾಟಕ್ಕೆ ನಿಮ್ಮ ಬೆಳೆ ತ್ಯಾಜ್ಯ ಇಲ್ಲ. ಬೆಳೆ, ಎಷ್ಟು ಎಕರೆ, ನಿಮ್ಮ ಊರು ಹೇಳಿ.",
           "waiting": "{what}: ಇನ್ನೂ ಯಾರೂ ಬೆಲೆ ಹೇಳಿಲ್ಲ.", "best": "{what}: {buyer} ಒಂದು ಟನ್‌ಗೆ {price} ರೂಪಾಯಿ ಕೊಡುತ್ತಾರೆ.",
           "how": "ಒಪ್ಪಲು, ಬೆಲೆ ಒಪ್ಪುತ್ತೇನೆ ಎಂದು ಹೇಳಿ.", "agreed": "{what}: {buyer} ಜೊತೆ ಒಂದು ಟನ್‌ಗೆ {price} ರೂಪಾಯಿಗೆ ಒಪ್ಪಿದ್ದೀರಿ.",
           "accepted": "{buyer} ಜೊತೆ ಒಂದು ಟನ್‌ಗೆ {price} ರೂಪಾಯಿಗೆ ಒಪ್ಪಂದವಾಗಿದೆ. ಅವರು ನಿಮಗೆ ಫೋನ್ ಮಾಡುತ್ತಾರೆ. ತೂಕ ನೀವೇ ನೋಡಿ, ಗಾಡಿ ಹೋಗುವ ಮೊದಲು ಹಣ ತೆಗೆದುಕೊಳ್ಳಿ."},
}
_NO_CROP = {"error": "The crop is not clear.", "what_to_do": "Ask which one crop the waste is from."}


def words(language: str) -> dict:
    return TEXT.get(language, TEXT["en"])


def named(crop: str, kind: str, language: str) -> str:
    return f"{crop_name(crop, language)} {KINDS[kind].get(language, KINDS[kind]['en'])}"


def _number(value, most: float) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 < number <= most else None


def _saved_place(user_id: str) -> str:
    for field in field_store.list_fields(user_id) if user_id else []:
        land = field.get("land") if isinstance(field.get("land"), dict) else {}
        if place := land.get("village") or field.get("district"):
            return str(place)
    return ""


def details(user_id: str, args: Dict) -> Dict:
    crops = crop_keys(str(args.get("crop") or ""))
    if len(crops) != 1:
        return _NO_CROP
    acres, tonnes = _number(args.get("acres"), 1000), _number(args.get("tonnes"), 5000)
    if not acres and not tonnes:
        return {"error": "The amount is not known.", "what_to_do": "Ask from how many acres the waste is. Never guess it."}
    place = " ".join(str(args.get("place") or "").split())[:80] or _saved_place(user_id)
    if not place:
        return {"error": "The village is not known.", "what_to_do": "Ask which village the waste is in."}
    kind = str(args.get("kind") or "").strip().lower()
    try:
        ready = date.fromisoformat(str(args.get("ready_on") or ""))
    except ValueError:
        ready = None
    return {"crop": crops[0], "kind": kind if kind in KINDS else "straw" if crops[0] in ("rice", "wheat") else "other",
            "acres": acres, "tonnes": tonnes, "place": place, "ready_on": ready.isoformat() if ready else None}


def list_lot(user_id: str, args: Dict, language: str) -> Dict:
    clean = details(user_id, args)
    if clean.get("error"):
        return clean
    ready = date.fromisoformat(clean["ready_on"]) if clean["ready_on"] else None
    lot = waste_store.add(user_id, clean["crop"], clean["kind"], clean["acres"], clean["tonnes"], clean["place"], ready)
    return {"saved": True, "lot_id": lot, "say": words(language)["listed"].format(what=named(clean["crop"], clean["kind"], language), place=clean["place"])}


def rupees(price) -> str:
    return f"{float(price):.0f}"


def read_offers(user_id: str, language: str) -> Dict:
    said, lines, can_accept = words(language), [], False
    for lot in [x for x in (waste_store.of_farmer(user_id) if user_id else []) if x["status"] in ("open", "agreed")][:3]:
        what = named(lot["crop"], lot["kind"], language)
        if not lot["offers"]:
            lines.append(said["waiting"].format(what=what))
            continue
        best = lot["offers"][0]
        can_accept = can_accept or lot["status"] == "open"
        lines.append(said["best" if lot["status"] == "open" else "agreed"].format(what=what, buyer=best["buyer"], price=rupees(best["price"])))
    return {"say": " ".join([*lines, *([said["how"]] if can_accept else [])]) or said["none"]}


def best_offer(user_id: str, crop: str = "") -> Dict:
    """The offer a spoken "I accept" means. With offers on two lots the farmer is asked which one, never guessed."""
    wanted = crop_keys(crop or "")
    lots = [x for x in waste_store.of_farmer(user_id) if x["status"] == "open" and x["offers"]] if user_id else []
    if len(lots) > 1 and wanted:
        lots = [x for x in lots if x["crop"] in wanted]
    if not lots:
        return {"error": "There is no offer to accept.", "what_to_do": "Say that no buyer has offered a price yet."}
    if len(lots) > 1:
        return {"error": "There are offers on more than one lot.", "what_to_do": "Ask which crop's waste they mean.", "crops": [x["crop"] for x in lots]}
    best = lots[0]["offers"][0]
    return {"offer_id": best["offer_id"], "buyer": best["buyer"], "price": rupees(best["price"]), "exact_price": float(best["price"]),
            "crop": lots[0]["crop"], "kind": lots[0]["kind"]}


def accept(user_id: str, args: Dict, language: str) -> Dict:
    if not waste_store.accept(user_id, str(args.get("offer_id") or ""), args.get("exact_price") or 0):
        return {"error": "This offer has changed or is no longer open."}
    return {"saved": True, "say": words(language)["accepted"].format(buyer=args["buyer"], price=args["price"])}


_WASTE = re.compile(r"\b(straw|stubble|stalks?|husks?|residues?|(?:crop|farm|agricultur\w+) waste|parali)\b|గడ్డి|వ్యర్థ|కట్టెలు|కట్టె|పొట్టు|पराली|पुआल|डंठल|भूस[ाी]|अवशेष"
                    r"|வைக்கோல்|கழிவு|தண்டு|ಹುಲ್ಲು|ತ್ಯಾಜ್ಯ|ಕಡ್ಡಿ", re.I)
_SELL = re.compile(r"\b(sell|sale|selling|buyers?|cash)\b|అమ్మ|కొన(?:ేవా|ుగోలు)|बेच|बिक्री|விற்|ಮಾರ", re.I)
_OFFER = re.compile(r"\b(offers?|offered)\b|ఆఫర్|ధర (?:చెప్పా|వచ్చి)|ऑफर|दाम (?:आया|मिला)|சலுகை|ಆಫರ್", re.I)
_ACCEPT = re.compile(r"\baccept\w*\b|ఒప్పుకుంటు|मंज़ूर|मंजूर|ஏற்கிறேன்|ಒಪ್ಪುತ್ತೇನೆ", re.I)
_NOT = re.compile(r"\b(not|don'?t|never|no)\b|వద్దు|లేదు|नहीं|வேண்டாம்|இல்லை|ಬೇಡ|ಇಲ್ಲ", re.I)
_PRICE = re.compile(r"\b(offers?|price)\b|ధర|ఆఫర్|दाम|ऑफर|விலை|ಬೆಲೆ|ಆಫರ್", re.I)


# Run by code as soon as they are asked for. Left to the model, it once told a farmer the price was accepted and saved nothing.
BY_CODE = ("get_waste_offers", "accept_waste_offer")


def must_use(text: str, last: str = "") -> str:
    """`last` is what we said just before: a plain yes to an offer read out means they want to accept it."""
    if last and any(last.rstrip().endswith(said["how"]) for said in TEXT.values()) and yes_or_no(text) == "yes":
        return "accept_waste_offer"
    if _ACCEPT.search(text) and _PRICE.search(text) and "?" not in text and not _NOT.search(text):
        return "accept_waste_offer"
    if not _WASTE.search(text):
        return ""
    return "get_waste_offers" if _OFFER.search(text) else "sell_crop_waste" if _SELL.search(text) else ""


__all__ = ["BY_CODE", "COMMISSION", "accept", "best_offer", "details", "list_lot", "must_use", "read_offers", "shown"]
