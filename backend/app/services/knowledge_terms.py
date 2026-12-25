"""Crop names and restricted pesticides, shared by the knowledge base build and by search."""

import re
import unicodedata
from typing import Dict, List

# Banned, withdrawn or allowed only in narrow uses in Indian farming. Some (carbofuran 3% CG) are still in
# the CIB&RC register, so register rows are not checked against this list, but free-text advice is. Old call-centre answers, the 2007-08 ICAR
# report and even some training pages still recommend them. An agronomist should review this list.
_RESTRICTED = {
    "endosulfan": "endosul[fp]han|endosul[fp]an|thiodan", "carbofuran": "carbofuran|furadan",
    "triazophos": "tria[zs]ophos", "phorate": "phorate|thimet", "dichlorvos": "dichlorvos|ddvp|nuvan",
    "methyl parathion": "(methyl )?parathion|metacid", "phosphamidon": "phosphamidon|dimecron",
    "monocrotophos": "monocrot?o?t?o?ph?[aou]s|monocil|nuvacron", "alachlor": "alachlor", "trifluralin": "trifluralin",
    "fenitrothion": "fenitrothion|sumithion", "fenthion": "fenthion", "diazinon": "diazinon",
    "carbaryl": "[ck]arba[a-z]{0,2}r[iy]l|sevin", "benomyl": "benomyl|benlate", "tridemorph": "tridemorph|calixin",
    "linuron": "linuron", "fenarimol": "fenarimol", "thiometon": "thiometon", "dicofol": "dicofol|kelthane",
    "dinocap": "dinocap|karathane", "methomyl": "methomyl|lannate", "aldrin": "aldrin", "dieldrin": "dieldrin",
    "chlordane": "chlordane", "heptachlor": "heptachlor", "BHC": "bhc|benzene hexachloride", "lindane": "lindane",
    "aldicarb": "aldicarb", "captafol": "captafol", "paraquat dimethyl sulphate": "paraquat dimethyl",
    "ethyl mercury chloride": "ethyl mercury chloride|agallol|emisan|ceresan", "DDT": "ddt",
    "streptomycin": "strepto(my|cy)[a-z]*|plant[oa]my[a-z]*", "tetracycline": "tetracycline",
}
_RESTRICTED_RE = {name: re.compile(rf"\b({pattern})\b", re.I) for name, pattern in _RESTRICTED.items()}


# The same names in Telugu and Devanagari script, by their first letters, because spellings vary.
_RESTRICTED_LOCAL = {
    "monocrotophos": "మోనోక్రో|మోనోక్రొ|मोनोक्रो", "carbofuran": "కార్బోఫ్యూ|కార్బోఫ్యు|కార్బొఫు|కార్బోఫు|కార్బొఫ్యూ|फ्यूराडान|कार्बोफ्यू|कार्बोफु",
    "endosulfan": "ఎండోసల్ఫా|एंडोसल्फा|एन्डोसल्फा", "phorate": "ఫోరేట్|फोरेट", "dichlorvos": "డైక్లోరోవాస్|డైక్లోర్వాస్|डाइक्लोरवॉ|डाईक्लोरो|नुवान",
    "triazophos": "ట్రైజోఫాస్|ट्रायजोफॉस|ट्राइजोफॉस", "streptomycin": "ప్లాంటోమై|స్ట్రెప్టో|स्ट्रेप्टो", "carbaryl": "కార్బరిల్|కార్బారిల్|कार्बारिल|कार्बेरिल",
}
_RESTRICTED_LOCAL_RE = {name: re.compile(unicodedata.normalize("NFC", p)) for name, p in _RESTRICTED_LOCAL.items()}


def restricted_in(text: str) -> List[str]:
    clean = unicodedata.normalize("NFC", text or "")
    return [name for name, pattern in _RESTRICTED_RE.items()
            if pattern.search(clean) or (name in _RESTRICTED_LOCAL_RE and _RESTRICTED_LOCAL_RE[name].search(clean))]


# English names match whole words. Telugu, Hindi, Tamil and Kannada names match at the start of a word,
# because endings are joined to the noun. A speaker of each language should check them.
_CROPS: Dict[str, str] = {
    "rice": "rice|paddy|dhan|వరి|धान|चावल|நெல்|ಭತ್ತ",
    "wheat": "wheat|గోధుమ|गेहूं|गेहूँ|கோதுமை|ಗೋಧಿ",
    "maize": "maize|corn|మొక్కజొన్న|मक्का|मक्के|மக்காச்சோள|ಮೆಕ್ಕೆಜೋಳ",
    "cotton": "cotton|kapas|ప్రత్తి|పత్తి|कपास|பருத்தி|ಹತ್ತಿ",
    "chilli": "chill?i(es)?|chill?y|mirchi|mirch|మిర్చి|మిరప|मिर्च|மிளகாய்|ಮೆಣಸಿನ",
    "tomato": "tomato(es)?|టమాట|టమోట|टमाटर|தக்காளி|ಟೊಮೆಟೊ|ಟೊಮ್ಯಾಟೊ",
    "potato": "potato(es)?|aloo|బంగాళాదుంప|ఆలుగడ్డ|आलू|உருளைக்கிழங்கு|ಆಲೂಗಡ್ಡೆ",
    "brinjal": "brinjals?|eggplant|aubergine|వంకాయ|వంగ|बैंगन|கத்தரி|ಬದನೆ",
    "okra": "okra|bhindi|bhendi|lady'?s? ?finger|బెండ|भिंडी|வெண்டை|ಬೆಂಡೆ",
    "onion": "onions?|ఉల్లి|प्याज|வெங்காய|ಈರುಳ್ಳಿ",
    "groundnut": "ground ?nuts?|peanuts?|వేరుశనగ|मूंगफली|நிலக்கடலை|வேர்க்கடலை|ಕಡಲೆಕಾಯಿ|ಶೇಂಗಾ",
    "sugarcane": "sugar ?cane|చెరకు|गन्ना|गन्ने|கரும்பு|ಕಬ್ಬು",
    "soybean": "soya ?beans?|soybeans?|సోయాబీన్|सोयाबीन|சோயா|ಸೋಯಾ",
    "pigeonpea": "pigeon ?pea|red ?gram|arhar|tur|కంది|अरहर|तुअर|துவரை|ತೊಗರಿ",
    "chickpea": "chick ?pea|bengal ?gram|gram|chana|శనగ|चना|चने|கொண்டைக்கடலை|ಕಡಲೆ",
    "black gram": "black ?gram|urd ?bean|urad|urd|మినుము|మినప|उड़द|உளுந்து|ಉದ್ದು",
    "green gram": "green ?gram|mung ?bean|moong|పెసర|मूंग|பாசிப்பயறு|ಹೆಸರು",
    "mustard": "mustard|ఆవాలు|सरसों|கடுகு|ಸಾಸಿವೆ",
    "mango": "mango(es)?|మామిడి|आम के|आम की|आम में|மாம்பழ|மாமர|ಮಾವು|ಮಾವಿನ",
    "banana": "bananas?|అరటి|केला|केले|வாழை|ಬಾಳೆ",
    "grape": "grapes?|ద్రాక్ష|अंगूर|திராட்சை|ದ್ರಾಕ್ಷಿ",
    "apple": "apples?|ఆపిల్|सेब|ஆப்பிள்|ಸೇಬು",
    "citrus": "citrus|acid lime|lime|lemon|orange|mandarin|నిమ్మ|బత్తాయి|नींबू|संतरा|எலுமிச்சை|ನಿಂಬೆ",
    "pomegranate": "pomegranate|దానిమ్మ|अनार|மாதுளை|ದಾಳಿಂಬೆ",
    "papaya": "papaya|బొప్పాయి|पपीता|பப்பாளி|ಪಪ್ಪಾಯಿ",
    "cabbage": "cabbage|క్యాబేజీ|पत्ता गोभी|पत्तागोभी|முட்டைக்கோஸ்|ಎಲೆಕೋಸು",
    "cauliflower": "cauliflower|కాలీఫ్లవర్|फूलगोभी|காலிஃபிளவர்|ಹೂಕೋಸು",
    "cucumber": "cucumber|gherkin|దోస|खीरा|வெள்ளரி|ಸೌತೆ",
    "watermelon": "water ?melon|పుచ్చ|तरबूज|தர்பூசணி|ಕಲ್ಲಂಗಡಿ",
    "bitter gourd": "bitter ?gourd|కాకర|करेला|करेले|பாகற்காய்|ಹಾಗಲಕಾಯಿ",
    "coconut": "coconut|కొబ్బరి|नारियल|தென்னை|தேங்காய்|ತೆಂಗು|ತೆಂಗಿನ",
    "turmeric": "turmeric|పసుపు పంట|పసుపులో|हल्दी|மஞ்சள் பயிர்|ಅರಿಶಿನ",
    "ginger": "ginger|అల్లం|अदरक|இஞ்சி|ಶುಂಠಿ",
    "tea": "tea|టీ తోట|चाय|தேயிலை|ಚಹಾ", "coffee": "coffee|కాఫీ|कॉफी|காபி|ಕಾಫಿ",
    "cumin": "cumin|jeera|జీలకర్ర|जीरा|சீரக|ಜೀರಿಗೆ",
    "sorghum": "sorghum|jowar|జొన్న|ज्वार|சோளம்|ಜೋಳ",
    "pearl millet": "pearl ?millet|bajra|cumbu|సజ్జ|बाजरा|கம்பு|ಸಜ್ಜೆ",
    "sunflower": "sunflower|పొద్దుతిరుగుడు|सूरजमुखी|சூரியகாந்தி|ಸೂರ್ಯಕಾಂತಿ",
    "sesame": "sesame|sesamum|til|నువ్వు|तिल|எள்|ಎಳ್ಳು",
    "pea": "peas?|బఠానీ|मटर|பட்டாணி|ಬಟಾಣಿ", "rose": "roses?|గులాబీ|गुलाब|ரோஜா|ಗುಲಾಬಿ",
    "pepper": "black pepper|మిరియాల|काली मिर्च|மிளகு|ಕಾಳುಮೆಣಸು",
    "cardamom": "cardamom|ఏలకు|इलायची|ஏலக்காய்|ಏಲಕ್ಕಿ", "cashew": "cashew(?: ?nuts?)?|జీడి|काजू|முந்திரி|ಗೇರು",
    "tobacco": "tobacco|పొగాకు|तंबाकू|புகையிலை|ತಂಬಾಕು", "safflower": "safflower|కుసుమ|कुसुम",
    "castor": "castor|ఆముదం|अरंडी|ஆமணக்கு|ಹರಳು", "barley": "barley|जौ", "jute": "jute|जूट",
    "carrot": "carrots?|క్యారెట్|गाजर|கேரட்|ಕ್ಯಾರೆಟ್", "guava": "guava|జామ|अमरूद|கொய்யா|ಸೀಬೆ",
    "bean": "(?:french |cluster |field )?beans?|చిక్కుడు|सेम|பீன்ஸ்|ಹುರುಳಿಕಾಯಿ", "cowpea": "cow ?pea|అలసంద|लोबिया|தட்டைப்பயறு|ಅಲಸಂದೆ",
    "capsicum": "capsicum|bell pepper|క్యాప్సికం|शिमला मिर्च|குடைமிளகாய்|ದೊಣ್ಣೆ ಮೆಣಸಿನ", "pineapple": "pine ?apple|అనాస|अनानास|அன்னாசி|ಅನಾನಸ್",
    "bottle gourd": "bottle ?gourd|సొరకాయ|ఆనపకాయ|लौकी|சுரைக்காய்|ಸೋರೆಕಾಯಿ", "arecanut": "areca ?nut|పోక|सुपारी|பாக்கு|ಅಡಿಕೆ",
    # Added with the state guides.
    "finger millet": "finger ?millet|ragi|రాగులు|రాగి (?:పంట|చేను|పైరు)|చోడి|मंडुआ|रागी|கேழ்வரகு|ರಾಗಿ", "foxtail millet": "foxtail ?millet|korra|కొర్ర|कंगनी|தினை|ನವಣೆ",
    "lentil": "lentils?|masur|masoor|मसूर", "linseed": "linseed|flax ?seed|अलसी", "horse gram": "horse ?gram|kulthi|ఉలవ|कुल्थी|कुलथी|கொள்ளு|ಹುರಳಿ",
    "garlic": "garlic|వెల్లుల్లి|लहसुन|பூண்டு|ಬೆಳ್ಳುಳ್ಳಿ", "coriander": "coriander|ధనియా|కొత్తిమీర|धनिया|கொத்தமல்லி|ಕೊತ್ತಂಬರಿ", "fenugreek": "fenugreek|methi|మెంతి|मेथी|வெந்தய|ಮೆಂತ್ಯ",
    "sapota": "sapota|chiku|chikoo|సపోటా|चीकू|சப்போட்டா|ಸಪೋಟ", "drumstick": "drum ?sticks?|moringa|మునగ|सहजन|முருங்கை|ನುಗ್ಗೆ", "litchi": "litchi|lychee|लीची",
    "custard apple": "custard ?apple|seethaphal|sitaphal|సీతాఫల|सीताफल|शरीफा|சீத்தாப்பழ|ಸೀತಾಫಲ", "amla": "amla|aonla|ఉసిరి|आंवला|நெல்லிக்காய்|ನೆಲ್ಲಿಕಾಯಿ", "ber": "ber|jujube|రేగు పండు|बेर",
    "jackfruit": "jack ?fruit|పనస|कटहल|பலா|ಹಲಸಿನ", "sweet potato": "sweet ?potato(?:es)?|చిలగడదుంప|शकरकंद|சர்க்கரைவள்ளி|ಗೆಣಸು", "tapioca": "tapioca|cassava|కర్రపెండలం|कसावा|மரவள்ளி|ಮರಗೆಣಸು",
    "radish": "radish|ముల్లంగి|मूली|முள்ளங்கி|ಮೂಲಂಗಿ", "beetroot": "beet ?root|బీట్|चुकंदर|பீட்ரூட்", "ridge gourd": "ridge ?gourd|బీర(?:కాయ| పంట| తోట)|तोरई|பீர்க்க|ಹೀರೆಕಾಯಿ",
    "pumpkin": "pumpkin|గుమ్మడి|कद्दू|பூசணி|ಕುಂಬಳ", "marigold": "marigold|బంతి (?:పూ|తోట|పంట)|गेंदा|சாமந்தி|ಚೆಂಡು ಹೂ", "jasmine": "jasmine|malligai|మల్లె|चमेली|மல்லிகை|ಮಲ್ಲಿಗೆ",
    "chrysanthemum": "chrysanthemum|చామంతి|गुलदाउदी|ಸೇವಂತಿಗೆ", "oat": "oats?|जई", "oil palm": "oil ?palm|ఆయిల్ ?పామ్|पाम ऑयल", "mulberry": "mulberry|మల్బరీ|शहतूत|மல்பெரி|ಹಿಪ್ಪುನೇರಳೆ",
}


def _pattern(names: str) -> re.Pattern:
    names = unicodedata.normalize("NFC", names)
    parts = names.split("|")
    latin = [p for p in parts if p.isascii()]
    local = [p for p in parts if not p.isascii()]
    pattern = rf"\b(?:{'|'.join(latin)})\b"
    if local:
        pattern += rf"|(?<!\w)(?:{'|'.join(map(re.escape, local))})"
    return re.compile(pattern, re.I)


CROP_NAMES = frozenset(_CROPS)
_CROP_RE = {key: _pattern(names) for key, names in _CROPS.items()}
# A longer name that contains a shorter one: "black gram" is not chickpea, "काली मिर्च" is not chilli.
_INSIDE = {"chickpea": ("black gram", "green gram", "pigeonpea"), "chilli": ("pepper", "capsicum"), "pea": ("chickpea", "pigeonpea", "cowpea"), "apple": ("pineapple", "custard apple"),
           "potato": ("sweet potato",),
           "sorghum": ("maize",)}


def crop_keys(text: str) -> List[str]:
    """Which crops a text names. Pest names such as 'tobacco caterpillar' are not crops."""
    clean = unicodedata.normalize("NFC", text or "")
    clean = re.sub(r"tobacco (caterpillar|cut ?worm|mosaic|decoction)|rose (scale|aphid)|castor oil|rice (gruel|water|bran|husk)"
                   r"|neem|potato dextrose|marigold trap|(chilli|garlic)[ -]+(paste|extract)", " ", clean, flags=re.I)
    found = {}
    for key, pattern in _CROP_RE.items():
        spans = [m.span() for m in pattern.finditer(clean)]
        if spans:
            found[key] = spans
    for short, longer in _INSIDE.items():
        if short in found:
            covering = [s for name in longer for s in found.get(name, [])]
            found[short] = [a for a in found[short] if not any(b[0] <= a[0] and a[1] <= b[1] for b in covering)]
            if not found[short]:
                del found[short]
    return list(found)


# --- Pests, diseases and weeds -------------------------------------------------
# English names (also used to read the register's "target" column) and local names. The app's small search
# model does not know most local names, and a wrong match here would mean a wrong pesticide.
# A speaker of each language should check them.
_PESTS: Dict[str, tuple] = {
    "blast": (r"\bblasts?\b|pyricularia", "అగ్గి ?తెగులు|బ్లాస్ట్|झोंका|झुलसा ब्लास्ट|ब्लास्ट|குலை ?நோய்|ಬೆಂಕಿ ರೋಗ"),
    "brown plant hopper": (r"brown plant ?hopp?ers?|\bbph\b", "సుడి ?దోమ|भूरा फुदका|भूरा माहू|புகையான்|ಕಂದು ಜಿಗಿ"),
    "sheath blight": (r"sheath (blight|bight)|rhizoctonia solani", "పాము ?పొడ|पर्णच्छद अंगमारी|शीथ ब्लाइट|இலையுறை கருகல்"),
    "bacterial leaf blight": (r"bacterial (leaf )?blight|\bblb\b", "ఎండాకు ?తెగులు|जीवाणु झुलसा|பாக்டீரியா இலை ?கருகல்"),
    "brown spot": (r"brown (leaf )?spot", "గోధుమ (రంగు )?మచ్చ|भूरा धब्बा|பழுப்பு புள்ளி|ಕಂದು ಚುಕ್ಕೆ"),
    "stem borer": (r"stem ?borers?", "కాండం తొలుచు|కాండం తొలిచే|तना छेदक|தண்டு ?துளைப்பான்|தண்டுத் ?துளைப்பான்|ಕಾಂಡ ಕೊರೆ"),
    "leaf folder": (r"leaf ?folders?|leaf ?rollers?", "ఆకు ?చుట్టు|ఆకు ?ముడత|पत्ती लपेटक|இலை ?சுருட்டு|ಎಲೆ ಸುರುಳಿ"),
    "gall midge": (r"gall ?midge", "ఉల్లికోడు|गॉल मिज|ஆனைக்கொம்பன்"),
    "hispa": (r"hispa", "హిస్పా|हिस्पा"),
    "thrips": (r"\bthrips?\b", "తామర ?పురుగు|త్రిప్స్|थ्रिप्स|இலைப்பேன்|ಥ್ರಿಪ್ಸ್"),
    "aphid": (r"\baphids?\b", "పేను ?బంక|(?<!भूरा )माहू|चेपा|मोयला|அசுவினி|ಗಿಡ ?ಹೇನು"),
    "whitefly": (r"white ?fl(y|ies)", "తెల్ల ?దోమ|सफेद मक्खी|வெள்ளை ?ஈ|ಬಿಳಿ ನೊಣ"),
    "jassid": (r"\bjass?ids?\b|leaf ?hoppers?", "పచ్చ ?దోమ|हरा तेला|हरा फुदका|जैसिड|தத்துப்பூச்சி|ಹಸಿರು ಜಿಗಿ"),
    "mealybug": (r"mealy ?bugs?", "పిండి ?నల్లి|मिलीबग|மாவுப்பூச்சி|ಹಿಟ್ಟು ತಿಗಣೆ"),
    "mite": (r"\bmites?\b", "(?<!పిండి)(?<!పిండి )నల్లి|लाल मकड़ी|माइट|சிலந்தி|ನುಸಿ"),
    "fruit borer": (r"(fruit|shoot|pod) ?(and|&)? ?(fruit|shoot)? ?borers?", "కాయ ?తొలుచు|కాయ తొలిచే|फल छेदक|फली छेदक|காய் ?துளைப்பான்|பழத் ?துளைப்பான்|ಕಾಯಿ ಕೊರೆ"),
    "bollworm": (r"boll ?worms?", "గులాబీ రంగు పురుగు|శనగ పచ్చ ?పురుగు|गुलाबी सुंडी|காய்ப்புழு|ಕಾಯಿ ?ಕೊರಕ"),
    "armyworm": (r"army ?worms?|spodoptera", "కత్తెర పురుగు|లద్దె పురుగు|फॉल आर्मी|सैनिक कीट|படைப்புழு|ಸೈನಿಕ ಹುಳು"),
    "cutworm": (r"cut ?worms?", "कटुआ"),
    "diamondback moth": (r"diamond ?back|\bdbm\b", "डायमंड बैक"),
    "leaf miner": (r"leaf ?miners?", "ఆకు తొలుచు|लीफ माइनर|पर्ण सुरंगक|இலைத் ?துளைப்பான்"),
    "termite": (r"termites?", "చెద ?(పురుగు|లు)|दीमक|கரையான்|ಗೆದ್ದಲು"),
    "fruit fly": (r"fruit ?fl(y|ies)", "పండు ?ఈగ|फल मक्खी|பழ ?ஈ|ಹಣ್ಣಿನ ನೊಣ"),
    "nematode": (r"nematodes?", "నులి ?పురుగు|सूत्रकृमि|நூற்புழு"),
    "leaf curl": (r"leaf ?curl", "ఆకు ?ముడత|पत्ती मोड़|पर्ण कुंचन|இலை ?சுருள்|ಎಲೆ ಮುದುಡು"),
    "late blight": (r"late blight", "లేట్ బ్లైట్|पछेती (झुलसा|अंगमारी)"),
    "early blight": (r"early blight", "ఎర్లీ బ్లైట్|अगेती (झुलसा|अंगमारी)"),
    "powdery mildew": (r"powdery ?mildew", "బూడిద ?తెగులు|चूर्णिल|छाछ्या|(?<!அடிச்)சாம்பல் ?நோய்|ಬೂದಿ ರೋಗ"),
    "downy mildew": (r"downy ?mildew", "బూజు ?తెగులు|मृदुरोमिल|डाउनी|அடிச்சாம்பல்"),
    "anthracnose": (r"anthracnose|fruit ?rot|die ?back", "కాయ ?కుళ్|పండు ?కుళ్|फल सड़न|एन्थ्रेक्नोज|பழ ?அழுகல்"),
    "wilt": (r"\bwilt", "ఎండు ?తెగులు|వాడు ?తెగులు|उकठा|வாடல்|ಸೊರಗು"),
    "root rot": (r"root ?rot|damping", "వేరు ?కుళ్|నారు ?కుళ్|जड़ सड़न|வேர் ?அழுகல்|வேரழுகல்"),
    "leaf spot": (r"leaf ?spots?|tikka", "ఆకు ?మచ్చ|టిక్కా|पत्ती धब्बा|टिक्का|இலைப் ?புள்ளி|ಎಲೆ ಚುಕ್ಕೆ"),
    "rust": (r"\brusts?\b", "తుప్పు ?తెగులు|रतुआ|गेरुई|துரு ?நோய்|ತುಕ್ಕು"),
    "smut": (r"\bsmuts?\b", "కాటుక ?తెగులు|कंडुआ|कंडवा|கரிப்பூட்டை"),
    "weed": (r"\bweeds?\b|weedicide|herbicide", "కలుపు|खरपतवार|களை|ಕಳೆ"),
}
_PEST_EN = {key: re.compile(en, re.I) for key, (en, _) in _PESTS.items()}
_PEST_ANY = {key: re.compile(f"{en}|{unicodedata.normalize('NFC', local)}", re.I) for key, (en, local) in _PESTS.items()}


# Natural farming preparations, spelled as the guides spell them.
_PREPARATIONS = {
    "neemastra": "నీమాస్త్ర|नीमास्त्र|நீமாஸ்திர|ನೀಮಾಸ್ತ್ರ", "jeevamrit jivamrit": "జీవామృ|జీవామ్రు|जीवामृत|ஜீவாமிர்த|ಜೀವಾಮೃತ",
    "ghanajivamrit": "ఘన ?జీవామృ|घन ?जीवामृत|கன ?ஜீவாமிர்த|ಘನ ?ಜೀವಾಮೃತ", "beejamrit bijamrit": "బీజామృ|बीजामृत|பீஜாமிர்த|ಬೀಜಾಮೃತ",
    "brahmastra": "బ్రహ్మాస్త్ర|ब्रह्मास्त्र|பிரம்மாஸ்திர|ಬ್ರಹ್ಮಾಸ್ತ್ರ", "agniastra": "అగ్ని ?అస్త్ర|అగ్నాస్త్ర|अग्नि ?अस्त्र|अग्न्यास्त्र|அக்னி ?அஸ்திர|ಅಗ್ನಿ ?ಅಸ್ತ್ರ",
    "dashaparni ark": "దశపర్ణి|दशपर्णी|தசபர்ணி|ದಶಪರ್ಣಿ",
}
# The guides and farmers spell these many ways in English: jeevamrit, jivamrit, jiwamrita, jeevamrutha.
_PREPARATIONS_EN = {
    "neemastra": r"neem ?asth?ra", "jeevamrit jivamrit": r"j(ee|i)[vw]amr", "ghanajivamrit": r"ghana? ?j(ee|i)[vw]amr",
    "beejamrit bijamrit": r"b(ee|i)jamr", "brahmastra": r"brahma?sth?ra", "agniastra": r"agni ?a?sth?ra", "dashaparni ark": r"das(h|a)*parni",
}
_PREPARATION_RE = {
    name: re.compile(f"{_PREPARATIONS_EN[name]}|{unicodedata.normalize('NFC', local)}", re.I) for name, local in _PREPARATIONS.items()
}


def preparation_names(text: str) -> List[str]:
    clean = unicodedata.normalize("NFC", text or "")
    found = [name for name, pattern in _PREPARATION_RE.items() if pattern.search(clean)]
    if "ghanajivamrit" in found:  # the solid kind has its own recipe, and its name contains the other one
        found.remove("jeevamrit jivamrit")
    return found


# What a question is about, in the words the English guides use. The search model links these poorly across languages.
_TOPICS = {
    "sowing time sowing period": "(విత్త|నాట)\w* ?.{0,12}(సమయ|కాల|ఎప్పుడు)|ఎప్పుడు (విత్త|నాట)|(बुवाई|बुआई|बोने|रोपाई).{0,20}(समय|कब)|कब (बोएं|बोना|बुवाई)|(விதை|நடவு).{0,14}(நேரம்|காலம்|எப்போது)|ಬಿತ್ತನೆ.{0,12}(ಸಮಯ|ಕಾಲ|ಯಾವಾಗ)",
    "varieties recommended": "రకాలు|రకం|किस्म|प्रजाति|ரகங்கள்|இரகம்|ரகம்|ತಳಿ", "irrigation": "నీటి ?(తడి|పారుదల)|తడులు|सिंचाई|பாசன|ನೀರಾವರಿ",
    "fertilizer": "ఎరువు|खाद|उर्वरक|உரம்|ಗೊಬ್ಬರ", "seed rate": "విత్తన ?(మోతాదు|పరిమాణం)|बीज (दर|की मात्रा)|விதை அளவு|ಬೀಜ ಪ್ರಮಾಣ",
    "harvest": "కోత ఎప్పుడు|పంట కోత|कटाई|அறுவடை|ಕೊಯ್ಲು",
}
_TOPIC_RE = {topic: re.compile(unicodedata.normalize("NFC", local)) for topic, local in _TOPICS.items()}


def topic_words(text: str) -> List[str]:
    clean = unicodedata.normalize("NFC", text or "")
    return [topic for topic, pattern in _TOPIC_RE.items() if pattern.search(clean)]


def pest_keys(text: str) -> List[str]:
    clean = unicodedata.normalize("NFC", text or "")
    return [key for key, pattern in _PEST_ANY.items() if pattern.search(clean)]


def target_keys(target: str, category: str) -> List[str]:
    """Which pests a register row covers. Every herbicide row covers weeds, whatever species it lists."""
    return [key for key, pattern in _PEST_EN.items() if pattern.search(target)] + (["weed"] if category == "herbicide" else [])


_ORGANIC = re.compile(unicodedata.normalize("NFC", r"\borganic|\bnatural|without (chemical|pesticide)|సేంద్రియ|ప్రకృతి|जैविक|प्राकृतिक|இயற்கை|ಸಾವಯವ|ನೈಸರ್ಗಿಕ"), re.I)


def wants_organic(text: str) -> bool:
    return bool(_ORGANIC.search(unicodedata.normalize("NFC", text or "")))


_NOT_ADVICE = re.compile(r"&#\d+;|\?{4}|abandon|test call|\bawa[jz]\b|call (cut|drop|disconnect)|disconnected|blank call|wrong number"
                         r"|details given|thank(s| ?you)|\bprices?\b|\bmarket\b|contact (to )?(the )?(kvk|agri|nearest)", re.I)


# True on the day of the call only. Weather, prices and scheme dates must come from a live source.
_DATED_QUERY = re.compile(r"\bweather|\bma?ou?sa?m\b|मौसम|हवामान|వాతావరణ|வானிலை|હવામાન|\brain ?fall\b|forecast|\bmandi\b|\bmsp\b|\bbhav\b|\bbhaw\b|भाव\b"
                          r"|install?ment|kisan sam+an|\b[pc]\.?m\.?\W{0,3}kisan|beneficiary|rythu? ?b[ah]", re.I)
_DATED_ANSWER = re.compile(r"today we expect|\bimd\b|next \d+ days? .{0,20}(rain|weather)|chance of rain|\brs\.? ?/? ?(q|quintal)\b|₹? ?\d+ ?/ ?(qt|quintal)\b"
                           r"|\binstall?ment", re.I)
# The operator says that they answered, or sends the farmer elsewhere, but the advice itself was not written down.
_EMPTY = re.compile(r"(given|gave|give|explain\w*|provided|told|answer\w*)\W+(\w+\W+){0,3}(details?|information|info|briefly|data)\b|(details?|information) (is |are |was )?(given|provided)"
                    r"|explained briefly|transfer+(ed)?\b|irrelevant|incomplete call|other state call|level ?-? ?2|ધન્યવાદ|\bcontact|call (again |back )?(after|later|tom)|visit (your |the |nearby |nearest )", re.I)
# Private: mobile numbers, 12-digit Aadhaar-like numbers and scheme registration numbers such as AB123456789.
_PRIVATE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)|(?<!\d)\d{4} ?\d{4} ?\d{4}(?!\d)|\b[A-Z]{2} ?\d{9}\b", re.I)
_LIVE = re.compile(r"\bprices?\b|market rate|today.{0,12}rate|ధర|कीमत|दाम|விலை|ಬೆಲೆ|(will|is) it (going to )?rain|rain.{0,15}(today|tomorrow)|(today|tomorrow).{0,15}rain"
                   r"|(రేపు|ఈరోజు|ఈ రోజు).{0,20}(వర్షం|వాన)|(कल|आज).{0,20}(बारिश|वर्षा)|రైతు ?(బంధు|భరోసా)|పీఎం ?కిసాన్|पीएम ?किसान|किसान सम्मान|किस्त", re.I)


def asks_live(question: str) -> bool:
    """Weather, prices and scheme payments change daily, so an old call must not answer them."""
    clean = unicodedata.normalize("NFC", question or "")
    return bool(_LIVE.search(clean) or _DATED_QUERY.search(clean))


def useless_call(query: str, answer: str) -> bool:
    """Call-centre rows with no farming advice in them: dropped calls, broken text, answers that were true only that day."""
    text = answer.strip()
    return (len(text) < 12 or bool(_NOT_ADVICE.search(query) or _NOT_ADVICE.search(answer[:80]))
            or bool(_DATED_QUERY.search(query) or _DATED_ANSWER.search(text) or _PRIVATE.search(f"{query} {text}"))
            or (len(text) < 130 and bool(_EMPTY.search(text))) or (len(text) < 65 and "धन्यवाद" in text))
