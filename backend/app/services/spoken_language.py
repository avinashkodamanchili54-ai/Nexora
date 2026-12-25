# -*- coding: utf-8 -*-
"""Which language the farmer is speaking now, so the answer comes back in the same one.

A single short word ("yes", "ok", a number) never changes the language: it is said the same way in every language.
"""

import re
import unicodedata
from typing import Iterable

_SCRIPTS = {"te": r"[\u0C00-\u0C7F]", "hi": r"[\u0900-\u097F]", "ta": r"[\u0B80-\u0BFF]", "kn": r"[\u0C80-\u0CFF]"}
_SCRIPTS = {k: re.compile(v) for k, v in _SCRIPTS.items()}


def _words(text: str) -> list:
    return re.sub(r"[^\w\s\u0900-\u0DFF']", " ", unicodedata.normalize("NFC", text or "").lower().replace("\u200c", "")).split()


# Small English words. The browser listens in one language, so English reaches us in Telugu or Hindi letters
# ("హౌ మచ్ యూరియా"). Words that also mean something in Telugu or Hindi, such as మీ and इस, are left out.
_ENGLISH = set(_words("""
what whats how is are the my your you for of when where why which can should do does please tell i want have has with and much many this
that to in it not will give need help about on a an me we our was there if or
వాట్ వాట్స్ హౌ ఈజ్ ఇజ్ ఆర్ ద మై యు యూ యువర్ ఫర్ ఆఫ్ వెన్ వేర్ వై విచ్ కెన్ కాన్ షుడ్ షుల్డ్ డు డూ డస్ ప్లీజ్ టెల్ ఐ వాంట్ హావ్ హ్యావ్ హాస్ విత్ అండ్ మచ్ మెనీ దిస్ దట్ టు టూ ఇట్ నాట్ విల్ గివ్ నీడ్ హెల్ప్ అబౌట్
व्हाट वॉट हाउ हाऊ इज इज़ द माय माई यू योर फॉर ऑफ वेन व्हेन वेयर व्हेयर व्हाई कैन शुड डू डज प्लीज टेल आई वांट हैव विद एंड मच मेनी दिस दैट टू इट नॉट विल गिव नीड हेल्प अबाउट
"""))
_NAMES = {
    "te": r"telugu|తెలుగు|तेलुगु|तेलुगू", "hi": r"hindi|హిందీ|हिंदी|हिन्दी", "en": r"english|ఇంగ్లీష్|ఇంగ్లిష్|ఇంగ్లీషు|अंग्रेज़ी|अंग्रेजी|इंग्लिश",
    "ta": r"tamil(?! ?nadu)|తమిళం|तमिल(?!नाडु)|தமிழ்(?!நாடு)|தமிழில்", "kn": r"kannada|కన్నడ|कन्नड़|कन्नड|ಕನ್ನಡ"}
_NAMES = {k: re.compile(unicodedata.normalize("NFC", v)) for k, v in _NAMES.items()}
_ASK = re.compile(r"\b(speak|talk|answer|reply|say|tell|change|switch)\b|మాట్లాడ|చెప్ప|మార్చ|बोल|बात|बता|जवाब|பேசு|சொல்|ಮಾತನಾಡ|ಹೇಳ")


def follow(text: str, current: str, known: Iterable[str]) -> str:
    """The language to answer this sentence in. `current` when the sentence does not show another one clearly."""
    words = _words(text)
    clean = " ".join(words)
    known = set(known)
    if len(words) <= 8 and _ASK.search(clean):   # "speak in English", said in any language
        asked = [code for code, name in _NAMES.items() if name.search(clean)]
        if len(asked) == 1 and asked[0] in known:
            return asked[0]
    if len(words) < 3:
        return current
    english = sum(w in _ENGLISH for w in words)
    if "en" in known and english >= 2 and english >= 0.3 * len(words):
        return "en"
    letters = sum(c.isalpha() for c in clean) or 1
    for code, script in _SCRIPTS.items():
        if code in known and len(script.findall(clean)) > 0.6 * letters:
            return code
    return current
