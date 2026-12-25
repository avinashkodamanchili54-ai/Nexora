"""Every language file must carry the same keys.

A key present in English and missing in Telugu does not fall back visibly -- the farmer sees the
raw key, or English, in the middle of a Telugu screen. This is cheap to get wrong by hand and
cheap to catch here.
"""
import json
from pathlib import Path

LOCALES = Path(__file__).resolve().parents[2] / "frontend" / "public" / "locales"
LANGS = ["en", "hi", "kn", "ta", "te"]


def _flat(d, prefix=""):
    out = set()
    for k, v in d.items():
        out |= _flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}"}
    return out


def _load(lang):
    return json.loads((LOCALES / lang / "translation.json").read_text(encoding="utf-8"))


def test_all_five_languages_exist():
    for lang in LANGS:
        assert (LOCALES / lang / "translation.json").exists(), lang


def test_every_language_has_the_same_keys():
    keys = {lang: _flat(_load(lang)) for lang in LANGS}
    base = keys["en"]
    for lang in LANGS[1:]:
        missing = sorted(base - keys[lang])
        extra = sorted(keys[lang] - base)
        assert not missing, f"{lang} is missing {missing}"
        assert not extra, f"{lang} has keys English does not: {extra}"


def test_no_value_is_left_in_english_by_accident():
    """A translated file whose value equals the English one is usually an untranslated stub."""
    en = _load("en")
    for lang in ("hi", "kn", "ta", "te"):
        other = _load(lang)
        for key in ("result.symptoms", "result.causes", "result.treatments",
                    "result.preventions", "weather.advisory", "scan.unavailable"):
            a, b = en, other
            for part in key.split("."):
                a, b = a[part], b[part]
            assert a != b, f"{lang} {key} is still the English text"


def test_the_farmer_facing_blocks_are_present():
    for lang in LANGS:
        d = _load(lang)
        for block in ("result", "weather", "scan", "field"):
            assert block in d, f"{lang} has no {block} block"
