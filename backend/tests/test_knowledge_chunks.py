"""Pre-build check of the chunks. Light: reads the saved page text, loads no AI model.

Expected values were read by eye from the PDF pages. If one fails, do not build the vectors:
a dose credited to the wrong crop or product is the worst mistake this knowledge base can make.
"""

import pytest

from app.services.knowledge_terms import crop_keys, restricted_in
from scripts import build_knowledge_base as kb


def _pages(category_or_title):
    source = next(s for s in kb.SOURCES if category_or_title in (s.category, s.title.split(":")[0]))
    try:
        path = kb.find_pdf(source, kb.SOURCE_DIR)
    except SystemExit:
        pytest.skip("no PDFs here")
    if not (kb.CACHE_DIR / f"{kb.file_digest(path)[:16]}-v{kb.EXTRACT_VERSION}.json").exists():
        pytest.skip("PDF pages not read yet; run the build first")
    return source, kb.read_pdf(path, source.first_page, 1)


@pytest.mark.parametrize("category,product,crop,target,dose,days", [
    ("fungicide", "Amisulbrom 20% SC", "Potato", "Late blight", "500", "19"),
    ("fungicide", "Azoxystrobin 23% SC", "Chilli", "Powdery mildew", "500 ml", "5"),
    ("fungicide", "Azoxystrobin 18.2% w/w + Cyproconazole 7.3% w/w SC", "Rice", "Sheath Blight", "1 %", "55"),
    ("fungicide", "Valifenalate 6% + Mancozeb 60% WG", "Potato", "Late blight", "2000 to 2500", "20 days"),
    ("insecticide", "Acephate 75 % SP", "Cotton", "Jassids", "390", "15"),
    ("insecticide", "Acephate 75 % SP", "Cotton", "Bollworms", "780", "15"),
    ("insecticide", "Acephate 50 % + Imidacloprid 01.80 % SP", "Chilli", "Fruit borer", "1000", "03"),
    ("herbicide", "Pyrazosulfuron Ethyl 10% WP", "Transplanted Rice", "Cyperus", "100-150", "95"),
    ("herbicide", "Triafamone 20% + Ethoxysulfuron l0% WG", "Transplanted Rice", "Echinochloa", "225", "83"),
    ("bio-insecticide", "Azadirachtin 0.15% EC", "Rice (Paddy)", "Stem borer", "1500-2500", "05"),
])
def test_dose_belongs_to_the_right_crop_and_product(category, product, crop, target, dose, days):
    source, pages = _pages(category)
    rows = [r for r in kb.register_records(pages, category)
            if r["product"].startswith(product) and r["crop"] == crop and target.lower() in r["target"].lower()]
    assert [(r["product_dose"], r["waiting_days"], r["reliable"]) for r in rows] == [(dose, days, True)]


@pytest.mark.parametrize("category", ["fungicide", "insecticide", "herbicide", "growth regulator", "bio-fungicide", "bio-insecticide"])
def test_unreadable_rows_never_show_a_dose(category):
    source, pages = _pages(category)
    records = kb.register_records(pages, category)
    doubtful = [r for r in records if not r["reliable"]]
    assert len(doubtful) < 0.25 * len(records)
    assert not any("dose as printed" in kb.register_chunk(source, r)["text"] for r in doubtful)


def test_recipes_keep_their_own_ingredients():
    source, pages = _pages("NCONF Natural Farming")
    chunks = kb.prose_chunks(pages, source)

    def recipe(name):
        return " ".join(c["text"] for c in chunks if name in c["section"])

    assert "Neem Leaves - 5 Kg" in recipe("NEEMASTRA") and "Neem Leaves - 3 Kg" not in recipe("NEEMASTRA")
    assert "Neem Leaves - 3 Kg" in recipe("BRAHMASTRA")
    assert "Neem Leaves" not in recipe("GHANAJIVAMRIT")


def test_prose_chunks_fit_the_model():
    for title in ("NCONF Natural Farming", "NCONF Organic Package of Practices", "ICAR Annual Report 2007-08"):
        source, pages = _pages(title)
        assert max(len(c["embed"].split()) for c in kb.prose_chunks(pages, source)) < 330


def test_terms():
    assert crop_keys("మిరపలో తెగులు") == ["chilli"] and crop_keys("Black gram") == ["black gram"]
    assert crop_keys("धान में रोग") == ["rice"] and crop_keys("Tobacco caterpillar") == []
    assert restricted_in("5 g Furadan in water") == ["carbofuran"] and not restricted_in("neem oil")


def test_a_dose_needs_both_readers():
    def use():
        return kb._record("fungicide", "Captan 75% WP", 4, crop="Chilli", target="Fruit rot", product_dose="2000gm", waiting_days="8")

    def check(product, cells):
        record = use()
        kb.confirm([record], {"4": [{"product": product, "cells": cells}]})
        return record["reliable"]

    assert check("Captan 75% WP", ["Chilli", "Fruit rot", "2000 gm", "8"])
    assert not check("Captan 75% WP", ["Chilli", "Fruit rot", "1000 gm", "8"])
    assert not check("Thiram 75% WS", ["Chilli", "Fruit rot", "2000 gm", "8"])


def test_the_same_advice_for_two_states_is_kept():
    from scripts.build_knowledge_base import drop_repeats
    text = "Use improved high yielding soybean varieties and treat the seed before sowing in the last week of June"
    chunks = [{"collection": "state_guide", "title": "ICAR", "section": "Soybean", "crops": ["soybean"], "state": s, "text": text}
              for s in ("Maharashtra", "Madhya Pradesh", "Madhya Pradesh")]
    assert [c["state"] for c in drop_repeats(chunks)] == ["Maharashtra", "Madhya Pradesh"]


def test_only_a_crop_or_subject_starts_a_new_topic():
    from scripts.build_knowledge_base import _topic
    def topic(text, bold=True):
        return _topic({"text": text, "bold": bold, "size": 12}, 12)
    assert topic("II.  GROUNDNUT") == "GROUNDNUT" and topic("7. SAPOTA") == "SAPOTA" and topic("Livestock") == "Livestock"
    assert not any(topic(t) for t in ("NIPPING", "GAP FILLING", "Seed treatment", "wheat crop", "DISCLAIMER", "Rice – Rice", "Weed management in rice nursery"))
    assert topic("Rice", bold=False) is None


def test_files_listed_in_sources_json_are_included(tmp_path):
    import json
    from scripts.build_knowledge_base import find_pdf, more_sources
    assert more_sources(tmp_path) == []
    (tmp_path / "Odisha [2026].pdf").write_bytes(b"%PDF")
    listing = tmp_path / "sources.json"
    listing.write_text(json.dumps([{"file": "Odisha [2026].pdf", "title": "OUAT", "state": "Odisha", "first_page": 9}]))
    source = more_sources(tmp_path)[0]
    assert (source.state, source.kind, source.first_page) == ("Odisha", "state", 9) and find_pdf(source, tmp_path).name == "Odisha [2026].pdf"
    listing.write_text(json.dumps([{"file": "Odisha [2026].pdf", "title": "OUAT"}]))
    with pytest.raises(SystemExit):
        more_sources(tmp_path)
