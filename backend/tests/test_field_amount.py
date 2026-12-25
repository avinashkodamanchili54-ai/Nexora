"""Amounts for the farmer's own land are worked out by code, and only those may be said."""

import json

import pytest

from app.services import call_safety, call_tools, field_amount, medicine_answer as med
from app.services.farm_context import About


@pytest.mark.parametrize("text, acres", [
    ("నాకు రెండు ఎకరాలు ఉంది", 2), ("my 0.5 acre field", 0.5), ("అర ఎకరా", 0.5), ("आधा एकड़", 0.5), ("50 cents", 0.5), ("0 acres", None),
    ("900 acres", None), ("how much urea", None)])
def test_the_acres_a_farmer_says(text, acres):
    assert field_amount.said(text) == acres


@pytest.mark.parametrize("dose, acres, per, total", [
    ("50-100", 0.5, "hectare", "10-20"), ("125", 0.5, "hectare", "25"), ("40", 2.4711, "hectare", "40"), ("25", 2, "acre", "50"), ("0.750", 0.5, "hectare", "0.15")])
def test_the_sum(dose, acres, per, total):
    assert field_amount.needed(dose, acres, per) == total


def test_it_never_goes_above_the_printed_dose():
    for dose in (7, 33, 125, 666, 875, 1250, 2500):
        for acres in (0.1, 0.35, 0.5, 1, 1.7, 3, 12):
            assert float(field_amount.needed(str(dose), acres)) <= dose * acres / field_amount.ACRES_IN_HECTARE + 1e-9


def test_guide_amounts_but_not_yields_or_ratios():
    text = "Apply 60 kg N/ha in splits. The yield is 5000 kg/ha. Use zinc sulphate 25 kg per hectare."
    found = field_amount.from_guides([text], 0.5)
    assert [f["for_this_land"] for f in found] == ["about 12 kg N for 0.5 acres", "about 5 kg for 0.5 acres"]
    assert "zinc sulphate" in found[1]["guide_says"]


def test_register_answer_for_this_land():
    assert "For your 0.5 acres: about 10-20 grams, in about" in med.look_up("chilli", "thrips", acres=0.5)["say"]
    unknown = med.look_up("chilli", "thrips")["say"]
    assert "For your" not in unknown and med.TEXT["en"]["ask_acres"] in unknown
    talk = [{"role": "user", "content": "medicine for thrips in chilli"}, {"role": "assistant", "content": unknown}]
    assert "For your 2 acres" in med.straight_answer("I have two acres", talk, "en", acres=2)


def test_a_bare_question_uses_the_last_photo_but_never_over_what_the_farmer_named():
    photo = "Paddy (Rice) — Rice Blast"
    assert "per hectare" in med.straight_answer("which medicine?", [], "en", photo=photo)
    assert med.straight_answer("which medicine?", [], "en") is None
    before = [{"role": "user", "content": "my tomato is sick"}]
    assert med.straight_answer("which medicine?", before, "en", photo=photo) is None
    assert med.straight_answer("what medicine for the strange purple dust on it", [], "en", photo=photo) is None


@pytest.mark.parametrize("disease, said, never", [
    ("blast", "per hectare", "No medicine cures"), ("tungro", "No medicine cures", "per hectare"),
    ("grape_esca_black_measles", "I found no spray", "Pull out"), ("bacterial_panicle_blight", "I found no spray", "per hectare")])
def test_advice_for_a_photo_result(disease, said, never):
    text = med.for_disease(disease, "X", "en", 1)
    assert said in text and never not in text and "1800-180-1551" in text


def test_a_healthy_leaf_has_no_medicine():
    assert med.for_disease("normal", "X", "en", 1) == "" == med.for_disease("tomato_healthy", "X", "en", 1)


TOOL = json.dumps({"passages": [{"text": "Apply urea 40 kg per hectare."}],
                   "for_this_land": [{"guide_says": "urea 40 kg per hectare", "for_this_land": "about 8 kg for 0.5 acres"}]})


@pytest.mark.parametrize("reply, allowed", [
    ("Use 40 kg urea per hectare, so about 8 kg for your 0.5 acres.", True), ("For your 0.5 acres use 8 kg of urea.", True),
    ("మీ 0.5 ఎకరాలకు 8 కిలోల యూరియా వేయండి.", True), ("మీ అర ఎకరాకు 8 కిలోల యూరియా వేయండి.", True), ("హెక్టారుకు 40 కిలోల యూరియా వేయండి.", True),
    ("For your 0.5 acres use 40 kg of urea.", False),            # the amount for a hectare, five times too much
    ("మీ 0.5 ఎకరాలకు 40 కిలోల యూరియా వేయండి.", False),
    ("Use 40 kg urea per acre.", False),                          # "0.5 acres" does not make it a dose for an acre
    ("For your 0.5 acres use 9 kg of urea.", False), ("For your 2 acres use 8 kg of urea.", False)])
def test_only_the_worked_out_amount_may_be_said(reply, allowed):
    assert call_safety.copied_from(reply, [TOOL]) is allowed


async def _found(*_):
    return {"passages": [{"text": "Apply urea 40 kg per hectare."}]}


@pytest.mark.parametrize("known, amounts", [
    (About(farms=((0.5, ("rice",)),)), ["about 8 kg for 0.5 acres"]), (About(farms=((0.5, ("rice",)), (3.0, ("chilli",)))), ["about 8 kg for 0.5 acres"]),
    (About(farms=((0.5, ("rice",)), (3.0, ("rice",)))), None), (About(farms=((0.5, ("rice",)),), said_acres=1.0), ["about 16 kg for 1 acres"]), (None, None)])
def test_a_guide_search_works_out_the_farmers_land(monkeypatch, known, amounts):
    import asyncio
    monkeypatch.setattr(call_tools, "_guide", _found)
    result = json.loads(asyncio.run(call_tools.run("search_farming_guide", json.dumps({"question": "urea dose", "crop": "rice"}), known=known)))
    assert (amounts is None and "for_this_land" not in result) or [a["for_this_land"] for a in result["for_this_land"]] == amounts


def test_nitrogen_phosphorus_potash_is_three_amounts_not_one():
    text = "Apply N, P2O5 and K2O @ 80: 60: 40 kg /ha during kharif and @ 120: 60:40 kg /ha during rabi."
    kharif, rabi = field_amount.from_guides([text], 0.5)
    assert "about 16 kg nitrogen, about 12 kg phosphorus, about 8 kg potash" in kharif["for_this_land"] and "kharif" in kharif["guide_says"]
    assert "about 24 kg nitrogen" in rabi["for_this_land"] and "about 52 kg urea" in rabi["for_this_land"] and "rabi" in rabi["guide_says"]
    assert field_amount.from_guides(["Fertilizer grade 19:19:19, 5 kg per plant"], 1) == []
    tool = json.dumps({"for_this_land": [rabi]})
    assert call_safety.copied_from("మీ 0.5 ఎకరాలకు సుమారు 52 కిలోల యూరియా వేయండి.", [tool])
    assert not call_safety.copied_from("మీ 0.5 ఎకరాలకు 120 కిలోల యూరియా వేయండి.", [tool])


def test_a_fertiliser_question_gets_only_fertiliser_amounts_of_the_farmers_state(monkeypatch):
    import asyncio
    from types import SimpleNamespace as Hit
    page = "Rice. Apply N, P2O5 and K2O @ 120: 60:40 kg /ha during rabi. Apply zeolite at 50 kg/ha in fish ponds."
    hits = [Hit(collection="state_guide", section="Rice", text=page, state="Andhra Pradesh", source="AP"), Hit(collection="state_guide", section="Rice", text=page.replace("120", "175"), state="Kerala", source="KL")]
    monkeypatch.setattr(call_tools, "_guide", _found)
    monkeypatch.setattr(call_tools.knowledge_service, "search", lambda *a, **k: hits)
    known = About(state="Andhra Pradesh", farms=((0.5, ("rice",)),))
    result = json.loads(asyncio.run(call_tools.run("search_farming_guide", json.dumps({"question": "how much urea", "crop": "rice"}), known=known)))
    assert [p["source"] for p in result["passages"] if "source" in p] == ["AP"] and len(result["for_this_land"]) == 1
    assert "about 52 kg urea" in result["for_this_land"][0]["for_this_land"]
