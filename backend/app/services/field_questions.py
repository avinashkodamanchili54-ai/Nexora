"""Three things a farmer can check with their own eyes and hands, for each disease we diagnose.

Why these exist: a photo model gives a ranked guess. When its top two are close, the farmer is the
only one who can settle it - they are standing in the field and the model is not. So we ask about
things that are plainly visible or felt, never about anything needing a lab or a hand lens.

Each question is written so that YES points at one disease and only that one. A question both
diseases would answer yes to decides nothing and is not worth a farmer's time.

The answers never overrule the photo on their own: `weigh()` adjusts the ranking, and a
disagreement between what the farmer sees and what the photo says is reported as a disagreement,
which is a reason to call an expert.

Translations: Telugu is written out for paddy, the first crop and the first state. Other languages
fall back to English until a speaker of each has checked them - the same rule this project already
applies to the call agent's sentences. Nothing here is machine-translated at run time, because a
mistranslated symptom question would quietly produce a wrong diagnosis.
"""
from typing import Dict, List, NamedTuple, Optional


class Question(NamedTuple):
    key: str
    text: Dict[str, str]        # language code -> question
    points_to: str              # disease_id this question confirms when the answer is yes
    weight: float               # how strongly a yes counts, 0-1


def _q(key, en, te, points_to, weight=0.5):
    return Question(key, {"en": en, "te": te}, points_to, weight)


# Three per disease. Ordered so the most decisive is asked first, in case the farmer stops early.
QUESTIONS: Dict[str, List[Question]] = {
    "bacterial_leaf_blight": [
        _q("blb_ooze",
           "Early in the morning, cut an affected leaf. Does a milky or sticky drop come out of the cut end?",
           "తెల్లవారుజామున, తెగులు సోకిన ఆకును కత్తిరించండి. కత్తిరించిన చివర నుండి పాలవంటి లేదా జిగురు వంటి చుక్క వస్తుందా?",
           "bacterial_leaf_blight", 0.8),
        _q("blb_margin",
           "Do the yellow or white dry stripes start at the leaf edge or tip and run downward, with wavy edges?",
           "పసుపు లేదా తెలుపు ఎండు చారలు ఆకు అంచు లేదా కొన నుండి మొదలై కిందికి, వంకర అంచులతో వ్యాపిస్తున్నాయా?",
           "bacterial_leaf_blight", 0.6),
        _q("blb_urea",
           "Did you apply extra urea or nitrogen in the last two weeks?",
           "గత రెండు వారాలలో అదనంగా యూరియా లేదా నత్రజని ఎరువు వేశారా?",
           "bacterial_leaf_blight", 0.3),
    ],
    "bacterial_leaf_streak": [
        _q("bls_translucent",
           "Hold the leaf up against the sunlight. Do the thin streaks look see-through?",
           "ఆకును సూర్యకాంతికి ఎదురుగా పట్టుకోండి. సన్నని చారలు అద్దంలా అవతలి వైపు కనిపిస్తున్నాయా?",
           "bacterial_leaf_streak", 0.8),
        _q("bls_between_veins",
           "Are the streaks thin and straight, running between the leaf veins rather than along the edge?",
           "చారలు సన్నగా, నిటారుగా, ఆకు ఈనెల మధ్య ఉన్నాయా? అంచు వెంబడి కాదా?",
           "bacterial_leaf_streak", 0.6),
        _q("bls_beads",
           "When the leaf is dry, are there tiny yellow or amber beads sitting on the streaks?",
           "ఆకు ఎండినప్పుడు, చారలపై చిన్న పసుపు లేదా గోధుమ రంగు పూసలు ఉన్నాయా?",
           "bacterial_leaf_streak", 0.5),
    ],
    "blast": [
        _q("blast_shape",
           "Are the spots shaped like a grain of rice or a diamond, with a grey centre and a brown border?",
           "మచ్చలు బియ్యపు గింజ లేదా వజ్రం ఆకారంలో, మధ్యలో బూడిద రంగు, చుట్టూ గోధుమ రంగు అంచుతో ఉన్నాయా?",
           "blast", 0.8),
        _q("blast_neck",
           "Look where the panicle joins the stem. Is that neck black or brown, with the panicle bending or breaking?",
           "కంకి కాండానికి కలిసే చోటు చూడండి. ఆ మెడ నల్లగా లేదా గోధుమ రంగులో ఉండి, కంకి వంగి లేదా విరిగి ఉందా?",
           "blast", 0.7),
        _q("blast_weather",
           "Have the last few nights been cool with heavy dew or fog in the morning?",
           "గత కొన్ని రాత్రులు చల్లగా ఉండి, ఉదయం దట్టమైన మంచు లేదా పొగమంచు ఉందా?",
           "blast", 0.3),
    ],
    "brown_spot": [
        _q("bs_sesame",
           "Are the brown spots round or oval, like sesame seeds, scattered evenly over the whole leaf?",
           "గోధుమ రంగు మచ్చలు నువ్వుల గింజల్లా గుండ్రంగా లేదా అండాకారంలో, ఆకు అంతటా సమానంగా వ్యాపించి ఉన్నాయా?",
           "brown_spot", 0.7),
        _q("bs_ring",
           "Does each spot have a dark brown ring around a lighter grey or tan centre?",
           "ప్రతి మచ్చకు మధ్యలో లేత బూడిద రంగు ఉండి, చుట్టూ ముదురు గోధుమ రంగు వలయం ఉందా?",
           "brown_spot", 0.6),
        _q("bs_old_leaves",
           "Did the older, lower leaves get these spots first, before the young leaves?",
           "లేత ఆకుల కంటే ముందుగా కింది, ముదురు ఆకులకు ఈ మచ్చలు వచ్చాయా?",
           "brown_spot", 0.4),
    ],
    "bacterial_panicle_blight": [
        _q("bpb_band",
           "Is there a dark brown band at the base of the panicle, where it meets the stem?",
           "కంకి కాండానికి కలిసే అడుగు భాగంలో ముదురు గోధుమ రంగు పట్టీ ఉందా?",
           "bacterial_panicle_blight", 0.7),
        _q("bpb_empty",
           "Are the grains empty and straw-coloured, with the panicle still standing upright instead of drooping?",
           "గింజలు ఖాళీగా, గడ్డి రంగులో ఉండి, కంకి వంగకుండా నిటారుగా నిలబడి ఉందా?",
           "bacterial_panicle_blight", 0.6),
        _q("bpb_hot",
           "Were the nights unusually hot while the crop was flowering?",
           "పంట పూత దశలో ఉన్నప్పుడు రాత్రులు అసాధారణంగా వేడిగా ఉన్నాయా?",
           "bacterial_panicle_blight", 0.3),
    ],
    "dead_heart": [
        _q("dh_pull",
           "Pull the dry central shoot gently. Does it come out easily in your hand while the outer leaves stay green?",
           "ఎండిన మధ్య మొవ్వును మెల్లగా లాగండి. బయటి ఆకులు పచ్చగా ఉండగా అది సులభంగా చేతిలోకి వస్తుందా?",
           "dead_heart", 0.9),
        _q("dh_hole",
           "Is there a small round hole in the stem near the base?",
           "కాండం అడుగు భాగంలో చిన్న గుండ్రని రంధ్రం ఉందా?",
           "dead_heart", 0.7),
        _q("dh_larva",
           "Split the stem open. Is there a caterpillar inside, or sawdust-like waste?",
           "కాండాన్ని చీల్చి చూడండి. లోపల గొంగళి పురుగు లేదా రంపపు పొట్టు వంటి వ్యర్థం ఉందా?",
           "dead_heart", 0.8),
    ],
    "hispa": [
        _q("hispa_scrape",
           "Are there white or transparent scratch marks running along the leaf, as if it was scraped?",
           "ఆకు పొడవునా గీసినట్లు తెల్లని లేదా పారదర్శక గీతలు ఉన్నాయా?",
           "hispa", 0.8),
        _q("hispa_tunnel",
           "Are the leaf tips tunnelled, with the green layer eaten away between the veins?",
           "ఆకు కొనలు సొరంగంలా తొలిచి, ఈనెల మధ్య పచ్చని పొర తినేసి ఉందా?",
           "hispa", 0.7),
        _q("hispa_beetle",
           "Did you see small blue-black beetles with spines sitting on the leaves?",
           "ఆకులపై ముళ్ళతో ఉన్న చిన్న నీలి-నలుపు పురుగులు కూర్చొని ఉండటం చూశారా?",
           "hispa", 0.8),
    ],
    "tungro": [
        _q("tungro_orange",
           "Are whole plants turning orange-yellow starting from the leaf tip, and shorter than the plants beside them?",
           "మొక్కలు మొత్తం ఆకు కొన నుండి నారింజ-పసుపు రంగులోకి మారి, పక్క మొక్కల కంటే పొట్టిగా ఉన్నాయా?",
           "tungro", 0.8),
        _q("tungro_patch",
           "Are the affected plants in patches rather than spread evenly through the field?",
           "తెగులు సోకిన మొక్కలు పొలం అంతటా కాకుండా గుంపులు గుంపులుగా ఉన్నాయా?",
           "tungro", 0.6),
        _q("tungro_hopper",
           "When you brush the plants, do small green leafhoppers jump out?",
           "మొక్కలను కదిలించినప్పుడు చిన్న పచ్చని దోమలు (గ్రీన్ లీఫ్ హాపర్) ఎగురుతున్నాయా?",
           "tungro", 0.7),
    ],
    "downy_mildew": [
        _q("dm_underside",
           "Early in the morning, is there a white or grey downy growth on the underside of the leaf?",
           "తెల్లవారుజామున ఆకు అడుగు భాగంలో తెలుపు లేదా బూడిద రంగు బూజు పెరుగుదల ఉందా?",
           "downy_mildew", 0.8),
        _q("dm_yellow_top",
           "On the upper side, are there pale yellow patches directly above that growth?",
           "ఆకు పై భాగంలో, సరిగ్గా ఆ బూజు పైన లేత పసుపు మచ్చలు ఉన్నాయా?",
           "downy_mildew", 0.6),
        _q("dm_wet",
           "Has the field stayed wet or waterlogged for several days?",
           "పొలం చాలా రోజులుగా తడిగా లేదా నీరు నిలిచి ఉందా?",
           "downy_mildew", 0.3),
    ],
    # --- other crops: English only so far -----------------------------------
    "tomato_late_blight": [
        _q("tlb_greasy", "Are the patches greasy grey-green and water-soaked, spreading fast from the leaf edge?", "", "tomato_late_blight", 0.7),
        _q("tlb_white_ring", "On the underside in the morning, is there a fine white ring at the edge of the patch?", "", "tomato_late_blight", 0.8),
        _q("tlb_stem", "Are the stems also turning dark brown or black in patches?", "", "tomato_late_blight", 0.6),
    ],
    "tomato_early_blight": [
        _q("teb_rings", "Do the brown spots have rings inside them, like a target?", "", "tomato_early_blight", 0.8),
        _q("teb_lower", "Did the lowest, oldest leaves get it first?", "", "tomato_early_blight", 0.6),
        _q("teb_halo", "Is there a yellow halo around each spot?", "", "tomato_early_blight", 0.5),
    ],
    "potato_late_blight": [
        _q("plb_greasy", "Are the patches greasy grey-green and water-soaked, spreading fast from the leaf edge?", "", "potato_late_blight", 0.7),
        _q("plb_white_ring", "On the underside in the morning, is there a fine white ring at the edge of the patch?", "", "potato_late_blight", 0.8),
        _q("plb_smell", "Do affected leaves or tubers give off a bad rotting smell?", "", "potato_late_blight", 0.6),
    ],
    "potato_early_blight": [
        _q("peb_rings", "Do the brown spots have rings inside them, like a target?", "", "potato_early_blight", 0.8),
        _q("peb_lower", "Did the lowest, oldest leaves get it first?", "", "potato_early_blight", 0.6),
        _q("peb_dry", "Are the spots dry and papery rather than wet?", "", "potato_early_blight", 0.5),
    ],
    "corn_maize_common_rust": [
        _q("rust_powder", "Rub the spot with your finger. Does an orange or brick-red powder come off?", "", "corn_maize_common_rust", 0.9),
        _q("rust_raised", "Are the spots raised blisters rather than flat marks?", "", "corn_maize_common_rust", 0.7),
        _q("rust_bothsides", "Do the blisters appear on both the upper and lower side of the leaf?", "", "corn_maize_common_rust", 0.5),
    ],
    "corn_maize_northern_leaf_blight": [
        _q("nlb_cigar", "Are the marks long grey-green cigar shapes, several centimetres long?", "", "corn_maize_northern_leaf_blight", 0.8),
        _q("nlb_nopowder", "Rub the mark. Does NO powder come off on your finger?", "", "corn_maize_northern_leaf_blight", 0.6),
        _q("nlb_lower", "Did the lower leaves get it first, moving upward?", "", "corn_maize_northern_leaf_blight", 0.5),
    ],
}

NO_QUESTIONS_NEEDED = {"normal"}


def questions_for(disease_id: str, language: str = "en") -> List[dict]:
    """The three checks for this disease, in the farmer's language where it has been written."""
    if disease_id in NO_QUESTIONS_NEEDED:
        return []
    return [
        {"key": q.key,
         "question": q.text.get(language) or q.text["en"],
         "translated": bool(q.text.get(language)) or language == "en",
         "options": ["yes", "no", "not_sure"]}
        for q in QUESTIONS.get(disease_id, [])
    ]


def weigh(candidates: List[dict], answers: Dict[str, str]) -> dict:
    """What the farmer's answers do to the photo's ranking.

    The photo keeps its place unless the farmer's own eyes point somewhere else. Three outcomes:
    agrees, disagrees, or settles nothing. Only 'disagrees' changes what the farmer is told, and it
    changes it to "ask an expert", never to a different disease: two sources that contradict each
    other are not evidence for either one.
    """
    if not candidates or not answers:
        return {"verdict": "unanswered", "support": {}, "top": candidates[0] if candidates else None}
    support: Dict[str, float] = {}
    for disease_id in {c.get("disease_id") for c in candidates[:3] if c.get("disease_id")}:
        score = 0.0
        for q in QUESTIONS.get(disease_id, []):
            said = (answers.get(q.key) or "").strip().lower()
            if said == "yes":
                score += q.weight
            elif said == "no":
                score -= q.weight * 0.6     # not seeing a sign is weaker evidence than seeing one
        support[disease_id] = round(score, 2)
    if not any(support.values()):
        return {"verdict": "undecided", "support": support, "top": candidates[0]}
    best = max(support, key=lambda k: support[k])
    photo_top = candidates[0].get("disease_id")
    if best == photo_top and support[best] > 0:
        return {"verdict": "agrees", "support": support, "top": candidates[0]}
    if support[best] > support.get(photo_top, 0) + 0.5:
        return {"verdict": "disagrees", "support": support, "top": candidates[0],
                "farmer_points_to": next((c for c in candidates if c.get("disease_id") == best), None)}
    return {"verdict": "undecided", "support": support, "top": candidates[0]}
