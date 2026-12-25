"""What a farmer may legally spray, taken only from the CIB&RC pesticide register.

This is the project's answer to blind spraying. A farmer who is told nothing goes to the input
shop, and the shop decides. So we give the registered product, the dose as printed, and the
waiting period before harvest - and we name the page it came from.

Three rules hold everywhere in this file:

1. **Nothing is calculated.** Doses are shown exactly as the register prints them. The register
   writes per hectare, per litre, as a percentage and sometimes in grams of active ingredient;
   converting between those is how a farmer ends up spraying ten times too much.
2. **A row whose dose could not be read is never shown.** `reliable = 0` rows exist because two
   PDF readers disagreed about the number. A half-read dose is worse than no dose.
3. **Restricted and banned products never appear**, whatever the register says.

A disease is matched to register rows through `TARGETS` below, written out by hand. Fuzzy matching
was rejected: "blast" matching "sheath blight" would put the wrong chemical in a farmer's tank.
"""
import re
import sqlite3
from typing import Dict, List, NamedTuple, Optional

from app.services.knowledge_terms import crop_keys, restricted_in

MAX_PER_DISEASE = 4


class Spray(NamedTuple):
    product: str
    category: str
    target: str
    product_dose: str
    ai_dose: str
    water: str
    waiting_days: str
    page: int


# disease_id -> (crop key the register row must mention, pattern its target must match)
# Patterns are deliberately narrow. Where the register does not cover a disease, it is absent here
# and the app says so rather than offering the nearest-looking chemical.
TARGETS: Dict[str, tuple] = {
    # --- paddy ---------------------------------------------------------------
    "bacterial_leaf_blight": ("rice", r"bacterial\s*leaf\s*blight|bacterial\s*blight"),
    "bacterial_leaf_streak": ("rice", r"bacterial\s*leaf\s*streak"),
    "blast": ("rice", r"\bblast\b"),
    "brown_spot": ("rice", r"brown\s*(leaf\s*)?spot"),
    "downy_mildew": ("rice", r"downy\s*mildew"),
    "dead_heart": ("rice", r"stem\s*borer|yellow\s*stem\s*borer"),          # dead heart is stem borer damage
    "hispa": ("rice", r"hispa"),
    "sheath_blight": ("rice", r"sheath\s*blight"),
    "false_smut": ("rice", r"false\s*smut"),
    # --- tomato --------------------------------------------------------------
    "tomato_early_blight": ("tomato", r"early\s*blight"),
    "tomato_late_blight": ("tomato", r"late\s*blight"),
    "tomato_bacterial_spot": ("tomato", r"bacterial\s*spot"),
    "tomato_septoria_leaf_spot": ("tomato", r"septoria|leaf\s*spot"),
    "tomato_leaf_mold": ("tomato", r"leaf\s*mou?ld"),
    "tomato_spider_mites_two_spotted_spider_mite": ("tomato", r"mite"),
    "tomato_target_spot": ("tomato", r"target\s*spot"),
    # --- potato --------------------------------------------------------------
    "potato_early_blight": ("potato", r"early\s*blight"),
    "potato_late_blight": ("potato", r"late\s*blight"),
    # --- chilli and bell pepper ----------------------------------------------
    "pepper_bell_bacterial_spot": ("chilli", r"bacterial\s*spot|leaf\s*spot"),
    # --- maize ---------------------------------------------------------------
    "corn_maize_common_rust": ("maize", r"\brust\b"),
    "corn_maize_northern_leaf_blight": ("maize", r"leaf\s*blight|turcicum"),
    "corn_maize_cercospora_leaf_spot_gray_leaf_spot": ("maize", r"leaf\s*spot"),
    # --- fruit ---------------------------------------------------------------
    "apple_apple_scab": ("apple", r"scab"),
    "apple_black_rot": ("apple", r"black\s*rot"),
    "apple_cedar_apple_rust": ("apple", r"\brust\b"),
    "grape_black_rot": ("grape", r"black\s*rot"),          # nothing is registered: the app says so
    "grape_leaf_blight_isariopsis_leaf_spot": ("grape", r"angular\s*leaf\s*spot|bacterial\s*leaf\s*spot"),
}

# Diseases with no chemical cure. The farmer is told what actually works instead of being sold a spray.
NO_CHEMICAL_CURE: Dict[str, str] = {
    "tungro": "Tungro is a virus. No spray cures an infected plant. Control the green leafhopper that carries it, "
              "remove infected plants, and use a resistant variety next season.",
    "tomato_tomato_yellowleaf_curl_virus": "Leaf curl is a virus carried by whitefly. No spray cures an infected plant. "
                                           "Control whitefly, remove infected plants, and use a resistant variety.",
    "tomato_tomato_mosaic_virus": "Mosaic is a virus spread by hands and tools. No spray cures it. Remove infected "
                                  "plants, wash hands and tools with soap, and do not use tobacco near the crop.",
    "bacterial_panicle_blight": "No pesticide is registered in India for bacterial panicle blight. Avoid excess "
                                "nitrogen, keep the field drained, and use clean seed.",
    "grape_esca_black_measles": "Esca is a wood disease of the vine. No spray reaches it. Cut out affected arms in dry "
                                "weather, seal large cuts, and disinfect pruning tools between vines.",
}


def waiting_text(raw: str) -> str:
    """The register prints '-', '--' or nothing where it states no waiting period. Those are not zero days."""
    digits = re.findall(r"\d+", raw or "")
    return f"{int(digits[0])} days before harvest" if digits else "not printed in the register"


def _rows(conn: sqlite3.Connection) -> List[tuple]:
    return conn.execute(
        "SELECT category, product, crop, target, ai_dose, product_dose, water, waiting_days, page "
        "FROM pesticide_uses WHERE reliable = 1"
    ).fetchall()


def sprays_for(conn: sqlite3.Connection, disease_id: str, crop_name: str = "") -> List[Spray]:
    """Registered products for this disease, or an empty list when the register does not cover it."""
    rule = TARGETS.get(disease_id)
    if not rule:
        return []
    want_crop, pattern = rule
    target_re = re.compile(pattern, re.I)
    found: Dict[str, Spray] = {}
    for category, product, crop, target, ai, dose, water, wait, page in _rows(conn):
        if want_crop not in crop_keys(crop) or not target_re.search(target or ""):
            continue
        if restricted_in(product):
            continue
        if not (dose or "").strip() and not (ai or "").strip():
            continue           # rule 2: a row with no readable dose is not advice
        key = product.strip().lower()
        if key not in found:   # the same product is registered on several pages
            found[key] = Spray(product.strip(), category, (target or "").strip(),
                               (dose or "").strip(), (ai or "").strip(),
                               (water or "").strip(), waiting_text(str(wait or "")), page)
    order = {"bio-pesticide": 0, "biopesticide": 0, "fungicide": 1, "insecticide": 1}
    return sorted(found.values(), key=lambda s: (order.get(s.category.lower(), 2), s.product))[:MAX_PER_DISEASE]


def advice_for(conn: sqlite3.Connection, disease_id: str, crop_name: str = "") -> dict:
    """Everything the result screen needs to say about spraying, including when it must say nothing."""
    if disease_id == "normal" or "healthy" in disease_id:
        return {"kind": "healthy", "note": "", "sprays": []}
    if disease_id in NO_CHEMICAL_CURE:
        return {"kind": "no_cure", "note": NO_CHEMICAL_CURE[disease_id], "sprays": []}
    sprays = sprays_for(conn, disease_id, crop_name)
    if not sprays:
        return {"kind": "not_in_register", "note":
                "No pesticide registered for this problem on this crop could be read from the register. "
                "Ask your Krishi Vigyan Kendra before you buy anything.", "sprays": []}
    return {"kind": "registered", "note":
            "Doses are printed here exactly as the national pesticide register prints them. Most are per hectare "
            "(1 hectare = 2.5 acres). Check the figure on the product label before mixing.", "sprays": sprays}
