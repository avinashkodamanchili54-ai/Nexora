"""Dataset 3: Indian Medicine Catalog & Salt Substitute Indexer (253,973 Indian SKUs).

Reads `updated_indian_medicine_data.csv` from `Indian-Medicine-Dataset-main/DATA/`
and builds:
1. A compact salt-level market intelligence table (`indian_d3_salt_stats.csv`)
   with brand competition count, median INR price, price range, and discontinued rate.
2. Fast salt/brand lookup & stockout substitute recommender (`find_substitutes`).
"""

from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INDIAN_DIR = ROOT.parent / "indian_pharma"
D3_PATH = INDIAN_DIR / "Indian-Medicine-Dataset-main" / "DATA" / "updated_indian_medicine_data.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def normalize_salt(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Remove dosage strengths like (500mg), (125mg/5ml), etc. to get canonical salt key
    s = re.sub(r"\([^)]*\)", "", text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    parts = [p.strip() for p in s.split("+") if p.strip()]
    return " + ".join(sorted(parts))


def extract_dosage_form(pack_label: str, name: str) -> str:
    txt = f"{pack_label or ''} {name or ''}".lower()
    for form in ["tablet", "capsule", "syrup", "injection", "suspension", "drops", "cream", "gel", "ointment", "inhaler", "solution"]:
        if form in txt:
            return form
    return "other"


def build_d3_index() -> tuple[pd.DataFrame, pd.DataFrame]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    usecols = [
        "id", "name", "price", "Is_discontinued", "manufacturer_name",
        "type", "pack_size_label", "short_composition1", "short_composition2", "salt_composition",
    ]
    df = pd.read_csv(D3_PATH, usecols=usecols, low_memory=False)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["is_disc"] = df["Is_discontinued"].astype(str).str.upper().eq("TRUE").astype(int)
    df["salt_key"] = df["salt_composition"].fillna("").map(normalize_salt)
    df["primary_salt"] = df["short_composition1"].fillna("").map(normalize_salt)
    df["dosage_form"] = [
        extract_dosage_form(p, n) for p, n in zip(df["pack_size_label"], df["name"])
    ]

    # Salt-level market statistics across India
    valid = df[df["salt_key"] != ""].copy()
    salt_stats = (
        valid.groupby("salt_key", as_index=False)
        .agg(
            d3_brand_count=("id", "count"),
            d3_manufacturer_count=("manufacturer_name", "nunique"),
            d3_median_price_inr=("price", "median"),
            d3_min_price_inr=("price", "min"),
            d3_max_price_inr=("price", "max"),
            d3_discontinued_rate=("is_disc", "mean"),
        )
    )

    # Also build primary single-salt fallback stats
    prim_stats = (
        valid[valid["primary_salt"] != ""]
        .groupby("primary_salt", as_index=False)
        .agg(
            d3_prim_brand_count=("id", "count"),
            d3_prim_median_price_inr=("price", "median"),
            d3_prim_discontinued_rate=("is_disc", "mean"),
        )
    )

    salt_stats.to_csv(MODELS_DIR / "indian_d3_salt_stats.csv", index=False)
    prim_stats.to_csv(MODELS_DIR / "indian_d3_primary_salt_stats.csv", index=False)

    print(f"D3 Catalog Indexed: {len(df):,} total medicines | {len(salt_stats):,} unique salt combinations | {len(prim_stats):,} primary salts")
    print("Top 5 dosage forms:", df["dosage_form"].value_counts().head(5).to_dict())
    return df, salt_stats


def enrich_drug_names_with_d3(names: list[str], salt_stats: pd.DataFrame, prim_stats: pd.DataFrame) -> pd.DataFrame:
    """Match D1/D2 drug or generic names against D3 salt statistics."""
    prim_map = prim_stats.set_index("primary_salt").to_dict(orient="index")
    salt_map = salt_stats.set_index("salt_key").to_dict(orient="index")

    rows = []
    for raw_name in names:
        clean = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|iu|g|%|gm)\b", "", str(raw_name).lower())
        clean = re.sub(r"\([^)]*\)", "", clean)
        clean = re.sub(r"\s+", " ", clean).strip()

        matched = salt_map.get(clean)
        if matched:
            rows.append({
                "raw_name": raw_name,
                "d3_matched": 1,
                "d3_brand_count": matched["d3_brand_count"],
                "d3_median_price_inr": matched["d3_median_price_inr"],
                "d3_discontinued_rate": matched["d3_discontinued_rate"],
            })
            continue

        # Token/prefix match against primary salts
        best_hit = None
        for token in reversed(clean.split()):
            if len(token) >= 4 and token in prim_map:
                best_hit = prim_map[token]
                break
        if not best_hit:
            for k, v in prim_map.items():
                if clean and (clean in k or k in clean) and len(k) >= 4:
                    best_hit = v
                    break

        if best_hit:
            rows.append({
                "raw_name": raw_name,
                "d3_matched": 1,
                "d3_brand_count": best_hit["d3_prim_brand_count"],
                "d3_median_price_inr": best_hit["d3_prim_median_price_inr"],
                "d3_discontinued_rate": best_hit["d3_prim_discontinued_rate"],
            })
        else:
            rows.append({
                "raw_name": raw_name,
                "d3_matched": 0,
                "d3_brand_count": 0,
                "d3_median_price_inr": np.nan,
                "d3_discontinued_rate": 0.0,
            })
    return pd.DataFrame(rows)


def find_substitutes(df_d3: pd.DataFrame, query_salt: str, top_k: int = 5) -> pd.DataFrame:
    key = normalize_salt(query_salt)
    sub = df_d3[(df_d3["salt_key"] == key) & (df_d3["is_disc"] == 0)].copy()
    if sub.empty:
        sub = df_d3[(df_d3["primary_salt"] == key) & (df_d3["is_disc"] == 0)].copy()
    return sub.sort_values("price", ascending=True)[["name", "manufacturer_name", "pack_size_label", "price", "salt_composition"]].head(top_k)


if __name__ == "__main__":
    df_d3, salt_stats = build_d3_index()
    prim_stats = pd.read_csv(MODELS_DIR / "indian_d3_primary_salt_stats.csv")

    d1_drugs = pd.read_csv(INDIAN_DIR / "Indian pharmacy demand and stockout forecasting/drugs.csv")
    d1_match = enrich_drug_names_with_d3(d1_drugs["name"].tolist(), salt_stats, prim_stats)
    print(f"D1 drugs matched to D3: {d1_match['d3_matched'].sum()}/{len(d1_match)}")

    d2_mm = pd.read_csv(INDIAN_DIR / "indian pharmacy sales and payments 2025-26/medicine_master.csv")
    d2_match = enrich_drug_names_with_d3(d2_mm["Generic_Name"].tolist(), salt_stats, prim_stats)
    print(f"D2 generics matched to D3: {d2_match['d3_matched'].sum()}/{len(d2_match)}")

    print("\nSample Stockout Substitutes for Metformin (500mg):")
    print(find_substitutes(df_d3, "Metformin (500mg)", top_k=5).to_string(index=False))
