"""Indian D3 Terminology & Salt Normalizer (links extracted drugs to 253,973 Indian SKUs)."""

from pathlib import Path
import re
import pandas as pd

D3_SALT_CSV = Path(__file__).resolve().parent.parent.parent / "medical_models" / "models" / "indian_d3_primary_salt_stats.csv"
D3_RAW_CSV = Path(__file__).resolve().parent.parent.parent / "indian_pharma" / "Indian-Medicine-Dataset-main" / "DATA" / "updated_indian_medicine_data.csv"


class IndianTerminologyMapper:
    def __init__(self):
        self.brand_to_salt: dict[str, str] = {}
        self.salt_counts: dict[str, int] = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if D3_SALT_CSV.exists():
            df_s = pd.read_csv(D3_SALT_CSV)
            for _, r in df_s.iterrows():
                self.salt_counts[str(r["primary_salt"]).lower()] = int(r["d3_prim_brand_count"])

        if D3_RAW_CSV.exists():
            # Load lightweight brand -> salt lookup (first token + full lower name)
            df = pd.read_csv(D3_RAW_CSV, usecols=["name", "salt_composition"], low_memory=False).dropna()
            for name, salt in zip(df["name"], df["salt_composition"]):
                n_low = str(name).lower().strip()
                first_tok = n_low.split()[0] if n_low.split() else ""
                if n_low not in self.brand_to_salt:
                    self.brand_to_salt[n_low] = str(salt)
                if len(first_tok) >= 4 and first_tok not in self.brand_to_salt:
                    self.brand_to_salt[first_tok] = str(salt)
        self._loaded = True

    def normalize_medication(self, med_text: str) -> tuple[str | None, int | None]:
        self.load()
        clean = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|iu|g|%|gm)\b", "", med_text.lower()).strip()
        salt = self.brand_to_salt.get(clean) or (self.brand_to_salt.get(clean.split()[0]) if clean.split() else None)
        count = self.salt_counts.get(clean)
        if count is None and salt:
            prim = re.sub(r"\([^)]*\)", "", salt.lower()).split("+")[0].strip()
            count = self.salt_counts.get(prim)
        return salt, count
