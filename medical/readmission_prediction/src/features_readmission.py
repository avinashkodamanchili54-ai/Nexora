"""Clinical feature engineering, LACE proxy scoring, ICD-9 chapter mapping,
strictly-past patient history, and leakage-safe Patient-Grouped OOF Target Encoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

MEDICATION_COLS = (
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
)

CAT_EMBED_COLS = (
    "race",
    "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "medical_specialty",
    "diag_1_chapter",
    "diag_2_chapter",
    "diag_3_chapter",
    "diag_1_group3",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "payer_code",
)

OOF_TE_COLS = (
    "medical_specialty",
    "diag_1_chapter",
    "diag_1_group3",
    "discharge_disposition_id",
    "admission_source_id",
)


def map_icd9_chapter(code: Any) -> str:
    """Map an ICD-9 diagnosis string (e.g. '250.83', '428', 'V45') to a clinical chapter."""
    if code is None or pd.isna(code):
        return "Missing"
    s = str(code).strip()
    if not s or s in ("Missing", "?", "nan", "None"):
        return "Missing"
    if s.startswith("V") or s.startswith("v"):
        return "Supplementary_V"
    if s.startswith("E") or s.startswith("e"):
        return "External_Injury"
    try:
        val = float(s)
    except ValueError:
        return "Other"

    if 250.0 <= val < 251.0:
        return "Diabetes"
    if 390.0 <= val <= 459.0 or val == 785.0:
        return "Circulatory"
    if 460.0 <= val <= 519.0 or val == 786.0:
        return "Respiratory"
    if 520.0 <= val <= 579.0 or val == 787.0:
        return "Digestive"
    if 580.0 <= val <= 629.0 or val == 788.0:
        return "Renal_Genitourinary"
    if 800.0 <= val <= 999.0:
        return "Injury_Poisoning"
    if 140.0 <= val <= 239.0:
        return "Neoplasms"
    if 710.0 <= val <= 739.0:
        return "Musculoskeletal"
    if 1.0 <= val <= 139.0:
        return "Infectious"
    if 240.0 <= val <= 279.0:
        return "Endocrine_Metabolic"
    if 290.0 <= val <= 319.0:
        return "Mental_Disorders"
    if 320.0 <= val <= 389.0:
        return "Nervous_Sensory"
    if 680.0 <= val <= 709.0:
        return "Skin"
    if 780.0 <= val <= 799.0:
        return "Symptoms_IllDefined"
    return "Other"


def icd9_prefix3(code: Any) -> str:
    """Group detailed ICD-9 codes (e.g. '250.83' -> '250') to control cardinality."""
    if code is None or pd.isna(code):
        return "Missing"
    s = str(code).strip()
    if not s or s in ("Missing", "?", "nan", "None"):
        return "Missing"
    if "." in s:
        s = s.split(".")[0]
    return s[:4]


def _lace_length_points(days: np.ndarray) -> np.ndarray:
    pts = np.zeros_like(days, dtype=np.float32)
    pts = np.where(days >= 1, 1.0, pts)
    pts = np.where(days >= 2, 2.0, pts)
    pts = np.where(days >= 3, 3.0, pts)
    pts = np.where(days >= 4, 4.0, pts)
    pts = np.where(days >= 7, 5.0, pts)
    pts = np.where(days >= 14, 7.0, pts)
    return pts


def build_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer domain-specific clinical, LACE, utilization, medication, and strictly-past
    patient history features without peeking at any future encounters or target labels.
    """
    out = df.copy()

    # Preserve original row order so output aligns identically with caller
    out["_orig_row_pos"] = np.arange(len(out))

    # Sort chronologically within each patient using encounter_id when patient_nbr is present
    if "patient_nbr" in out.columns and "encounter_id" in out.columns:
        out = out.sort_values(["patient_nbr", "encounter_id"]).reset_index(drop=True)
        grp = out.groupby("patient_nbr", sort=False)

        out["prior_encounters"] = grp.cumcount().astype(np.float32)
        out["prior_inpatient_sum"] = (
            grp["number_inpatient"].shift(1).fillna(0.0).groupby(out["patient_nbr"]).cumsum().astype(np.float32)
        )
        out["prior_emergency_sum"] = (
            grp["number_emergency"].shift(1).fillna(0.0).groupby(out["patient_nbr"]).cumsum().astype(np.float32)
        )
        out["prior_outpatient_sum"] = (
            grp["number_outpatient"].shift(1).fillna(0.0).groupby(out["patient_nbr"]).cumsum().astype(np.float32)
        )
        prev_los_sum = (
            grp["time_in_hospital"].shift(1).fillna(0.0).groupby(out["patient_nbr"]).cumsum()
        )
        out["prior_los_mean"] = np.where(
            out["prior_encounters"] > 0,
            prev_los_sum / np.maximum(out["prior_encounters"], 1.0),
            0.0,
        ).astype(np.float32)
        prev_meds = grp["num_medications"].shift(1)
        out["delta_meds_from_prev"] = (
            out["num_medications"] - prev_meds.fillna(out["num_medications"])
        ).astype(np.float32)
        prev_diag1 = grp["diag_1"].shift(1).fillna("None").astype(str)
        out["same_primary_diag_as_prev"] = (
            (out["prior_encounters"] > 0) & (out["diag_1"].astype(str) == prev_diag1)
        ).astype(np.float32)
    else:
        for col in (
            "prior_encounters",
            "prior_inpatient_sum",
            "prior_emergency_sum",
            "prior_outpatient_sum",
            "prior_los_mean",
            "delta_meds_from_prev",
            "same_primary_diag_as_prev",
        ):
            out[col] = np.float32(0.0)

    # Restore original row ordering
    out = out.sort_values("_orig_row_pos").drop(columns=["_orig_row_pos"]).reset_index(drop=True)

    # Utilization sums & ratios
    outp = out["number_outpatient"].to_numpy(dtype=np.float32)
    emerg = out["number_emergency"].to_numpy(dtype=np.float32)
    inp = out["number_inpatient"].to_numpy(dtype=np.float32)
    los = np.maximum(out["time_in_hospital"].to_numpy(dtype=np.float32), 1.0)
    labs = out["num_lab_procedures"].to_numpy(dtype=np.float32)
    procs = out["num_procedures"].to_numpy(dtype=np.float32)
    meds = out["num_medications"].to_numpy(dtype=np.float32)
    n_diag = out["number_diagnoses"].to_numpy(dtype=np.float32)

    out["total_prior_visits"] = (outp + emerg + inp).astype(np.float32)
    out["inpatient_visit_share"] = (inp / np.maximum(out["total_prior_visits"], 1.0)).astype(np.float32)
    out["emergency_visit_share"] = (emerg / np.maximum(out["total_prior_visits"], 1.0)).astype(np.float32)
    out["log1p_time_in_hospital"] = np.log1p(los).astype(np.float32)
    out["log1p_total_prior_visits"] = np.log1p(np.maximum(out["total_prior_visits"], 0.0)).astype(np.float32)
    out["log1p_inpatient"] = np.log1p(np.maximum(inp, 0.0)).astype(np.float32)
    out["med_intensity_ratio"] = (meds / los).astype(np.float32)
    out["labs_per_day"] = (labs / los).astype(np.float32)
    out["procedures_per_day"] = (procs / los).astype(np.float32)
    out["meds_x_diagnoses"] = (meds * n_diag).astype(np.float32)

    # LACE proxy components (L: length of stay, A: acute/emergency admit, C: comorbidity burden, E: ER visits)
    adm_type = out["admission_type_id"].to_numpy(dtype=np.int64)
    is_acute = np.isin(adm_type, [1, 2, 7]).astype(np.float32)
    lace_L = _lace_length_points(los)
    lace_A = is_acute * 3.0
    lace_C = np.clip(np.floor(n_diag / 2.0), 0.0, 5.0)
    lace_E = np.clip(emerg, 0.0, 4.0)
    out["is_acute_admit"] = is_acute
    out["lace_proxy_score"] = (lace_L + lace_A + lace_C + lace_E).astype(np.float32)
    out["lace_high_risk_flag"] = (out["lace_proxy_score"] >= 10.0).astype(np.float32)

    # ICD-9 chapters & prefixes
    for dcol in ("diag_1", "diag_2", "diag_3"):
        ch_col = f"{dcol}_chapter"
        out[ch_col] = out[dcol].map(map_icd9_chapter).astype(str)
    out["diag_1_group3"] = out["diag_1"].map(icd9_prefix3).astype(str)

    # Unique comorbidity chapters count across diag_1, diag_2, diag_3
    ch1 = out["diag_1_chapter"].to_numpy()
    ch2 = out["diag_2_chapter"].to_numpy()
    ch3 = out["diag_3_chapter"].to_numpy()
    out["num_unique_icd_chapters"] = np.array(
        [len({c for c in (a, b, c) if c != "Missing"}) for a, b, c in zip(ch1, ch2, ch3)],
        dtype=np.float32,
    )
    out["has_circulatory_comorb"] = ((ch1 == "Circulatory") | (ch2 == "Circulatory") | (ch3 == "Circulatory")).astype(np.float32)
    out["has_renal_comorb"] = ((ch1 == "Renal_Genitourinary") | (ch2 == "Renal_Genitourinary") | (ch3 == "Renal_Genitourinary")).astype(np.float32)
    out["has_respiratory_comorb"] = ((ch1 == "Respiratory") | (ch2 == "Respiratory") | (ch3 == "Respiratory")).astype(np.float32)

    # Medication change & diabetes regimen intensity
    present_med_cols = [c for c in MEDICATION_COLS if c in out.columns]
    med_mat = out[present_med_cols].astype(str).to_numpy()
    out["num_meds_active"] = (med_mat != "No").sum(axis=1).astype(np.float32)
    out["num_meds_up"] = (med_mat == "Up").sum(axis=1).astype(np.float32)
    out["num_meds_down"] = (med_mat == "Down").sum(axis=1).astype(np.float32)
    out["num_meds_changed"] = (out["num_meds_up"] + out["num_meds_down"]).astype(np.float32)

    ins_map = {"No": 0.0, "Down": 1.0, "Steady": 2.0, "Up": 3.0}
    out["insulin_ord"] = out["insulin"].astype(str).map(ins_map).fillna(0.0).astype(np.float32)
    out["insulin_changed_flag"] = out["insulin"].astype(str).isin(["Up", "Down"]).astype(np.float32)
    out["change_med_flag"] = (out["change"].astype(str) == "Ch").astype(np.float32)
    out["diabetes_med_flag"] = (out["diabetesMed"].astype(str) == "Yes").astype(np.float32)

    # Lab measurement & abnormality flags
    a1c = out["A1Cresult"].astype(str)
    glu = out["max_glu_serum"].astype(str)
    out["a1c_measured_flag"] = (a1c != "Not_Measured").astype(np.float32)
    out["a1c_abnormal_flag"] = a1c.isin([">7", ">8"]).astype(np.float32)
    out["glu_measured_flag"] = (glu != "Not_Measured").astype(np.float32)
    out["glu_abnormal_flag"] = glu.isin([">200", ">300"]).astype(np.float32)

    # Discharge destination grouping
    disp = out["discharge_disposition_id"].to_numpy(dtype=np.int64)
    out["discharged_home_flag"] = np.isin(disp, [1, 6, 8]).astype(np.float32)
    out["discharged_facility_flag"] = np.isin(disp, [2, 3, 4, 5, 22, 23, 24]).astype(np.float32)
    out["discharged_ama_flag"] = (disp == 7).astype(np.float32)
    out["age_x_inpatient"] = (out["age_midpoint"].fillna(65.0) * np.log1p(np.maximum(inp, 0.0))).astype(np.float32)

    return out


@dataclass
class PatientGroupedTargetEncoder:
    """Out-of-fold smoothed target encoder grouped strictly by patient_nbr."""

    cols: List[str] = field(default_factory=lambda: list(OOF_TE_COLS))
    smoothing: float = 20.0
    n_splits: int = 5
    seed: int = 42
    global_mean_: float = 0.0
    full_maps_: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def _compute_map(
        self, s: pd.Series, y: np.ndarray, prior: float
    ) -> Dict[str, float]:
        tmp = pd.DataFrame({"cat": s.astype(str), "y": y})
        stats = tmp.groupby("cat")["y"].agg(["count", "sum"])
        smoothed = (stats["sum"] + self.smoothing * prior) / (stats["count"] + self.smoothing)
        return smoothed.to_dict()

    def fit_transform(
        self, df_train: pd.DataFrame, y_train: np.ndarray, groups: np.ndarray
    ) -> pd.DataFrame:
        self.global_mean_ = float(np.mean(y_train))
        oof = pd.DataFrame(index=df_train.index)
        sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        for col in self.cols:
            oof_vals = np.full(len(df_train), self.global_mean_, dtype=np.float32)
            col_series = df_train[col].astype(str)
            for tr_idx, va_idx in sgkf.split(df_train, y_train, groups):
                fold_prior = float(np.mean(y_train[tr_idx]))
                fmap = self._compute_map(col_series.iloc[tr_idx], y_train[tr_idx], fold_prior)
                oof_vals[va_idx] = (
                    col_series.iloc[va_idx].map(fmap).fillna(fold_prior).to_numpy(dtype=np.float32)
                )
            oof[f"{col}_oof_te"] = oof_vals
            self.full_maps_[col] = self._compute_map(col_series, y_train, self.global_mean_)
        return oof

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.cols:
            fmap = self.full_maps_.get(col, {})
            out[f"{col}_oof_te"] = (
                df[col].astype(str).map(fmap).fillna(self.global_mean_).to_numpy(dtype=np.float32)
            )
        return out


NUMERIC_MODEL_COLS = [
    "age_midpoint",
    "time_in_hospital",
    "log1p_time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "weight_was_measured",
    "prior_encounters",
    "prior_inpatient_sum",
    "prior_emergency_sum",
    "prior_outpatient_sum",
    "prior_los_mean",
    "delta_meds_from_prev",
    "same_primary_diag_as_prev",
    "total_prior_visits",
    "inpatient_visit_share",
    "emergency_visit_share",
    "log1p_total_prior_visits",
    "log1p_inpatient",
    "med_intensity_ratio",
    "labs_per_day",
    "procedures_per_day",
    "meds_x_diagnoses",
    "is_acute_admit",
    "lace_proxy_score",
    "lace_high_risk_flag",
    "num_unique_icd_chapters",
    "has_circulatory_comorb",
    "has_renal_comorb",
    "has_respiratory_comorb",
    "num_meds_active",
    "num_meds_up",
    "num_meds_down",
    "num_meds_changed",
    "insulin_ord",
    "insulin_changed_flag",
    "change_med_flag",
    "diabetes_med_flag",
    "a1c_measured_flag",
    "a1c_abnormal_flag",
    "glu_measured_flag",
    "glu_abnormal_flag",
    "discharged_home_flag",
    "discharged_facility_flag",
    "discharged_ama_flag",
    "age_x_inpatient",
]


@dataclass
class ReadmissionPreprocessor:
    """Unified Train-fit preprocessor outputting aligned matrices for GBDT & PyTorch."""

    min_cat_freq: int = 10
    te_encoder: PatientGroupedTargetEncoder = field(default_factory=PatientGroupedTargetEncoder)
    quantile_scaler: QuantileTransformer = field(
        default_factory=lambda: QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", random_state=42
        )
    )
    std_scaler: StandardScaler = field(default_factory=StandardScaler)
    num_medians_: Dict[str, float] = field(default_factory=dict)
    cat_vocabs_: Dict[str, Dict[str, int]] = field(default_factory=dict)
    feature_names_: List[str] = field(default_factory=list)
    cat_cols_: List[str] = field(default_factory=lambda: list(CAT_EMBED_COLS))

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray) -> "ReadmissionPreprocessor":
        # 1. Fit OOF target encoder
        te_df = self.te_encoder.fit_transform(df_train, y_train, groups_train)
        num_cols = list(NUMERIC_MODEL_COLS) + list(te_df.columns)
        self.feature_names_ = num_cols

        num_df = pd.concat([df_train[NUMERIC_MODEL_COLS].copy(), te_df], axis=1)
        for col in num_cols:
            s = pd.to_numeric(num_df[col], errors="coerce")
            med = float(s.median()) if s.notna().any() else 0.0
            self.num_medians_[col] = med
            num_df[col] = s.fillna(med)

        # Fit neural scalers strictly on Train
        x_q = self.quantile_scaler.fit_transform(num_df.to_numpy(dtype=np.float32))
        self.std_scaler.fit(x_q)

        # Build integer vocabularies (<UNK> = 0) with frequency pruning
        for col in self.cat_cols_:
            vc = df_train[col].astype(str).value_counts()
            keep = vc[vc >= self.min_cat_freq].index.tolist()
            self.cat_vocabs_[col] = {val: idx + 1 for idx, val in enumerate(keep)}
        return self

    def _extract_numeric(self, df: pd.DataFrame, te_df: pd.DataFrame) -> pd.DataFrame:
        num_df = pd.concat([df[NUMERIC_MODEL_COLS].copy(), te_df], axis=1)
        for col, med in self.num_medians_.items():
            num_df[col] = pd.to_numeric(num_df[col], errors="coerce").fillna(med).astype(np.float32)
        return num_df

    def transform_for_gbdt(
        self, df: pd.DataFrame, is_train: bool = False, y_train: Optional[np.ndarray] = None, groups: Optional[np.ndarray] = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        if is_train:
            if y_train is None or groups is None:
                raise ValueError("y_train and groups required when is_train=True")
            te_df = self.te_encoder.fit_transform(df, y_train, groups)
        else:
            te_df = self.te_encoder.transform(df)

        num_df = self._extract_numeric(df, te_df)
        cat_df = pd.DataFrame(index=df.index)
        for col in self.cat_cols_:
            vocab = self.cat_vocabs_[col]
            s = df[col].astype(str).where(df[col].astype(str).isin(vocab), other="__UNK__")
            cat_df[col] = s.astype("category")
        full = pd.concat([num_df, cat_df], axis=1)
        return full, list(self.cat_cols_)

    def transform_for_pytorch(
        self, df: pd.DataFrame, is_train: bool = False, y_train: Optional[np.ndarray] = None, groups: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        if is_train:
            if y_train is None or groups is None:
                raise ValueError("y_train and groups required when is_train=True")
            te_df = self.te_encoder.fit_transform(df, y_train, groups)
        else:
            te_df = self.te_encoder.transform(df)

        num_df = self._extract_numeric(df, te_df)
        x_q = self.quantile_scaler.transform(num_df.to_numpy(dtype=np.float32))
        x_num = self.std_scaler.transform(x_q).astype(np.float32)

        x_cats = []
        cat_cardinalities = []
        for col in self.cat_cols_:
            vocab = self.cat_vocabs_[col]
            idx_arr = df[col].astype(str).map(vocab).fillna(0).to_numpy(dtype=np.int64)
            x_cats.append(idx_arr)
            cat_cardinalities.append(len(vocab) + 1)
        x_cat = np.stack(x_cats, axis=1)
        return x_num, x_cat, cat_cardinalities
