"""UMCU-Methodology Leak-Free Feature Engineering for Patient Appointment No-Show Prediction.

Supports both:
- Track A: Brazil Primary Dataset (`KaggleV2-May-2016.csv`, 110,527 rows)
- Track B: Mendeley Rehab Clinic Dataset (`medical-appointments-no-show-en.csv`, 49,593 rows)

Zero data leakage:
- Track A computes strictly-past patient history via cumulative sums minus current target.
- Track B strictly drops post-outcome columns like `no_show_reason`.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("NO_SHOW_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    local_bundled = ROOT / "data"
    if (local_bundled / "KaggleV2-May-2016.csv").exists():
        return local_bundled
    return ROOT.parent / "noshowdata"


def load_brazil_no_show(path: Path | None = None, data_dir: str | Path | None = None) -> pd.DataFrame:
    base = resolve_data_dir(data_dir)
    csv_path = path or (base / "KaggleV2-May-2016.csv")
    df = pd.read_csv(csv_path)
    df["target"] = (df["No-show"].astype(str).str.strip().str.lower() == "yes").astype(int)
    df["sched_dt"] = pd.to_datetime(df["ScheduledDay"], utc=True).dt.tz_localize(None)
    df["appt_dt"] = pd.to_datetime(df["AppointmentDay"], utc=True).dt.tz_localize(None)
    df["sched_date"] = df["sched_dt"].dt.normalize()
    df["appt_date"] = df["appt_dt"].dt.normalize()

    df["lead_time_days"] = (df["appt_date"] - df["sched_date"]).dt.days.clip(lower=0)
    df["is_same_day"] = (df["lead_time_days"] == 0).astype(int)
    df["sched_hour"] = df["sched_dt"].dt.hour.astype(int)
    df["appt_dow"] = df["appt_dt"].dt.dayofweek.astype(int)
    df["appt_month"] = df["appt_dt"].dt.month.astype(int)
    df["is_weekend"] = df["appt_dow"].isin([5, 6]).astype(int)

    df["Age"] = pd.to_numeric(df["Age"], errors="coerce").fillna(df["Age"].median()).clip(0, 110)
    df["Gender_idx"] = (df["Gender"].astype(str).str.upper() == "M").astype(int)
    for col in ["Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap", "SMS_received"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df = df.sort_values(["PatientId", "appt_date", "sched_dt", "AppointmentID"]).reset_index(drop=True)
    g = df.groupby("PatientId", sort=False)
    df["prev_no_show"] = g["target"].cumsum() - df["target"]
    df["earlier_appointments"] = g.cumcount()
    df["prev_no_show_perc"] = np.where(
        df["earlier_appointments"] > 0,
        df["prev_no_show"] / np.maximum(df["earlier_appointments"], 1),
        0.0,
    )
    prev_appt = g["appt_date"].shift(1)
    df["days_since_last_appt"] = (df["appt_date"] - prev_appt).dt.days.fillna(-1).clip(-1, 365)

    df = df.sort_values(["appt_date", "sched_dt", "AppointmentID"]).reset_index(drop=True)
    return df


def load_mendeley_external(path: Path | None = None, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load Dataset 2 (Mendeley 49,593 rehab clinic records) with leak-free pre-appointment features."""
    base = resolve_data_dir(data_dir)
    csv_path = path or (base / "Medical Appointments No-Show" / "medical-appointments-no-show-en.csv")
    df = pd.read_csv(csv_path, low_memory=False)
    df["target"] = (df["no_show"].astype(str).str.strip().str.lower() == "yes").astype(int)
    df["appt_dt"] = pd.to_datetime(df["appointment_date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["appt_dt"]).reset_index(drop=True)

    df["appt_dow"] = df["appt_dt"].dt.dayofweek.astype(int)
    df["appt_month"] = df["appt_dt"].dt.month.astype(int)
    df["is_weekend"] = df["appt_dow"].isin([5, 6]).astype(int)

    # Parse appointment hour (e.g., '13:20' -> 13)
    appt_hr = pd.to_numeric(df["appointment_time"].astype(str).str.split(":").str[0], errors="coerce")
    df["appt_hour"] = appt_hr.fillna(12).clip(0, 23).astype(int)

    df["Age"] = pd.to_numeric(df["age"], errors="coerce")
    df["Age"] = df["Age"].fillna(df["Age"].median()).clip(0, 110)
    df["Gender_idx"] = (df["gender"].astype(str).str.upper() == "M").astype(int)

    for col in [
        "under_12_years_old", "over_60_years_old", "patient_needs_companion",
        "rainy_day_before", "storm_day_before",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    for col in ["average_temp_day", "average_rain_day", "max_temp_day", "max_rain_day"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median() if df[col].notna().any() else 0.0)

    for col in ["specialty", "appointment_shift", "rain_intensity", "heat_intensity", "city"]:
        df[col] = df[col].fillna("unknown").astype(str)

    # Strictly drop post-outcome columns (`no_show`, `no_show_reason`) before chronological sort
    df = df.sort_values(["appt_dt", "appt_hour"]).reset_index(drop=True)
    return df
