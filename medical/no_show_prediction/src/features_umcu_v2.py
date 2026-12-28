"""Powerful Leak-Free v2 Feature Engineering for Patient Appointment No-Show Prediction.

Adds high-signal temporal, recency, behavioral, congestion, and transformation features:
1. Patient Recency & Behavioral Dynamics (strictly prior via .shift(1)):
   - last_appt_was_noshow, prev_noshow_ewm (recency-weighted no-show rate)
   - prev_show_streak, is_first_appointment
   - patient_mean_lead_time_prior, lead_time_vs_patient_avg
   - same_day_booking_ratio_prior
2. Same-Day & Clinic Load Features:
   - patient_appts_same_day (multi-appointment visits rarely no-show)
   - nb_day_load_log1p (clinic/neighbourhood congestion on that date)
3. Skewness & Non-Linear Transformations:
   - lead_time_log1p, lead_time_bucket, age_is_invalid, lead_time_negative_artifact
   - chronic_burden, sms_x_long_lead, age_x_lead_time, sin/cos cyclical calendar
"""

from pathlib import Path
import numpy as np
import pandas as pd

from features_umcu import resolve_data_dir


def load_brazil_v2(data_dir: str | Path | None = None) -> pd.DataFrame:
    base = resolve_data_dir(data_dir)
    df = pd.read_csv(base / "KaggleV2-May-2016.csv")
    df = df.drop_duplicates(subset=["AppointmentID"]).reset_index(drop=True)

    df["target"] = (df["No-show"].astype(str).str.strip().str.lower() == "yes").astype(int)
    df["sched_dt"] = pd.to_datetime(df["ScheduledDay"], utc=True).dt.tz_localize(None)
    df["appt_dt"] = pd.to_datetime(df["AppointmentDay"], utc=True).dt.tz_localize(None)
    df["sched_date"] = df["sched_dt"].dt.normalize()
    df["appt_date"] = df["appt_dt"].dt.normalize()

    raw_lead = (df["appt_date"] - df["sched_date"]).dt.days
    df["lead_time_negative_artifact"] = (raw_lead < 0).astype(int)
    df["lead_time_days"] = raw_lead.clip(lower=0)
    df["lead_time_log1p"] = np.log1p(df["lead_time_days"])
    df["is_same_day"] = (df["lead_time_days"] == 0).astype(int)

    # Lead time bucket index (0: same_day, 1: 1-3d, 2: 4-7d, 3: 8-30d, 4: 30d+)
    df["lead_time_bucket"] = pd.cut(
        df["lead_time_days"], bins=[-1, 0, 3, 7, 30, 10000], labels=[0, 1, 2, 3, 4]
    ).astype(int)

    df["sched_hour"] = df["sched_dt"].dt.hour.astype(int)
    df["appt_dow"] = df["appt_dt"].dt.dayofweek.astype(int)
    df["appt_month"] = df["appt_dt"].dt.month.astype(int)
    df["appt_dom"] = df["appt_dt"].dt.day.astype(int)
    df["is_weekend"] = df["appt_dow"].isin([5, 6]).astype(int)
    df["is_month_start"] = (df["appt_dom"] <= 3).astype(int)
    df["is_month_end"] = (df["appt_dom"] >= 28).astype(int)
    df["sin_dow"] = np.sin(2.0 * np.pi * df["appt_dow"] / 7.0)
    df["cos_dow"] = np.cos(2.0 * np.pi * df["appt_dow"] / 7.0)
    df["sin_dom"] = np.sin(2.0 * np.pi * df["appt_dom"] / 31.0)
    df["cos_dom"] = np.cos(2.0 * np.pi * df["appt_dom"] / 31.0)

    raw_age = pd.to_numeric(df["Age"], errors="coerce")
    df["age_is_invalid"] = ((raw_age < 0) | (raw_age > 100) | raw_age.isna()).astype(int)
    df["Age"] = raw_age.clip(0, 110)
    df["Gender_idx"] = (df["Gender"].astype(str).str.upper() == "M").astype(int)

    for col in ["Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap", "SMS_received"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["has_handcap"] = (df["Handcap"] > 0).astype(int)
    df["chronic_burden"] = df["Hipertension"] + df["Diabetes"] + df["Alcoholism"] + df["has_handcap"]

    # Domain interactions
    df["sms_x_long_lead"] = df["SMS_received"] * (df["lead_time_days"] >= 7).astype(int)
    df["age_x_lead_log1p"] = df["Age"].fillna(35) * df["lead_time_log1p"]
    df["young_adult_flag"] = ((df["Age"] >= 18) & (df["Age"] <= 35)).astype(int)

    # Multi-appointment & clinic load features (known on appointment day without using target!)
    df["patient_appts_same_day"] = df.groupby(["PatientId", "appt_date"])["AppointmentID"].transform("count")
    df["nb_day_load"] = df.groupby(["Neighbourhood", "appt_date"])["AppointmentID"].transform("count")
    df["nb_day_load_log1p"] = np.log1p(df["nb_day_load"])

    # Sort by patient chronologically for strictly-past behavioral features
    df = df.sort_values(["PatientId", "appt_date", "sched_dt", "AppointmentID"]).reset_index(drop=True)
    g = df.groupby("PatientId", sort=False)

    df["earlier_appointments"] = g.cumcount()
    df["is_first_appointment"] = (df["earlier_appointments"] == 0).astype(int)
    df["prev_no_show"] = g["target"].cumsum() - df["target"]
    df["prev_no_show_perc"] = np.where(
        df["earlier_appointments"] > 0,
        df["prev_no_show"] / np.maximum(df["earlier_appointments"], 1),
        0.0,
    )

    # Most recent appointment outcome & EWM recency-weighted no-show rate (shifted by 1!)
    df["last_appt_was_noshow"] = g["target"].shift(1).fillna(-1).astype(int)
    df["prev_noshow_ewm"] = (
        g["target"]
        .transform(lambda s: s.shift(1).ewm(alpha=0.5, adjust=False).mean())
        .fillna(0.0)
    )

    # Consecutive show streak before this visit
    def _show_streak(s: pd.Series) -> pd.Series:
        arr = s.to_numpy()
        out = np.zeros(len(arr), dtype=np.int32)
        streak = 0
        for i in range(len(arr)):
            out[i] = streak
            streak = (streak + 1) if arr[i] == 0 else 0
        return pd.Series(out, index=s.index)

    df["prev_show_streak"] = g["target"].transform(_show_streak)

    # Patient's prior mean lead time & same-day ratio
    cum_lead_prior = g["lead_time_days"].cumsum() - df["lead_time_days"]
    df["patient_mean_lead_prior"] = np.where(
        df["earlier_appointments"] > 0,
        cum_lead_prior / np.maximum(df["earlier_appointments"], 1),
        df["lead_time_days"],
    )
    df["lead_time_vs_patient_avg"] = df["lead_time_days"] - df["patient_mean_lead_prior"]

    cum_sd_prior = g["is_same_day"].cumsum() - df["is_same_day"]
    df["same_day_ratio_prior"] = np.where(
        df["earlier_appointments"] > 0,
        cum_sd_prior / np.maximum(df["earlier_appointments"], 1),
        0.0,
    )

    prev_appt = g["appt_date"].shift(1)
    df["days_since_last_appt"] = (df["appt_date"] - prev_appt).dt.days.fillna(-1).clip(-1, 365)

    # Global chronological sort for leak-free time split
    df = df.sort_values(["appt_date", "sched_dt", "AppointmentID"]).reset_index(drop=True)
    return df


def load_mendeley_v2(data_dir: str | Path | None = None) -> pd.DataFrame:
    base = resolve_data_dir(data_dir)
    df = pd.read_csv(base / "Medical Appointments No-Show" / "medical-appointments-no-show-en.csv", low_memory=False)
    df["target"] = (df["no_show"].astype(str).str.strip().str.lower() == "yes").astype(int)
    df["appt_dt"] = pd.to_datetime(df["appointment_date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["appt_dt"]).reset_index(drop=True)

    df["appt_dow"] = df["appt_dt"].dt.dayofweek.astype(int)
    df["appt_month"] = df["appt_dt"].dt.month.astype(int)
    df["appt_dom"] = df["appt_dt"].dt.day.astype(int)
    df["is_weekend"] = df["appt_dow"].isin([5, 6]).astype(int)
    df["sin_dow"] = np.sin(2.0 * np.pi * df["appt_dow"] / 7.0)
    df["cos_dow"] = np.cos(2.0 * np.pi * df["appt_dow"] / 7.0)

    appt_hr = pd.to_numeric(df["appointment_time"].astype(str).str.split(":").str[0], errors="coerce")
    df["appt_hour"] = appt_hr.fillna(12).clip(0, 23).astype(int)

    df["Age"] = pd.to_numeric(df["age"], errors="coerce").clip(0, 110)
    df["Gender_idx"] = (df["gender"].astype(str).str.upper() == "M").astype(int)

    for col in [
        "under_12_years_old", "over_60_years_old", "patient_needs_companion",
        "rainy_day_before", "storm_day_before",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    for col in ["average_temp_day", "average_rain_day", "max_temp_day", "max_rain_day"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["temp_range_day"] = (df["max_temp_day"] - df["average_temp_day"]).fillna(0.0)
    df["rain_spike_day"] = (df["max_rain_day"] - df["average_rain_day"]).fillna(0.0)
    df["is_extreme_weather"] = ((df["rainy_day_before"] == 1) | (df["storm_day_before"] == 1)).astype(int)

    for col in ["specialty", "appointment_shift", "rain_intensity", "heat_intensity", "city"]:
        df[col] = df[col].fillna("Missing").astype(str)

    df["daily_clinic_load"] = df.groupby(["appt_dt", "specialty"])["target"].transform("count")
    df["daily_clinic_load_log1p"] = np.log1p(df["daily_clinic_load"])

    # Drop post-outcome columns (`no_show`, `no_show_reason`) and sort chronologically
    df = df.drop(columns=[c for c in ["no_show", "no_show_reason"] if c in df.columns])
    df = df.sort_values(["appt_dt", "appt_hour"]).reset_index(drop=True)
    return df
