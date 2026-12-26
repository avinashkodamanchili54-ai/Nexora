"""Build a leakage-safe feature table for district rice yield.

Three things are deliberately thrown away:
  * RICE PRODUCTION  - yield is production/area, so it IS the answer (r = 0.99945).
  * every other crop's PRODUCTION and YIELD - only known at harvest, same as the target.
  * rows where no rice was grown (area or yield == 0) - predicting 0 for a district that
    grows no rice is free accuracy that means nothing to a farmer.
Area is kept: it is sown before harvest, so a forecaster legitimately knows it.
"""
import pandas as pd, numpy as np, re

Y = "RICE YIELD (Kg per ha)"
MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
          "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"]


def build(path="icrisat.parquet"):
    df = pd.read_parquet(path)
    df = df.replace(-1, np.nan)                      # ICRISAT's missing sentinel

    # --- drop the leaking and the empty -----------------------------------
    drop = [c for c in df.columns
            if re.search(r"PRODUCTION", c)                      # harvest-time
            or (re.search(r"YIELD", c) and c != Y)              # other crops' yields
            or "LABOUR" in c]                                   # 88.8% missing
    df = df.drop(columns=drop)

    rice_area = "RICE AREA (1000 ha)"
    before = len(df)
    df = df[(df[Y] > 0) & (df[rice_area] > 0)].copy()
    print(f"  dropped {before - len(df)} rows with no rice grown -> {len(df)} left")

    # --- agronomic features ----------------------------------------------
    pr = {m: f"{m} PERCIPITATION (Millimeters)" for m in MONTHS}
    df["annual_rain"] = df[[pr[m] for m in MONTHS]].sum(axis=1)
    df["monsoon_rain"] = df[[pr[m] for m in ["JUNE", "JULY", "AUGUST", "SEPTEMBER"]]].sum(axis=1)
    df["monsoon_share"] = df["monsoon_rain"] / df["annual_rain"].replace(0, np.nan)

    for season, tag in [("Winter JAN-FEB", "winter"), ("Summer MAR-MAY", "summer"),
                        ("Rainy JUN-SEP", "rainy"), ("Autumn OCT-DEC", "autumn")]:
        mx = f"{season} MAXIMUM TEMPERATURE (Centigrate)"
        mn = f"{season} MINIMUM TEMPERATURE (Centigrate)"
        ae = f"{season} ACTUAL EVAPOTRANSPIRATION (Millimeters)"
        rn = f"{season} PERCIPITATION (Millimeters)"
        df[f"dtr_{tag}"] = df[mx] - df[mn]                      # diurnal range
        df[f"aridity_{tag}"] = df[rn] / df[ae].replace(0, np.nan)

    gca = "GROSS CROPPED AREA (1000 ha)"
    df["fert_per_ha"] = df["TOTAL FERTILISER CONSUMPTION (tons)"] / df[gca].replace(0, np.nan)
    df["irrig_ratio"] = df["GROSS IRRIGATED AREA (1000 ha)"] / df[gca].replace(0, np.nan)
    df["rice_share"] = df[rice_area] / df[gca].replace(0, np.nan)
    n, p, k = (df["NITROGEN CONSUMPTION (tons)"], df["PHOSPHATE CONSUMPTION (tons)"],
               df["POTASH CONSUMPTION (tons)"])
    tot = (n + p + k).replace(0, np.nan)
    df["n_share"], df["p_share"], df["k_share"] = n / tot, p / tot, k / tot

    df["district"] = df["State Name"].str.strip() + " / " + df["Dist Name"].str.strip()
    return df


if __name__ == "__main__":
    d = build()
    d.to_parquet("features.parquet", index=False)
    feats = [c for c in d.columns if c not in
             {Y, "Dist Name", "State Name", "district", "Dist Code", "State Code"}]
    print(f"  {len(d)} rows, {len(feats)} numeric features (+ district, state as categoricals)")
    print(f"  districts {d.district.nunique()}  states {d['State Name'].nunique()}")
    print(f"  target mean {d[Y].mean():.0f} kg/ha, sd {d[Y].std():.0f}")
    print("  saved features.parquet")
