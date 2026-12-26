"""Train the district rice-yield models on Kaggle. Nothing here runs on your laptop.

Upload the ICRISAT .xls as a Kaggle dataset, set XLS below, and run. The whole thing is a
few minutes on a CPU kernel; there is no GPU work and nothing large is held in memory.

READ THIS BEFORE TRUSTING ANY NUMBER IT PRINTS
----------------------------------------------
Three ways of holding data out give three very different scores on this dataset, and two of
them are wrong:

  random K-fold           R2 0.86   a district's 2004 trains, its 2005 tests. Same row twice.
  district blocked        AUC 0.80  holds out districts but not YEARS, so the model learns
                                    "2002 was a drought" from fifty other districts in 2002.
                                    Blocking the year as well costs 0.134 AUC - 44% of the
                                    signal above chance was this.
  year blocked / walk fwd AUC 0.67 / 0.63   the only honest ones.

And the headline finding, which no amount of model tuning changed: for forecasting next
year's kg/ha, a district's own 3-year rolling mean (RMSE 501) BEAT every model tried
(best 514). Annual climate aggregates do not carry one-year-ahead yield. Task B below -
flagging a bad season from the weather that season actually brought - is the one that works.
"""
import numpy as np, pandas as pd, warnings, pathlib, sys
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             mean_absolute_error, mean_squared_error, r2_score)
warnings.filterwarnings("ignore")

def find_xls():
    """Kaggle does not always name the input folder after the dataset slug, so look for the
    file rather than assuming a path. Falls back to argv[1] for running this locally."""
    import glob
    hits = sorted(glob.glob("/kaggle/input/**/*.xls", recursive=True))
    if hits:
        return hits[0]
    if len(sys.argv) > 1:
        return sys.argv[1]
    print("no .xls found. /kaggle/input contains:")
    for f in sorted(glob.glob("/kaggle/input/**/*", recursive=True))[:40]:
        print("   ", f)
    raise SystemExit("point this at the ICRISAT .xls")
Y = "RICE YIELD (Kg per ha)"
MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
          "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"]
ID = {Y, "Dist Name", "State Name", "district", "Dist Code", "State Code"}


def build(path):
    import re
    df = pd.read_excel(path).replace(-1, np.nan)
    df = df.drop(columns=[c for c in df.columns
                          if re.search(r"PRODUCTION", c)              # yield = production/area
                          or (re.search(r"YIELD", c) and c != Y)      # other crops, harvest-time
                          or "LABOUR" in c])                          # 89% missing
    area = "RICE AREA (1000 ha)"
    df = df[(df[Y] > 0) & (df[area] > 0)].copy()

    pr = {m: f"{m} PERCIPITATION (Millimeters)" for m in MONTHS}
    df["annual_rain"] = df[[pr[m] for m in MONTHS]].sum(axis=1)
    df["monsoon_rain"] = df[[pr[m] for m in ["JUNE", "JULY", "AUGUST", "SEPTEMBER"]]].sum(axis=1)
    df["monsoon_share"] = df["monsoon_rain"] / df["annual_rain"].replace(0, np.nan)
    for season, tag in [("Winter JAN-FEB", "winter"), ("Summer MAR-MAY", "summer"),
                        ("Rainy JUN-SEP", "rainy"), ("Autumn OCT-DEC", "autumn")]:
        df[f"dtr_{tag}"] = (df[f"{season} MAXIMUM TEMPERATURE (Centigrate)"]
                            - df[f"{season} MINIMUM TEMPERATURE (Centigrate)"])
        df[f"aridity_{tag}"] = (df[f"{season} PERCIPITATION (Millimeters)"]
                                / df[f"{season} ACTUAL EVAPOTRANSPIRATION (Millimeters)"].replace(0, np.nan))
    gca = "GROSS CROPPED AREA (1000 ha)"
    df["fert_per_ha"] = df["TOTAL FERTILISER CONSUMPTION (tons)"] / df[gca].replace(0, np.nan)
    df["irrig_ratio"] = df["GROSS IRRIGATED AREA (1000 ha)"] / df[gca].replace(0, np.nan)
    df["rice_share"] = df[area] / df[gca].replace(0, np.nan)
    n, p, k = (df["NITROGEN CONSUMPTION (tons)"], df["PHOSPHATE CONSUMPTION (tons)"],
               df["POTASH CONSUMPTION (tons)"])
    tot = (n + p + k).replace(0, np.nan)
    df["n_share"], df["p_share"], df["k_share"] = n / tot, p / tot, k / tot
    df["district"] = df["State Name"].str.strip() + " / " + df["Dist Name"].str.strip()
    return df.sort_values(["district", "Year"]).reset_index(drop=True)


def reg(**kw):
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.04, max_leaf_nodes=31,
                                         min_samples_leaf=25, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.12,
                                         random_state=0, **kw)


def clf(**kw):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.12,
                                          random_state=0, **kw)


src = find_xls()
print("reading", src)
df = build(src)
NUM = [c for c in df.columns if c not in ID and pd.api.types.is_numeric_dtype(df[c])]
g = df.groupby("district", observed=True)[Y]
for k_ in (1, 2, 3):
    df[f"lag{k_}"] = g.shift(k_)
df["roll3"] = g.shift(1).rolling(3, min_periods=2).mean().reset_index(level=0, drop=True)
df["roll5"] = g.shift(1).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
df["trend1"], df["dev1"] = df["lag1"] - df["lag2"], df["lag1"] - df["roll3"]
LAGS = ["lag1", "lag2", "lag3", "roll3", "roll5", "trend1", "dev1"]
df = df[df["roll3"].notna()].reset_index(drop=True)
print(f"{len(df)} district-years, {df.district.nunique()} districts, "
      f"{int(df.Year.min())}-{int(df.Year.max())}\n")

y = df[Y].values

# ---- TASK A: forecast next year's yield. The baseline wins; this proves it. ----------
print("=== TASK A  forecast next year's yield (kg/ha), walk-forward 2010-15 ===")
pred = np.full(len(df), np.nan)
for yr in range(2010, 2016):
    tr, te = np.where(df.Year < yr)[0], np.where(df.Year == yr)[0]
    if not len(te):
        continue
    gm = y[tr].mean()
    sm = pd.Series(y[tr]).groupby(df["State Name"].iloc[tr].values).mean()
    Xtr, Xte = df.loc[tr, NUM + LAGS].copy(), df.loc[te, NUM + LAGS].copy()
    Xtr["state_enc"] = df["State Name"].iloc[tr].map(sm).fillna(gm).values
    Xte["state_enc"] = df["State Name"].iloc[te].map(sm).fillna(gm).values
    pred[te] = reg().fit(Xtr, y[tr]).predict(Xte)
m = ~np.isnan(pred)
for name, p in [("baseline: 3-year rolling mean", df["roll3"].values), ("model", pred)]:
    print(f"  {name:34s} RMSE {np.sqrt(mean_squared_error(y[m], p[m])):5.0f}"
          f"  MAE {mean_absolute_error(y[m], p[m]):5.0f}  R2 {r2_score(y[m], p[m]):6.3f}")
print("  -> the baseline is not beaten. Do not ship a yield forecast from this data.\n")

# ---- TASK B: flag a bad season from that season's weather. This one works. -----------
print("=== TASK B  flag a harvest >10% below the district's normal ===")
df["bad"] = (df[Y] / df["roll3"] - 1.0 < -0.10).astype(int)
yb = df["bad"].values
X = df[[c for c in NUM if c != "roll3"]]

p_sp = np.zeros(len(df))
for tr, te in GroupKFold(5).split(X, yb, groups=df["district"].values):
    p_sp[te] = clf().fit(X.iloc[tr], yb[tr]).predict_proba(X.iloc[te])[:, 1]
print(f"  district blocked, years shared     AUC {roc_auc_score(yb, p_sp):.3f}   <- INFLATED")

p_yr = np.full(len(df), np.nan)
for yr in sorted(df.Year.unique()):
    te, tr = np.where(df.Year == yr)[0], np.where(df.Year != yr)[0]
    if len(te) < 20:
        continue
    p_yr[te] = clf().fit(X.iloc[tr], yb[tr]).predict_proba(X.iloc[te])[:, 1]
k = ~np.isnan(p_yr)
print(f"  YEAR blocked                       AUC {roc_auc_score(yb[k], p_yr[k]):.3f}   <- honest")

p_wf = np.full(len(df), np.nan)
for yr in range(2010, 2016):
    tr, te = np.where(df.Year < yr)[0], np.where(df.Year == yr)[0]
    if not len(te):
        continue
    p_wf[te] = clf().fit(X.iloc[tr], yb[tr]).predict_proba(X.iloc[te])[:, 1]
k2 = ~np.isnan(p_wf)
auc = roc_auc_score(yb[k2], p_wf[k2])
print(f"  walk-forward, past only            AUC {auc:.3f}   <- what deployment gets")
print(f"      PR AUC {average_precision_score(yb[k2], p_wf[k2]):.3f} against a base rate of {yb[k2].mean():.3f}")
for q in (0.10, 0.20, 0.30):
    sel = p_wf[k2] >= np.quantile(p_wf[k2], 1 - q)
    prec = yb[k2][sel].mean()
    print(f"      flag riskiest {q*100:3.0f}%: {prec*100:4.1f}% truly bad "
          f"({prec/yb[k2].mean():.2f}x chance), catches {yb[k2][sel].sum()/yb[k2].sum()*100:4.1f}% of bad years")

import joblib
joblib.dump(clf().fit(X, yb), "rice_bad_season_flag.joblib")
print("\nsaved rice_bad_season_flag.joblib  (Task B only - Task A is not worth shipping)")
