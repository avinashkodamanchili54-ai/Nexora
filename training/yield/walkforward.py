"""Two corrections, both standard practice in crop forecasting, neither cosmetic.

1. PREDICT THE ANOMALY, NOT THE YIELD.
   The 3-year rolling mean already carries a district's level and trend, and on its own it
   beat the full model (501 vs 514 RMSE). So make it the offset: the trees are asked only
   for this year's deviation from that normal. The model can then only add information.

2. WALK FORWARD.
   Training once on <=2009 and predicting 2015 freezes the learned relationship six years
   out. A deployed model is retrained every season, so score it that way: for each test
   year, train on every year before it.
"""
import pandas as pd, numpy as np, warnings
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings("ignore")

Y = "RICE YIELD (Kg per ha)"
ID = {Y, "Dist Name", "State Name", "district", "Dist Code", "State Code"}
df = pd.read_parquet("features.parquet").sort_values(["district", "Year"]).reset_index(drop=True)
NUM = [c for c in df.columns if c not in ID and pd.api.types.is_numeric_dtype(df[c])]

g = df.groupby("district", observed=True)[Y]
for k in (1, 2, 3):
    df[f"lag{k}"] = g.shift(k)
df["roll3"] = g.shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
df["roll5"] = g.shift(1).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
df["trend1"] = df["lag1"] - df["lag2"]
df["dev1"] = df["lag1"] - df["roll3"]
LAGS = ["lag1", "lag2", "lag3", "roll3", "roll5", "trend1", "dev1"]
FEATS = NUM + LAGS

df = df[df["lag1"].notna() & df["roll3"].notna()].reset_index(drop=True)
y = df[Y].values
base = df["roll3"].values                      # the offset we must beat


def model():
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=25,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
        random_state=0)


def run(anomaly):
    pred = np.full(len(df), np.nan)
    for yr in range(2010, 2016):
        tr = np.where(df.Year < yr)[0]
        te = np.where(df.Year == yr)[0]
        if not len(te):
            continue
        gm = y[tr].mean()
        sm = pd.Series(y[tr]).groupby(df["State Name"].iloc[tr].values).mean()
        Xtr = df.loc[tr, FEATS].copy()
        Xte = df.loc[te, FEATS].copy()
        Xtr["state_enc"] = df["State Name"].iloc[tr].map(sm).fillna(gm).values
        Xte["state_enc"] = df["State Name"].iloc[te].map(sm).fillna(gm).values
        if anomaly:
            m = model().fit(Xtr, y[tr] - base[tr])
            pred[te] = base[te] + m.predict(Xte)
        else:
            pred[te] = model().fit(Xtr, y[tr]).predict(Xte)
    return pred


def sc(p, mask, name):
    return {"n": name, "RMSE": float(np.sqrt(mean_squared_error(y[mask], p[mask]))),
            "MAE": mean_absolute_error(y[mask], p[mask]), "R2": r2_score(y[mask], p[mask])}


m1315 = (df.Year >= 2013).values
mall = (df.Year >= 2010).values
res_raw, res_anom = run(False), run(True)

for label, mask in [("TEST YEARS 2013-15", m1315), ("ALL WALK-FORWARD YEARS 2010-15", mall)]:
    print(f"\n=== {label}  (n={int(mask.sum())}) ===")
    rows = [sc(df["lag1"].values, mask, "  baseline: last year's yield"),
            sc(base, mask, "  baseline: 3-year rolling mean"),
            sc(res_raw, mask, "walk-forward, predicting yield"),
            sc(res_anom, mask, "walk-forward, predicting anomaly")]
    print(f"  {'':36s} {'RMSE':>7s} {'MAE':>7s} {'R2':>7s}")
    for r in rows:
        print(f"  {r['n']:36s} {r['RMSE']:7.0f} {r['MAE']:7.0f} {r['R2']:7.3f}")
    b, w = rows[1]["RMSE"], rows[3]["RMSE"]
    print(f"  anomaly model vs rolling-mean baseline: {(b-w)/b*100:+.1f}% RMSE, "
          f"MAE {rows[3]['MAE']/y[mask].mean()*100:.1f}% of a typical harvest")

ap = mall & df["State Name"].str.contains("Andhra", case=False, na=False).values
print(f"\n=== ANDHRA PRADESH only, 2010-15  (n={int(ap.sum())}) ===")
print(f"  {'':36s} {'RMSE':>7s} {'MAE':>7s} {'R2':>7s}")
for r in [sc(base, ap, "  baseline: 3-year rolling mean"),
          sc(res_anom, ap, "walk-forward, predicting anomaly")]:
    print(f"  {r['n']:36s} {r['RMSE']:7.0f} {r['MAE']:7.0f} {r['R2']:7.3f}")
