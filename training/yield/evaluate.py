"""Score the model three ways. Only two of them mean anything.

Random K-fold on panel data puts a district's 2004 in train and its 2005 in test. Those are
nearly the same row, so the score is inflated; it is shown only to size that inflation.
  temporal - train on the past, predict a future year (what a forecaster does)
  spatial  - predict a district never seen in training (what expansion to a new state does)

District identity is carried by a smoothed target encoding built from TRAINING ROWS ONLY,
inside each fold. Computing it once over the whole table would leak the test years' yields.
"""
import pandas as pd, numpy as np, warnings
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings("ignore")

Y = "RICE YIELD (Kg per ha)"
ID = {Y, "Dist Name", "State Name", "district", "Dist Code", "State Code"}
df = pd.read_parquet("features.parquet").reset_index(drop=True)
NUM = [c for c in df.columns if c not in ID and pd.api.types.is_numeric_dtype(df[c])]
DIST, STATE, y = df["district"], df["State Name"], df[Y].values
SMOOTH = 5.0


def encode(tr_idx, te_idx, cols=NUM, use_district=True):
    """Smoothed mean-yield encodings fitted on tr_idx only."""
    ytr = y[tr_idx]
    gm = ytr.mean()
    out = []
    for idx in (tr_idx, te_idx):
        X = df.loc[idx, cols].copy()
        X["state_enc"] = STATE.loc[idx].map(
            pd.Series(ytr).groupby(STATE.loc[tr_idx].values).mean()).fillna(gm).values
        if use_district:
            g = pd.Series(ytr).groupby(DIST.loc[tr_idx].values)
            sm = (g.sum() + SMOOTH * gm) / (g.count() + SMOOTH)
            X["dist_enc"] = DIST.loc[idx].map(sm).values
            X["dist_enc"] = X["dist_enc"].fillna(pd.Series(X["state_enc"].values, index=X.index))
        out.append(X)
    return out


def model():
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
        random_state=0)


def sc(yt, p, name):
    return {"split": name, "RMSE": float(np.sqrt(mean_squared_error(yt, p))),
            "MAE": mean_absolute_error(yt, p), "R2": r2_score(yt, p)}


def show(rows):
    print(f"  {'':36s} {'RMSE':>7s} {'MAE':>7s} {'R2':>7s}")
    for r in rows:
        print(f"  {r['split']:36s} {r['RMSE']:7.0f} {r['MAE']:7.0f} {r['R2']:7.3f}")


def cv(splitter, groups, use_district, label):
    pred = np.zeros(len(df))
    for tr, te in splitter.split(df, y, groups=groups):
        Xtr, Xte = encode(tr, te, use_district=use_district)
        pred[te] = model().fit(Xtr, y[tr]).predict(Xte)
    return sc(y, pred, label)


print("=== ALL YEARS ===")
rows = [sc(y, np.full(len(y), y.mean()), "  baseline: global mean"),
        cv(KFold(5, shuffle=True, random_state=0), None, True, "random 5-fold  (INFLATED)"),
        cv(GroupKFold(5), DIST.values, False, "spatial 5-fold, unseen district")]
show(rows)

print("\n=== TEMPORAL: train <=2009, test 2013-15 ===")
tr = np.where(df.Year <= 2009)[0]
te = np.where(df.Year >= 2013)[0]
print(f"  train {len(tr)}   test {len(te)}   (2010-12 held out as a gap)")
yte = y[te]
gm = y[tr].mean()
dm = pd.Series(y[tr]).groupby(DIST.loc[tr].values).mean()
rows = [sc(yte, np.full(len(yte), gm), "  baseline: global mean (train)"),
        sc(yte, DIST.loc[te].map(dm).fillna(gm).values, "  baseline: district mean (train)")]

Xtr, Xte = encode(tr, te)
rows.append(sc(yte, model().fit(Xtr, y[tr]).predict(Xte), "model, all features"))

NOW = [c for c in NUM if not any(k in c for k in
       ("TEMPERATURE", "PERCIPITATION", "EVAPOTRANS", "WINDSPEED", "rain", "dtr_", "aridity"))]
Xtr2, Xte2 = encode(tr, te, cols=NOW)
rows.append(sc(yte, model().fit(Xtr2, y[tr]).predict(Xte2), "model WITHOUT any weather"))
show(rows)

bd = rows[1]["RMSE"]
bm = rows[2]["RMSE"]
print(f"\n  model vs district-mean baseline: {(bd-bm)/bd*100:+.1f}% RMSE")
print(f"  weather's own contribution:      {(rows[3]['RMSE']-bm)/rows[3]['RMSE']*100:+.1f}% RMSE")
