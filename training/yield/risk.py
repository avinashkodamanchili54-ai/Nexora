"""The forecasting framing failed honestly, so test what this data can actually carry.

Forecasting next year's kg/ha beat nothing: a district's own 3-year mean was as good. But
that asked the model to predict the FUTURE from the PAST. The question ICRISAT was built
to answer is different, and useful: given the weather this district actually got this
season, did the harvest come in below its normal?

That is a risk flag, not a number, and it is what a state department or an alert can act on.
Scored two ways, both leakage-safe:
  spatial - GroupKFold by district, so the model is judged on districts it never saw
  temporal - walk forward, train on every earlier year
"""
import pandas as pd, numpy as np, warnings
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score
warnings.filterwarnings("ignore")

Y = "RICE YIELD (Kg per ha)"
ID = {Y, "Dist Name", "State Name", "district", "Dist Code", "State Code"}
df = pd.read_parquet("features.parquet").sort_values(["district", "Year"]).reset_index(drop=True)
NUM = [c for c in df.columns if c not in ID and pd.api.types.is_numeric_dtype(df[c])]

g = df.groupby("district", observed=True)[Y]
df["roll3"] = g.shift(1).rolling(3, min_periods=2).mean().reset_index(level=0, drop=True)
df = df[df["roll3"].notna()].reset_index(drop=True)

df["anom"] = df[Y] / df["roll3"] - 1.0                     # fraction above/below normal
df["bad"] = (df["anom"] < -0.10).astype(int)               # a harvest >10% below normal
y_an, y_bad = df["anom"].values, df["bad"].values
print(f"  {len(df)} district-years | bad years: {y_bad.mean()*100:.1f}% "
      f"| anomaly sd {y_an.std()*100:.1f}%\n")

# weather and inputs only; no lag features, since the lags define the baseline
WX = [c for c in NUM if c not in ("roll3",)]


def clf():
    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.12, random_state=0)


def reg():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.12, random_state=0)


X = df[WX]
print("=== SPATIAL (GroupKFold by district, 5 folds) ===")
pb = np.zeros(len(df)); pa = np.zeros(len(df))
for tr, te in GroupKFold(5).split(X, y_bad, groups=df["district"].values):
    pb[te] = clf().fit(X.iloc[tr], y_bad[tr]).predict_proba(X.iloc[te])[:, 1]
    pa[te] = reg().fit(X.iloc[tr], y_an[tr]).predict(X.iloc[te])
print(f"  bad-year flag   ROC AUC {roc_auc_score(y_bad, pb):.3f}"
      f"   PR AUC {average_precision_score(y_bad, pb):.3f}  (base rate {y_bad.mean():.3f})")
print(f"  anomaly size    R2      {r2_score(y_an, pa):.3f}")

print("\n=== TEMPORAL (walk forward, 2010-15) ===")
mb = np.full(len(df), np.nan); ma = np.full(len(df), np.nan)
for yr in range(2010, 2016):
    tr = np.where(df.Year < yr)[0]; te = np.where(df.Year == yr)[0]
    if not len(te): continue
    mb[te] = clf().fit(X.iloc[tr], y_bad[tr]).predict_proba(X.iloc[te])[:, 1]
    ma[te] = reg().fit(X.iloc[tr], y_an[tr]).predict(X.iloc[te])
k = ~np.isnan(mb)
print(f"  bad-year flag   ROC AUC {roc_auc_score(y_bad[k], mb[k]):.3f}"
      f"   PR AUC {average_precision_score(y_bad[k], mb[k]):.3f}  (base rate {y_bad[k].mean():.3f})")
print(f"  anomaly size    R2      {r2_score(y_an[k], ma[k]):.3f}")

print("\n=== what a flag at a usable threshold would do (temporal) ===")
for q in (0.10, 0.20, 0.30):
    thr = np.quantile(mb[k], 1 - q)
    sel = mb[k] >= thr
    prec = y_bad[k][sel].mean(); rec = y_bad[k][sel].sum() / y_bad[k].sum()
    print(f"  flag the riskiest {q*100:4.0f}% of district-years: "
          f"{prec*100:4.1f}% of them really were bad (base {y_bad[k].mean()*100:.1f}%), "
          f"catching {rec*100:4.1f}% of all bad years  -> {prec/y_bad[k].mean():.2f}x better than chance")
