"""Just the decisive question: does blocking the YEAR kill the spatial score?"""
import pandas as pd, numpy as np, warnings, time
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

Y = "RICE YIELD (Kg per ha)"
ID = {Y, "Dist Name", "State Name", "district", "Dist Code", "State Code"}
df = pd.read_parquet("features.parquet").sort_values(["district", "Year"]).reset_index(drop=True)
NUM = [c for c in df.columns if c not in ID and pd.api.types.is_numeric_dtype(df[c])]
g = df.groupby("district", observed=True)[Y]
df["roll3"] = g.shift(1).rolling(3, min_periods=2).mean().reset_index(level=0, drop=True)
df = df[df["roll3"].notna()].reset_index(drop=True)
df["bad"] = (df[Y] / df["roll3"] - 1.0 < -0.10).astype(int)
y = df["bad"].values
X = df[[c for c in NUM if c != "roll3"]]

def clf():
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.12, random_state=0)

t = time.time()
p = np.zeros(len(df))
for tr, te in GroupKFold(5).split(X, y, groups=df["district"].values):
    p[te] = clf().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
a1 = roc_auc_score(y, p)

p2 = np.full(len(df), np.nan)
for yr in sorted(df.Year.unique()):
    te = np.where(df.Year == yr)[0]; tr = np.where(df.Year != yr)[0]
    if len(te) < 20: continue
    p2[te] = clf().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
k = ~np.isnan(p2)
a2 = roc_auc_score(y[k], p2[k])

print(f"  district blocked, YEARS SHARED     ROC AUC {a1:.3f}")
print(f"  YEAR blocked (leave-one-year-out)  ROC AUC {a2:.3f}")
print(f"\n  blocking the year costs {(a1-a2):.3f} AUC "
      f"({(a1-0.5-(a2-0.5))/(a1-0.5)*100:.0f}% of the signal above chance)")
print(f"  [{time.time()-t:.0f}s]")
