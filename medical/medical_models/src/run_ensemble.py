"""Top-2 Ensemble Runner: Combines CatBoost (Train+Val) + PyTorch BiGRU (Train+Val).

How the Ensemble works:
- It does NOT train a separate 3rd model from scratch.
- Instead, it loads BOTH trained top models (`top2_catboost_trainval.joblib` and
  `top2_dl_bigru_trainval.pt`), generates predictions from each on the same input
  window, and blends them (`0.50 * CatBoost + 0.50 * PyTorch_BiGRU`).
"""

import json
from pathlib import Path
import sys
import warnings

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features_pharma import ATC_CATEGORIES, acc_pct, build_rich_dataset
from train_deep_learning_mps import DEVICE, ResidualBiGRUForecaster, build_sequences

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main():
    # 1. Load Ensemble Config
    config = {
        "ensemble_name": "Top2_CatBoost_PyTorch_BiGRU",
        "weights": {"catboost": 0.50, "pytorch_bigru": 0.50},
        "catboost_artifact": "models/top2_catboost_trainval.joblib",
        "pytorch_artifact": "models/top2_dl_bigru_trainval.pt",
        "recommended_for_7d": "CatBoost (79.87% accuracy)",
        "recommended_for_28d": "Top2_Ensemble (83.48% accuracy)",
    }
    (MODELS_DIR / "top2_ensemble_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # 2. Run PyTorch BiGRU predictions
    ckpt = torch.load(MODELS_DIR / "top2_dl_bigru_trainval.pt", map_location="cpu")
    (_, _, _), (_, _, _), (X_te, c_te, _), meta_te, _ = build_sequences()
    dl_model = ResidualBiGRUForecaster(n_features=X_te.shape[2], n_cats=len(ATC_CATEGORIES), hidden_dim=64).to(DEVICE)
    dl_model.load_state_dict(ckpt["state_dict"])
    dl_model.eval()
    with torch.no_grad():
        dl_preds = dl_model(torch.tensor(X_te).to(DEVICE), torch.tensor(c_te).to(DEVICE)).cpu().numpy()
    meta_te["dl_7d"] = np.maximum(0.0, dl_preds[:, 0] * meta_te["scale"].values)
    meta_te["dl_28d"] = np.maximum(0.0, dl_preds[:, 1] * meta_te["scale"].values)

    # 3. Load CatBoost bundle and blend 50/50
    cb_bundle = joblib.load(MODELS_DIR / "top2_catboost_trainval.joblib")
    for h in (7, 28):
        df, feat_cols = build_rich_dataset(h)
        dl_col = f"dl_{h}d"
        rows = []
        for cat in ATC_CATEGORIES:
            sub = df[(df["category"] == cat) & (df["split"] == "test")].copy()
            sub["ds_str"] = sub["ds"].dt.strftime("%Y-%m-%d")
            te = sub.merge(meta_te[meta_te["category"] == cat][["ds", dl_col]], left_on="ds_str", right_on="ds", how="inner")
            cb_p = np.maximum(0.0, cb_bundle[f"{h}d"][cat].predict(te[feat_cols]))
            dl_p = te[dl_col].values
            ens_p = config["weights"]["catboost"] * cb_p + config["weights"]["pytorch_bigru"] * dl_p
            rows.append(pd.DataFrame({"y": te["y_target"].values, "cb": cb_p, "dl": dl_p, "ens": ens_p}))
        all_h = pd.concat(rows, ignore_index=True)
        print(f"{h:2d}-Day Test Accuracy -> CatBoost: {acc_pct(all_h['y'], all_h['cb'])}% | PyTorch BiGRU: {acc_pct(all_h['y'], all_h['dl'])}% | Ensemble: {acc_pct(all_h['y'], all_h['ens'])}%")


if __name__ == "__main__":
    main()
