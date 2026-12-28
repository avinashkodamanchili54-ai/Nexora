# 30-Day Hospital Readmission Risk Prediction

Clinical decision-support pipeline predicting unplanned 30-day hospital readmission risk using classical gradient boosting (**LightGBM**, **CatBoost**, **XGBoost**) + **PyTorch `TabularResNetReadmit`** (Entity Embeddings + QuantileTransformer + AMP) + a **Validation-calibrated Ensemble**.

## Structure
- `src/eda_and_cleaning.py`: Patient-grouped 70/15/15 split (`patient_nbr`), expired/hospice exclusion (`discharge_disposition_id` in `{11, 13, 14, 19, 20, 21}`), informative missingness (`weight_was_measured`, `"Not_Measured"` lab status), Train-only winsorization & EDA.
- `src/features_readmission.py`: Strictly-past patient history (`.shift(1)`), LACE proxy components, ICD-9 clinical chapters, medication titration intensity, and 5-fold patient-grouped OOF smoothed target encoding.
- `src/mimic_track.py`: Track B all-cause 30-day readmission builder on MIMIC-IV (`admissions.csv`, `patients.csv`, `diagnoses_icd.csv`, `labevents.csv`) + optional Track C Kaggle `/kaggle/input` auto-detector for the India Hospital Readmission Dataset.
- `src/train_tabular_readmission.py`: Calibrated LightGBM, CatBoost, XGBoost + 5-fold `StratifiedGroupKFold` CV.
- `src/train_pytorch_readmission.py`: PyTorch `TabularResNetReadmit` + Validation-optimized simplex ensemble.
- `src/api.py`: FastAPI `/predict_readmission` clinical decision-support endpoint.

## Quick Local Run
```bash
/Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python -m pytest tests/test_readmission.py -v
/Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python src/train_tabular_readmission.py
/Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python src/train_pytorch_readmission.py --epochs 20
```
