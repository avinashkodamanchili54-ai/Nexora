# Nexora Final Production ML & Deep Learning Models

This directory holds **one canonical copy** of each trained ML/DL model, its preprocessor/calibrator artifacts, and its evaluation reports (`422 MB` total). All duplicate model copies were removed.

> **Note:** `clinical_nlp/` (`5.6 GB`) remains untouched at `../clinical_nlp/` per project instructions.

---

## Model Directory Index

| Folder | Module | Architecture | Canonical Artifacts & Reports |
| :--- | :--- | :--- | :--- |
| `01_medicine_demand_forecasting/` | Medicine Demand Forecasting | LightGBM, CatBoost, PyTorch BiGRU | `indian_pharma_models/`, `forecasting_outputs/`, `top2_*` |
| `02_no_show_prediction/` | Appointment No-Show Prediction | Calibrated LightGBM / CatBoost / PyTorch MLP (`v2`) | `models/`, `reports/` |
| `03_patient_deterioration/` | Patient Deterioration & Sepsis Early Warning | LightGBM, CatBoost, PyTorch Causal GRU + Attention (`PhysioNet 2019` + `MIMIC-IV` / `eICU` external) | `models/`, `reports/sepsis_full_benchmark.csv` |
| `04_readmission_prediction/` | 30-Day Hospital Readmission Risk | Calibrated `LightGBM + CatBoost + XGBoost + PyTorch TabularResNet` (`0.6889` Test AUROC) | `models/`, `reports/readmission_benchmark.csv` |
| `05_ecg_diagnostics/` | 12-Lead ECG & Arrhythmia Detection | `XResNet1D50_SE` + `ECG_CNN_BiGRU_Attn` + `LightGBM` (`0.9315` Fold-10 Macro AUROC) + `MIT-BIH` Transfer | `models/`, `reports/ptbxl_benchmark.csv` |
| `06_medical_segmentation_cxr/` | 2D Chest X-Ray Lung Segmentation | `SMP U-Net (ResNet34 + scSE)` (`0.9653` Test Dice) + `SMP U-Net++` | `models/`, `reports/cxr_seg_benchmark.csv` |

## Serving Note
Because each model's single canonical weights now live here in `final_models/`, point `models_dir` in each module's `src/api.py` (or `LungSegmenterService` / `ECGPredictorService` / `ReadmissionPredictorService`) to the corresponding `final_models/0X_.../models/` folder when deploying.
