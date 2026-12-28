# ECG Cardiac Diagnostics & Arrhythmia Transfer Learning

- **PTB-XL (`1.0.3`):** 12-lead ECG multi-label superclass diagnostics (`NORM`, `MI`, `STTC`, `CD`, `HYP`) using official patient-stratified folds (`1–8` Train, `9` Val, `10` Test), benchmarking **LightGBM (spectral/HRV features)**, **PyTorch `XResNet1D50_SE`**, **PyTorch `ECG_CNN_BiGRU_Attn`**, and **Hybrid Ensemble**.
- **MIT-BIH (`1.0.0`):** Inter-patient (`DS1 -> DS2`) AAMI 5-class arrhythmia classification comparing **From-Scratch** vs **Two-Stage Transfer Learning** from PTB-XL `XResNet1D50_SE`.
- **eICU-CRD Demo (`2.0.1`):** External multi-hospital ICU validation script at `../deterioration_prediction/src/validate_eicu_external.py`.
