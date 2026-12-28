# Nexora Healthcare AI — Frontend & Backend Integration Guide

> **Single source of truth** for every implemented, currently training, and planned medical ML/DL module — including exact API contracts, input/output JSON schemas, UI screens, verified metrics, and canonical model paths.

---

## 1. Overall Architecture

```mermaid
flowchart LR
    FE["Web & Mobile Frontend<br/>(Doctor Dashboard / Patient App / Admin)"] --> GW["FastAPI ML Gateway<br/>(Auth, Validation, Async Queue)"]
    GW --> DB["PostgreSQL<br/>(indian_medicine_data.csv, Patients, Audit Logs)"]
    GW --> TAB["Tabular / Time-Series Services<br/>(01 Demand, 02 No-Show, 03 Sepsis, 04 Readmission)"]
    GW --> SIG["Signal & NLP Services<br/>(05 ECG 12-Lead, 06 Clinical NLP)"]
    GW --> IMG["Medical Segmentation Services<br/>(07 CXR / Lung / Brain / Liver / Cardiac)"]
```

- **Sync endpoints (`< 1s`):** Tabular risk scores, medicine search, 2D CXR segmentation, single 12-lead ECG.
- **Async job endpoints (`POST -> job_id -> GET /jobs/{id}`):** Full 3D `.nii` / `.nii.gz` CT/MRI segmentation (Brain, Lung, Liver, Cardiac) so frontend requests never time out.
- **Canonical Weights Folder:** [final_models/](file:///Users/bokkadhanaraju/Documents/Nexora/ml_models/final_models/README.md) (plus new segmentation checkpoints under `medical_segmentation/models/` and untouched `clinical_nlp/`).

---

## 2. Module Status Matrix

| ID | Module | Modality | Status | Verified Metric | Primary Path |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | Medicine Demand Forecasting | Time-Series | `COMPLETE` | See `forecasting_outputs/` | `final_models/01_medicine_demand_forecasting/` |
| **02** | Appointment No-Show Prediction | Tabular | `COMPLETE` | Calibrated `v2` reports | `final_models/02_no_show_prediction/` |
| **03** | Patient Deterioration & Sepsis | Clinical Time-Series | `COMPLETE` | `PhysioNet 2019` + `MIMIC-IV`/`eICU` | `final_models/03_patient_deterioration/` |
| **04** | 30-Day Hospital Readmission | Tabular | `COMPLETE` | **`0.6889` Test AUROC** | `final_models/04_readmission_prediction/` |
| **05** | 12-Lead ECG & Arrhythmia | 1D Biosignal | `COMPLETE` | **`0.9315` Fold-10 Macro AUROC** | `final_models/05_ecg_diagnostics/` |
| **06** | Clinical NLP & Medicine Lookup | Text / Search | `COMPLETE` | Untouched production dir | `clinical_nlp/` + `indian_medicine_data.csv` |
| **07a** | CXR Lung Segmentation (2D) | Chest X-Ray | `COMPLETE` | **`0.9653` Test Dice** | `final_models/06_medical_segmentation_cxr/` |
| **07b** | Lung CT Tumour (3D/2.5D) | CT (`Task06_Lung`) | `COMPLETE` | **`0.4405` Test Dice / `0.7475` Prec** | Kaggle `lungtumour-seg-v2` |
| **07c** | Brain Tumour MRI (3D) | 4-Ch MRI (`BraTS`) | `COMPLETE` | **`0.8699` WT Dice / `0.7908` Mean** | `medical_segmentation/models/brain/` |
| **07d** | Liver & Liver Tumour (3-Class) | CT (`LiTS`) | `RUNNING (v4)` | Folds 1–3: `0.94–0.96` Liver Dice | Kaggle `liver-tumour-seg` |
| **07e** | Cardiac Multi-Chamber (4-Class) | Cine-MRI (`ACDC`) | `RUNNING (v2)` | Training `RV / MYO / LV` (`150` pts) | Kaggle `cardiac-mri-seg` |
| **07f** | Abdominal Spleen CT | CT (`Task09_Spleen`) | `CODE READY` | Local tests passed (`3/3`) | `medical_segmentation/src/train_abdominal_ct.py` |
| **08** | Future Planned Modules | Multi-Modal | `PLANNED` | See Section 5 | — |

---

## 3. Implemented Modules — Backend & Frontend Specs

### 01. Medicine Demand Forecasting
- **Purpose:** Forecast pharmacy/hospital medicine demand per SKU and time horizon to prevent stockouts and over-ordering.
- **Models:** `LightGBM`, `CatBoost`, `PyTorch BiGRU` (`final_models/01_medicine_demand_forecasting/`).
- **Backend API:** `POST /v1/demand/forecast`
  - **Input:** `{ "medicine_id": "STR", "horizon_days": 30, "recent_sales": [12, 14, ...], "store_id": "STR" }`
  - **Output:** `{ "dates": [...], "predicted_qty": [...], "lower_bound": [...], "upper_bound": [...], "reorder_alert": true }`
- **Frontend UI:** Admin/Pharmacy Inventory page — line chart with confidence band, reorder badge, CSV export, low-stock table.

### 02. Appointment No-Show Prediction
- **Purpose:** Estimate probability a scheduled patient misses an appointment so staff can send reminders or double-book smartly.
- **Models:** Calibrated `LightGBM / CatBoost / PyTorch MLP (v2)` (`final_models/02_no_show_prediction/`).
- **Backend API:** `POST /v1/noshow/predict`
  - **Input:** `{ "patient_age": 42, "lead_days": 14, "sms_received": 1, "previous_noshow_count": 1, "department": "Cardiology" }`
  - **Output:** `{ "noshow_probability": 0.68, "risk_tier": "High", "recommended_action": "Send SMS + Call Confirmation" }`
- **Frontend UI:** Reception / Scheduling dashboard — color-coded risk pill on appointment rows, one-click reminder trigger.

### 03. Patient Deterioration & Sepsis Early Warning
- **Purpose:** Continuous ward/ICU early warning predicting acute deterioration / sepsis hours ahead from hourly vitals & labs.
- **Models:** `LightGBM`, `CatBoost`, `PyTorch Causal GRU + Attention` (`final_models/03_patient_deterioration/`).
- **Backend API:** `POST /v1/deterioration/score`
  - **Input:** `{ "patient_id": "STR", "hourly_sequence": [{ "hr": 102, "spo2": 94, "map": 68, "temp": 38.4, "lactate": 2.3, ... }] }`
  - **Output:** `{ "risk_probability": 0.79, "alert_level": "Critical", "top_drivers": ["elevated lactate", "dropping MAP"] }`
- **Frontend UI:** ICU/Ward monitor grid — live risk trend sparkline, flashing escalation banner, driver tooltip. *(Show explicit disclaimer: clinical decision support only.)*

### 04. 30-Day Hospital Readmission Risk Prediction
- **Purpose:** Flag patients likely to return within 30 days **before discharge** to prioritize follow-up calls and care plans.
- **Models:** Calibrated `LightGBM + CatBoost + XGBoost + PyTorch TabularResNet` (`0.6889` Test AUROC, `final_models/04_readmission_prediction/`).
- **Backend API:** `POST /v1/readmission/predict`
  - **Input:** `{ "age": 67, "los_days": 6, "num_prior_inpatient": 2, "num_medications": 14, "diagnoses": ["E11", "I50"], "discharge_disposition": "Home" }`
  - **Output:** `{ "readmission_probability": 0.82, "risk_category": "High", "window_days": 30, "top_factors": [...], "follow_up_priority": "48h Nurse Call" }`
- **Frontend UI:** Discharge Checklist screen — risk gauge (`0–100%`), top contributing factors list, follow-up scheduler button.

### 05. 12-Lead ECG & Arrhythmia Detection
- **Purpose:** Multi-label rhythm/abnormality screening from 10-second 12-lead ECG signals (`PTB-XL` + `MIT-BIH` transfer).
- **Models:** `XResNet1D50_SE`, `ECG_CNN_BiGRU_Attn`, `LightGBM` (`0.9315` Fold-10 Macro AUROC, `final_models/05_ecg_diagnostics/`).
- **Backend API:** `POST /v1/ecg/analyze`
  - **Input:** Multipart `.npy`/`.csv`/JSON `[12, 1000]` (100 Hz) or `[12, 5000]` (500 Hz) waveform + `sampling_rate`.
  - **Output:** `{ "classes": { "NORM": 0.08, "MI": 0.74, "STTC": 0.61, "CD": 0.12, "HYP": 0.05 }, "primary_flag": "MI", "confidence": 0.74 }`
- **Frontend UI:** Interactive 12-lead waveform viewer + probability bar chart + doctor sign-off toggle.

### 06. Clinical NLP & Indian Medicine Search
- **Purpose:** Parse unstructured clinical notes/prescriptions into structured entities and look up Indian medicine brands/salts fast.
- **Assets:** `clinical_nlp/` + `indian_medicine_data.csv` (load into **PostgreSQL with `pg_trgm` trigram index** for typo-tolerant search).
- **Backend API:**
  - `POST /v1/nlp/extract` -> `{ "entities": [{ "text": "paracetamol", "type": "MEDICATION", "dose": "500mg" }], "summary": "..." }`
  - `GET /v1/medicines/search?q=paracetmol` -> fuzzy match returning brand, manufacturer, salt composition, price, pack size.
- **Frontend UI:** Prescription/Note analyzer pane with highlighted inline entities + instant autocomplete medicine search bar.

---

## 4. Medical Image Segmentation Suite (`Module 07`)

> **Frontend Pattern (shared across all segmentation screens):** Upload DICOM/NIfTI/PNG -> show **original image** + **toggleable colored mask overlay** + **opacity slider** + **slice scrubber (for 3D)** + **estimated area/volume badge** + **downloadable PNG/NIfTI mask**.

| Sub-Module | Endpoint | Input | Output Masks / Classes | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **07a. Chest X-Ray Lung** | `POST /v1/seg/cxr` *(sync)* | PNG/JPG (`1-ch` or `3-ch`) | `Lung` (`0/1`), area %, PNG overlay | **`0.9653` Test Dice** |
| **07b. Lung CT Tumour** | `POST /v1/seg/lung-ct` *(async)* | `.nii/.nii.gz` (`[-1000, 400]` HU) | `Lung Tumour` (`0/1`), volume cm³, slice masks | **`0.4405` Test Dice** (`0.7475` Prec) |
| **07c. Brain Tumour MRI** | `POST /v1/seg/brain-mri` *(async)* | 4-ch `.nii.gz` (`FLAIR/T1/T1gd/T2`) | `WT`, `TC`, `ET` (`3-ch`), volume cm³ | **`0.8699` WT Dice** (`SegResNet_3D`) |
| **07d. Liver & Tumour CT** | `POST /v1/seg/liver-ct` *(async)* | `.nii/.nii.gz` (`[-150, 250]` HU) | `0: Bg`, `1: Liver`, `2: Tumour` | `RUNNING (v4)` (Folds 1–3: `0.94–0.96` Liver) |
| **07e. Cardiac MRI (ACDC)** | `POST /v1/seg/cardiac-mri` *(async)* | Short-axis cine `.nii/.nii.gz` | `0: Bg`, `1: RV`, `2: MYO`, `3: LV` | `RUNNING (v2)` (`150` pts) |
| **07f. Spleen CT** | `POST /v1/seg/spleen-ct` *(async)* | `.nii/.nii.gz` (`[-150, 250]` HU) | `Spleen` (`0/1`) | Code ready (`train_abdominal_ct.py`) |

**Standard Async Segmentation Response Schema:**
```json
{
  "job_id": "seg_9f2a1c",
  "status": "COMPLETE",
  "modality": "brain_mri",
  "model_version": "monai_segresnet_3d_v1",
  "metrics": { "wt_volume_cm3": 24.6, "tc_volume_cm3": 11.2, "et_volume_cm3": 4.8 },
  "overlay_url": "/v1/jobs/seg_9f2a1c/overlay.zip",
  "mask_nifti_url": "/v1/jobs/seg_9f2a1c/mask.nii.gz"
}
```

---

## 5. Future Planned Modules & Production Upgrades (`Module 08`)

1. **Multi-Vendor Cardiac External Validation (`M&Ms`):**
   - Download `mnms_dataset` via [colab_download_mnms_to_gdrive.ipynb](file:///Users/bokkadhanaraju/Documents/Nexora/ml_models/medical_segmentation/colab_download_mnms_to_gdrive.ipynb) (`CSV` + `Validation` + `Training` folder-by-folder on Colab CPU) to validate the ACDC-trained model across Siemens, Philips, GE, and Canon scanners.
2. **Production Dataset Upgrades (Higher Clinical Dice):**
   - **Lung Tumour:** `LIDC-IDRI` (`1,018` CTs) to lift Dice above `0.44`.
   - **Brain Tumour:** `BraTS 2021` (`1,251+` scans) to expand beyond `Task01_BrainTumour` (`484` scans).
   - **Abdominal Multi-Organ:** Run `Task09_Spleen` (`train_abdominal_ct.py --task spleen`) + add `CHAOS`.
3. **Personalized Treatment Response Prediction:**
   - Predict patient-specific outcome likelihood across candidate treatments from longitudinal history, labs, diagnoses, and medications.
4. **Additional Planned Backend Safeguards:**
   - Unified **Explainability endpoint** (SHAP JSON for tabular models, Grad-CAM/overlay PNGs for imaging).
   - **Mandatory clinical disclaimer banner** in the frontend (*"Decision support only — verify with a licensed clinician"*).
   - **Local Indian hospital external validation + consent/audit logging** before any commercial clinical deployment.

---

## 6. Recommended Frontend Route Map

| Route | Modules Used | Key Actions |
| :--- | :--- | :--- |
| `/dashboard` | `02`, `03`, `04` | High-risk patient queue (Sepsis + Readmission + No-Show) |
| `/patients/:id` | `03`, `04`, `05`, `06` | Unified patient profile, timeline, ECG flags, extracted note entities |
| `/diagnostics/ecg` | `05` | Upload 12-lead ECG, inspect waveform & probabilities |
| `/diagnostics/imaging` | `07a–07f` | Upload X-ray/CT/MRI, view colored mask overlays & volumes |
| `/pharmacy` | `01`, `06` | Demand forecast charts + fuzzy Indian medicine search |
| `/discharge` | `04` | Pre-discharge risk assessment & follow-up prioritization |
