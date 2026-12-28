# Safe Cleanup Log & Canonical Alternatives

**Disk Before:** `270 GiB` used (`165 GiB` available)  
**Disk After:** `261 GiB` used (`174 GiB` available) — **`9 GiB` freed**  
**Protected Directories (Untouched Code):** `ml_models` source code, `clinical_nlp`, `mobile`, `nexora`, `imgshield`.

---

## 1. Deleted Redundant Archives & Duplicate Copies (Zero Unique Data Lost)

| Deleted Path | Approx. Size | Canonical Copy / Alternative |
| :--- | :---: | :--- |
| `ml_models/data/ptb-xl-1.0.3.zip` | `1.7 GB` | Extracted dataset kept at `ml_models/data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` |
| `ml_models/data/eicu-crd-demo-2.0.1.zip` | `130 MB` | Extracted dataset kept at `ml_models/data/eicu-collaborative-research-database-demo-2.0.1/` |
| `ml_models/data/mitdb-1.0.0.zip` | `73 MB` | Extracted dataset kept at `ml_models/data/mit-bih-arrhythmia-database-1.0.0/` |
| `ml_models/data/msd/Task04_Hippocampus.tar` | `28 MB` | Extracted dataset kept at `ml_models/data/msd/Task04_Hippocampus/` |
| `ml_models/medical_segmentation/kaggle_output_cxr/` | `566 MB` | Consolidated into `final_models/06_medical_segmentation_cxr/` |
| `ml_models/ecg_diagnostics/kaggle_output/` | `202 MB` | Consolidated into `final_models/05_ecg_diagnostics/` |
| `ml_models/production_medical_models/` | `421 MB` | Demand models moved to `final_models/01_medicine_demand_forecasting/`; NLP & No-Show duplicates removed (`clinical_nlp/` untouched; No-Show in `02_no_show_prediction/`) |
| `ml_models/no_show_prediction/noshowmodeloutput/`, `noshowmodelv2.zip`, `models/` | `48 MB` | Superseded by `final_models/02_no_show_prediction/` |
| `ml_models/deterioration_prediction/models/` | `0 B` | Canonical models in `final_models/03_patient_deterioration/` |
| `ml_models/medical_segmentation/data/synthetic_*` | `< 5 MB` | Regenerated automatically by `--synthetic-smoke` & `pytest` |

---

## 2. Cleared System Caches (`~8.1 GB` Freed — Automatically Re-Created If Needed)

| Cleared Cache | Size Freed | Alternative / Recovery |
| :--- | :---: | :--- |
| `~/.cache/huggingface` | `6.5 GB` | Re-downloads automatically from Hugging Face Hub if BioBERT/MedSAM is run locally again |
| `~/.cache/uv` | `888 MB` | `uv` package download cache; re-fetches on `uv pip install` |
| `~/Library/Caches/pip` | `486 MB` | `pip` wheel cache; re-fetches on `pip install` |
| `~/.torchxrayvision` | `260 MB` | Re-downloads automatically if `xrv.baseline_models.chestx_det.PSPNet()` is called |

---

## 3. Optional Large Items Found Outside Protected Folders (NOT Deleted — For Your Review)
If you want to free another **`~7+ GB`** safely:
- `~/Downloads/clinicnlpv3.zip` (`1.6 GB`), `biobert_full_bc5cdr_ncbi_maccrobat.zip` (`382 MB`), `best_clinical_nlp_model.zip` (`382 MB`), `bioclinicalbert_full_bc5cdr_ncbi_maccrobat.zip` (`381 MB`) — duplicate zips of checkpoints already in `ml_models/clinical_nlp/`
- `~/Downloads/m5-forecasting-accuracy/` (`430 MB`) — duplicate of `ml_models/m5-forecasting-accuracy/`
- `~/Downloads/kali-linux-2026.3-installer-arm64.iso` (`3.8 GB`) & `~/Downloads/Docker.dmg` (`550 MB`) — installers
- `~/Library/Caches/Google` (`2.3 GB`) & `~/Library/Caches/CocoaPods` (`864 MB`) — app/build caches
