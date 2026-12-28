# Clinical NLP Module (`Bio_ClinicalBERT` + Negation + Relations + Indian D3 Normalization)

Reproducible Clinical Document Understanding pipeline built independently under `/Users/bokkadhanaraju/Documents/Nexora/ml_models/clinical_nlp/`.

## Quick Start

1. **Run unit, alignment, negation, and API tests:**
   ```bash
   /Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python -m pytest ml_models/clinical_nlp/tests/ -v
   ```

2. **Train `Bio_ClinicalBERT` (or `BioBERT` comparison) with MLflow tracking:**
   ```bash
   # M2 8GB RAM MPS quick benchmark (600 docs):
   /Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python ml_models/clinical_nlp/src/train.py \
     --model-name emilyalsentzer/Bio_ClinicalBERT --epochs 3 --batch-size 8 \
     --max-train-samples 600 --max-eval-samples 200

   # Full dataset training (recommended on Colab/Kaggle GPU):
   python ml_models/clinical_nlp/src/train.py --model-name emilyalsentzer/Bio_ClinicalBERT --epochs 4 --include-ncbi
   ```

3. **Serve FastAPI `/extract` endpoint:**
   ```bash
   /Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/uvicorn ml_models.clinical_nlp.api.main:app --port 8010
   ```

## Clinical Safety & Limitations
- Extracted entities include exact character spans `(start_char, end_char)` and `evidence_text`.
- Low-confidence (`< 0.80`) or `uncertain` assertions automatically set `review_required: true`.
- Not intended for autonomous clinical decision-making without clinician review.
