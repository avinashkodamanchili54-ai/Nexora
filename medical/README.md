# ML & Deep Learning Workspace (`ml_models`)

This directory is an independent workspace for Machine Learning and Deep Learning models, completely separate from the Krishi Sakhi (`Nexora/`) application.

## Structure
- `.venv/` — Python 3.11 environment with PyTorch (Apple Silicon MPS), `torchvision`, `torchaudio`, `scikit-learn`, `xgboost`, `lightgbm`, `transformers`, `datasets`, `accelerate`, `peft`, `pandas`, `numpy`, `scipy`, `matplotlib`, and `seaborn`.
- `.agents/skills/` — Project-scoped ML, Scientific, Data Quality, and ML4T Agent Skills (`SKILL.md`).
- `data/` — Raw and processed datasets.
- `models/` — Saved model checkpoints and artifacts.
- `src/` — Reusable model definitions, data loaders, and training pipelines.
- `scripts/` — CLI training and evaluation scripts.
- `notebooks/` — Exploratory notebooks.
- `SKILLS_INVENTORY.md` — Full catalog of installed global and project-level ML skills.

## Activate Environment
```bash
conda activate /Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv
# or run directly:
/Users/bokkadhanaraju/Documents/Nexora/ml_models/.venv/bin/python
```
