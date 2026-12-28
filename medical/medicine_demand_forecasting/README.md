# Medicine Demand Forecasting — Reproducible Research Pack

This pack contains five notebook workflows for a hackathon prototype. It deliberately separates the pharmaceutical dataset from general retail benchmarks.

## Notebooks
1. `01_pharma_classical.ipynb` — Pharma Sales preparation, leakage-aware chronological holdout, LightGBM and CatBoost.
2. `02_m5_data_and_transfer.ipynb` — M5 conversion to long format, M5-trained LightGBM model, transfer experiment on the pharma series, and a target-domain baseline.
3. `03_rossmann_benchmark.ipynb` — Rossmann store-turnover benchmark. This is not medicine SKU demand.
4. `04_neural_nhits_tft.ipynb` — N-HiTS and TFT experiments using NeuralForecast / PyTorch Forecasting.
5. `05_chronos_zero_shot.ipynb` — Chronos-2 zero-shot probabilistic forecasts; documents the fine-tuning decision gate.

## Dataset downloads / attach in Kaggle
- Pharma Sales: https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data
- M5: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data (accept competition rules)
- Rossmann: https://www.kaggle.com/competitions/rossmann-store-sales/data (accept competition rules)

Kaggle: create a notebook, add the relevant dataset under **Add Input**, then run cells top-to-bottom.
Colab: download the dataset files to `/content/data` or mount Drive; the `find_file()` helper searches common paths.
Lightning AI: upload this folder or clone your repository into a Studio, install the notebook dependencies, and run the same notebooks.

## Important data limitations
- The Pharma Sales dataset contains daily/weekly/monthly/hourly aggregates for 8 ATC drug categories, not individual medicine SKU-level stock records. It is a useful public pharma-domain prototype, not a pharmacy-chain inventory dataset.
- A public mirror describes the source as 2014–2019 and CC BY-NC 4.0. Verify the original Kaggle dataset's current licence and attribution requirements before reuse. Non-commercial terms may not permit commercial product use.
- M5 is 30,490 Walmart item-store series with unit sales, calendar and prices. It is retail, not pharma.
- Rossmann is store-level turnover/sales with promotions and store attributes, not medicine-level quantities.
- Sales can understate true demand when an item is out of stock. True demand modelling needs inventory availability, stockout intervals, substitutions, returns and dispensing records.

## Shared modelling contract
`unique_id`, `ds` (date), `y` (nonnegative units / category sales), optional covariates.
Do not pool incompatible units or targets. Train and evaluate within each domain first.
Use chronological splits and rolling-origin backtests. Never randomly split time series.

## Recommended evaluation
Report MAE, RMSE, WAPE, signed bias, and (where meaningful) MASE. For probabilistic models, report pinball loss and empirical 80/90% interval coverage. Report results by series/category and horizon (7, 14, 28 days). Avoid MAPE when actual values can be zero.

## Transfer-learning interpretation
- M5 → Pharma LightGBM: compare zero-shot/direct prediction only if feature schemas and target scales are explicitly aligned; the notebook uses source-domain pretraining of a tree model as an initialization experiment, then target-domain refitting is a separate experiment. Tree models do not have neural-style reusable pretrained weights; do not call ordinary retraining "fine-tuning".
- N-HiTS: NeuralForecast supports transfer-learning workflows, but checkpoint compatibility, input window, horizon, and covariates must match. Use the notebook's model checkpoint as an experimental path, not a guaranteed one-click domain adaptation.
- Chronos-2: the official package exposes pretrained inference. Run zero-shot first. Do not assume a supported fine-tuning recipe exists for the selected checkpoint/version; fine-tuning is an optional research extension requiring the training code, compatible weights, and compute. A fine-tuning result must be compared against zero-shot and target-only training.

## Runtime guidance
- CPU: data inspection, LightGBM/CatBoost on 8 pharma series, metrics, inventory calculations.
- GPU: N-HiTS/TFT and Chronos inference; GPU availability is not guaranteed.
- M5 is large. Begin with a stratified sample of 500–2,000 series for iteration, then expand.
- Save outputs and checkpoints frequently. Kaggle/Colab sessions can terminate.

## Inventory decision logic (separate from ML)
For lead-time demand:
`reorder_point = forecast_demand_during_lead_time + safety_stock`
`recommended_order = max(0, reorder_point - on_hand - on_order)`
Use supplier lead time, pack size, minimum order quantity, expiry, cold-chain constraints, and service level. This is an operational heuristic, not a model output.
