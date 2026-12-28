# Indian pharmacy / hospital data acquisition plan

## Minimum useful data (daily or transaction level)
- anonymized pharmacy/hospital/store ID and district/state
- anonymized medicine/product ID (prefer generic molecule + strength + dosage form)
- date/time, quantity dispensed/sold, unit of measure
- returns/cancellations and substitutions
- inventory on hand, stockout start/end, receipts, purchase orders, expiry/batch
- price, discounts/promotions, supplier lead time and order constraints
- optional context: local holidays/festivals, weather, disease surveillance indicators

## Privacy and governance
1. Obtain written data-sharing permission and define purpose, retention, access and deletion.
2. Do not collect patient names, phone numbers, addresses, prescription images or direct identifiers.
3. Aggregate to product-store-day wherever possible; use pseudonymous keys.
4. Follow applicable Indian privacy, health-data, pharmacy and institutional requirements. Have the data owner/legal reviewer approve the protocol.
5. Keep a data dictionary and document missingness, stockouts, returns, unit conversions and code mappings.

## Suggested pilot
- 3–5 pharmacies or one hospital pharmacy
- 12–24 months minimum; 24–36 months preferred for annual seasonality
- 50–200 frequently dispensed medicines initially
- daily quantity, opening/closing stock, stockout flags and procurement lead times
- reserve the latest 8–12 weeks as untouched test data
- compare forecasts against current reorder rules and a seasonal-naive baseline

## Why this matters
The public Pharma Sales data has only eight ATC category aggregates. It cannot establish SKU-level reorder performance. A small, properly permissioned Indian dispensing dataset is more valuable for product validation than adding more unrelated retail benchmarks.
