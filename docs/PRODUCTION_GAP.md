# How far this is from production, measured on 24 December 2026

Everything below was run, not estimated. Where something was not tested, it says so.

## What was run today

The real app, with the real satellite code, against real Sentinel-1 and Sentinel-2 images.
Accounts were kept in a local file so no real database was touched.

### Works, on screen, on a field outlined by hand

A 5-corner, 10.76-acre field at Tekkali, Andhra Pradesh:

| Shown | Value |
|---|---|
| Last clear image | 22 Dec 2026 |
| Greenness (NDVI) | 0.27 |
| Moisture (NDMI) | -0.04 |
| Clear of cloud | 100% |
| Verdict | "Greenness is falling. This is normal when a crop ripens or is harvested." |

Weather filled in once the place was saved: 18.4 C, humidity 89%, Tekkali.
A sowing date of 20 Sep 2026 gave "Ripening / Maturity" (95 days). Nothing was invented.

### Step 3 across 14 outlines on satellite-confirmed cropland

Answered **14 of 14**. Time per field: **median 21.4 s, worst 29.3 s**.

### Step 4 (weak patches), not released

- As at today: ran on 4 of 14. Ten said "no green crop" - the kharif crop is already harvested.
- As at 31 Oct, in season: ran on **12 of 14**, flagged **2 patches in total**.

It is conservative rather than trigger-happy. Whether a flagged patch is a real problem is still
unproven: that needs someone to walk the field.

### Step 5 (planting day from radar), not released

Produced a guess on **14 of 14** outlines, from 13-18 radar views each.
**This is not a score.** No planting date is known for any of these places, so nothing here says
whether a guess is right.

## Faults found by running it, and fixed today

1. **The sowing date box had no label.** The input rendered with an empty label and empty help
   text, because the wording lives under `farmPage` and was read from the top level.
2. **The browser decided the growth stage.** The page sent `growth_stage` from its own stale
   state, so a field saved with a real sowing date was stored as "Sowing date not given". The
   stage is now derived on the server in `app/services/growth_stage.py` and the browser's value is
   overwritten. Confirmed: sending a wrong stage with a 95-day-old date returns "Ripening /
   Maturity", 95 days.
3. **The form invented a sowing date** (`2026-10-15`) and guessed "30 days" when told nothing.

Backend tests: **153 passed**.

## The gap, by area

"Ready" is a judgement; the evidence for it is not.

| Area | Ready | What is missing |
|---|---|---|
| Satellite field check (step 3) | ~70% | 21 s per field with no caching. Correctness proven (0.936 against Landsat); speed is not production speed. |
| Leaf disease diagnosis | ~20% | **When a model fails to load it picks a disease from the image hash and reports 85-98% confidence.** The app showed "0/2 Models" throughout today's run, so this is what a farmer would have got. Accuracy also unproven above 90%: the retrain is running now. |
| Steps 4 and 5 | ~50% built, 0% proven | Both run on real outlines. Neither has been checked against ground truth. Correctly withheld. |
| Weather and alerts | ~60% | Works. The alert bell still calls a function that does not exist in `alerts.py`. |
| Languages | ~45% | **9 of 20 components use i18n; 11 do not.** Two parallel systems exist (`UI_STRINGS` and i18next). The whole dashboard stays English when Telugu is chosen. |
| Security | ~25% | CORS open to `*`; a default `JWT_SECRET`; the farmer list and scan history need no login; a key sits in `config.py`. |
| Phone call agent | 0% | Planned only. Nothing built. |
| Running it for real | ~15% | No CI, no frontend tests, no error tracking, no monitoring, no deployment. |

## The honest headline

Weighting those by how much a farmer depends on them, the product is roughly **35-40% of the way
to production**, so **about 60-65% of the gap is still to fill**.

That number is a judgement. These three are not, and they are what the figure mostly rests on:

1. The leaf scanner can fabricate a diagnosis with a confident percentage. Until that is removed,
   the headline feature is unsafe to put in front of a farmer, whatever the model accuracy is.
2. Nothing is deployed, tested in CI, or monitored.
3. More than half the interface does not translate.

The geospatial work is the most production-ready part, because it is the part that was made to
refuse to answer when it does not know.
