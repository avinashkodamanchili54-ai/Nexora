# Satellite insights for Krishi Sakhi: plan with proof

**Goal:** tell a farmer how their field is changing, and where to look, using free satellite data.

**Rule:** a feature goes to farmers only after it passes its test. Anything without proof is marked "not proven".

Status: plan and data tests done, nothing built in the app. Date: 24 December 2026.

## 1. Decision

**Use FarmVibes.AI's methods and the same open satellite data. Do not run its full platform on our Mac.**

| Fact checked | Result |
|---|---|
| Licence | MIT, so free to use and change if we keep Microsoft's notice. No time limit |
| Active? | Yes, not archived; last commits seen are from October 2026 |
| Computer needed | Linux, at least 16 GB memory, 4 CPU cores, 512 GB storage. Our Mac has 8 GB |
| Its field health workflow, `ndvi_summary` | Sentinel-2 images, cloud removal, then average, lowest, highest and spread for each field. We can build this directly |
| Indian weather support | An open request (issue 236), not found in its workflow list. Our app already uses Open-Meteo |

If we later rent a Linux server, we can run the real FarmVibes.AI there and compare its results with ours.

## 2. What we tested on 24 December 2026

### Test A: is there free data for our area? Yes
At one point in Telangana (17.05 N, 79.55 E), from 1 June to 24 December:
- 51 Sentinel-2 images and 16 radar images, with no account or payment.
- Land cover data says the 1.2 km test area is 90% cropland.

### Test B: does it show a crop growing? Yes

| Date | Greenness (NDVI) | Moisture index (NDMI) |
|---|---|---|
| 16 June | 0.22 | -0.15 |
| 10 August | 0.41 | 0.29 |
| 9 September | 0.75 | 0.32 |
| 14 October | 0.82 | 0.38 |
| 18 November | 0.33 | 0.01 |
| 23 December | 0.27 | 0.18 |

This is a clear season: growth, peak, then harvest or drying. We do not know which crop it was.

### Test C: do two different satellites agree? Yes, on pattern
Sentinel-2 against Landsat, 6 image pairs taken 1 to 3 days apart, 8,059 points:
- **Correlation 0.978** overall, and 0.91 to 0.97 within each pair.
- Average difference 0.072. Sentinel read lower by 0.069.
- We checked for a calibration mistake using a second data provider. Both gave the same result, so our calculation is right and the gap comes from differences between the satellite products.
- One pair (4 October) differed by 0.135, possibly from thin cloud.

**Lesson:** use one satellite for trends, and never raise an alert from a single image.

### Test D: how often is the ground visible? Not always
Days with at least 80% clear ground in a 200 m box, 1 June to 24 December. All 618 reads worked.

| Area | Clear days | Clear in July and August | Longest gap |
|---|---|---|---|
| Guntur, AP | 14 | 1 | 53 days |
| West Godavari, AP | 16 | 4 | 35 days |
| Nalgonda, Telangana | 20 | 1 | 55 days |
| Thanjavur, Tamil Nadu | 16 | 6 | 55 days |
| Raichur, Karnataka | 15 | 1 | 57 days |
| Karnal, Haryana | 30 | 6 | 20 days |
| Bardhaman, West Bengal | 22 | 1 | 55 days |

**Lesson:** in the monsoon, clouds can hide a field for almost two months. The app must show the image date and say when it has no recent view. Radar sees through cloud and gave 16 readings, but its meaning for our crops is not proven yet.

## 3. What we will and will not tell farmers

| Insight | Status |
|---|---|
| "Your field's greenness is rising, steady or falling" | Data proven; field-size test needed (step 2) |
| "This corner is weaker than the rest. Check it" | Test needed (step 4) |
| "Your field is behind similar fields nearby" | Test needed (step 4) |
| Field moisture trend | Data proven; its link to irrigation need is not |
| View during cloudy weeks, by radar | Built, not released. Radar is available (step 5), the growth stage it suggests is unproven |
| **Disease name from satellite** | **No.** We found no proven method for small Indian farms. Leaf photos remain the way to name a disease |
| **Exact soil nutrients or fertilizer dose** | **No.** The free soil map gives broad estimates, not a soil test |
| **Yield in kilograms** | **No.** Needs real harvest records |

**Will this raise disease model accuracy?** There is no proof that it will. It tells the farmer *where* to look and take a photo. The v4 training is what targets photo accuracy. We could later test satellite and weather data as extra inputs, once we have photos with field locations and expert-checked diagnoses.

**Small fields:** Sentinel-2 squares are 10 m wide. One acre is about 40 squares, and roughly 20 after removing the edges. Fields under half an acre get "too small for satellite view".

## 4. Unproven information already in our app

**Status, 24 December 2026:** the first four rows are fixed in the code and covered by `backend/tests/test_weather_honesty.py`.

Fix these first, because satellite results would sit beside them:

| Where | Problem | Fix |
|---|---|---|
| `weather_service.py`, disease risk radar | Percentages for blast and blight come from made-up formulas | Remove the percentages. Show the real humidity and temperature until a published method is tested |
| `weather_service.py`, weather failure | Shows invented temperature and rain, and can mark a day "Safe" to spray | Say "weather not available" |
| `weather_service.py`, unknown place | Silently uses Guntur | Ask for the location again |
| `weather.py`, outbreaks | Shows a demo outbreak when there are none | Show "no reports" |
| `farmers.json` | 22 of 26 entries have an outline, but at least 20 of those look like test entries ("Ramesh", "SystemTest Farmer"), so there are almost no real outlines (an earlier version of this plan wrongly said 0) | Ask for the outline; satellite results need it |

A lead to test for rice blast: a 1965 Indian study linked outbreaks to nights of 20 to 26 °C with humidity of 90% or more for a week. **Tested on 24 December 2026 against 15,670 district-weeks of farmer calls and it failed** (see step 7 below). The percentages stay out of the app.

## 5. How it will work

```mermaid
flowchart LR
  A[Field outline] --> B[Free Sentinel-2 catalogue]
  B --> C[Read only the field's pixels]
  C --> D[Remove cloud and edge pixels]
  D --> E[Greenness and moisture]
  E --> F{Enough clear pixels?}
  F -- No --> G[Say: no clear view, last image date]
  F -- Yes --> H[Trend and weak-spot map]
  H --> I[App, chat and later the call agent]
```

- **Service:** `geospatial_service.py`, with `POST /api/geo/field-health`. It needs login and reads only the outline or point sent in the request, so no other farmer's data can be requested.
- **Light on the computer:** reads only a small window, not whole images. The full test in section 2, B and C took 34 seconds; results will be saved and checked once a day.
- **Data source:** Earth Search first, Microsoft Planetary Computer as backup. Earth Search values are already corrected and Planetary Computer values are not, so each needs its own handling. A test will protect this.
- **Every result shows** image date, clear percentage, number of pixels and source.
- **Privacy:** satellite services see the area requested, so we send a rounded area, never a name or phone number.

## 6. Steps and the proof needed to pass

| Step | Work | Must pass before moving on |
|---|---|---|
| 1. Honest base | Fix section 4 | Tests show no invented value when weather or location fails |
| 2. Field reader | Read one field and calculate its indices | Matches our section 2 values within 0.02; on 20 fields of 1 acre or more, correlation with Landsat of at least 0.85 |
| 3. Field health in the app | Trend, date and "no clear view" message | Correct with cloud, small field, no outline and internet failure. **PASSED 24 Dec 2026** |
| 4. Weak-spot and nearby comparison | Highlight areas to inspect | Visit at least 30 fields. At least 70% of flagged spots have a visible problem, and flagged spots do clearly better than random spots. **BUILT, NOT RELEASED** |
| 5. Radar for cloudy weeks | Test on fields with known planting dates | Correct stage in at least 80% of fields, or it is not released. **BUILT, NOT RELEASED** |
| 6. Chat and call agent | "What does the satellite show?" | Answers contain only values from step 3. **PASSED 24 Dec 2026** (chat; the call agent is not built) |
| 7. Disease risk from weather | Test published methods | Beats a simple seasonal guess on past outbreak records. **FAILED 24 Dec 2026** |

Steps 1 to 3 need no money and can start now. **Steps 4, 5 and 7 need real field visits or records.** No website or model can replace those.

### Step 2 result, 24 December 2026: passed

| Check | Needed | Result |
|---|---|---|
| Same values as section 2, 6 dates | Within 0.02 | Largest difference 0.013 |
| 20 cropland plots of 2 acres against Landsat, 160 image pairs | Correlation of at least 0.85 | 0.936 |
| Tekkali (8 plots, 70 pairs) | | 0.922 |
| Guntur (4 plots, 23 pairs) | | 0.928 |
| Nalgonda (4 plots, 16 pairs) | | 0.959 |
| Thanjavur (4 plots, 51 pairs) | | 0.958 |
| Backup source (Planetary Computer) against the main one, 15 dates | | Largest difference 0.012 |

- The 20 plots are squares placed on land mapped as cropland. They are **not** real farm outlines.
- Sentinel-2 again read about 0.05 lower than Landsat, as in Test C.
- It also returned readings in Punjab, Assam, Maharashtra, Gujarat, Kerala and Ladakh. Those were not compared with Landsat.
- The first check of a place takes about 20 to 40 seconds. Repeats on the same day are instant until the server restarts.
- The app rule for "rising" or "falling" was improved on 25 December 2026. See "Accuracy check" below.

### Step 3 result, 24 December 2026: passed

Checked on screen with a real test server:

| Case | What the farmer sees |
|---|---|
| Clear images | Trend, last image date, greenness, moisture, clear share, chart |
| Cloud over the whole period | "Clouds have hidden this place... check again in a few days" |
| No internet or satellite down | "Satellite images are not available right now" |
| Field under half an acre | "Too small or too narrow... needs at least half an acre" |
| Fewer than 3 corners | A 200 m area is read, and the screen says it is not the field |
| Last clear image over 30 days old | The age is shown as a warning |

- No invented value appeared in any case.
- All text is in English, Telugu, Hindi, Tamil and Kannada. Checked on a 375 px phone screen in Telugu, Tamil and English.
- Fixed while testing: the map covered the page after "Select Field Points"; a fast tap could leave the map elsewhere while the label still said the old place; the farm page saved the field only to the shared farmer list, so the chat could not see it.
- Still to do: check with real farmers' outlines and crops.

### Step 4, weak spots and nearby fields: BUILT, NOT RELEASED

In `geospatial_trials.py`. Not connected to any screen, chat answer or web address.

A repeat test on 20 cropland plots (no field visits, so this is **not** the plan's test):

| Measure | Result |
|---|---|
| Plots usable (green crop, 3 clear images) | 16 of 20 |
| Plots where any spot was flagged | 3 of 16 |
| Flagged squares still weak on a later image | 15 of 26 (58%) |
| Other squares weak on that later image | 16 of 748 (2.1%) |

So a flagged spot is about 27 times more likely to still be weak than any other square, and the rule keeps quiet on uniform fields. **This does not show a real problem is there.** Only field visits can, so it stays unreleased.

### Step 5, radar for cloudy weeks: BUILT, NOT RELEASED

Sentinel-1 radar through the Planetary Computer, free and no account.

| Measure | Result |
|---|---|
| Plots read | 20 of 20 |
| Radar readings per plot, Jun to Dec | 15 to 18 |
| Radar views in July to September | 6 to 8 per plot |
| Clear optical views in the same months | 1 to 9 per plot (as low as 1) |
| Planting date guessed by the radar rule | 18 of 20 |

Radar does see through cloud, as expected. **But no planting date was checked against a real one**, so the guess is unproven and the growth stage is not released. The plan's test needs fields with known planting dates.

### Step 6 result, 24 December 2026: passed

A satellite question is answered from the measured result only. The AI model never writes it, and is now told it has no satellite data.

- 93 tests: every number in every answer, in all 5 languages, for 4 trends, field and area, fresh and old, appears in the satellite result. Nothing else.
- Without login, or with no saved field, no image is read and the answer asks for the field.
- Checked on screen in English and Telugu: the chat gave the same date, greenness and acres as the farm page, labelled "Satellite data".

### Step 7, disease risk from weather: FAILED the test. Not released

Test rules were written **before** any weather was compared: `docs/STEP7_TEST_RULES.md`.

- Records: 480,000 paddy "Plant Protection" calls to the Kisan Call Centre, 2013 to 2025, in Odisha, Telangana, Andhra Pradesh and Tamil Nadu, with date and district. 24,000 of them name blast. These are **questions, not confirmed outbreaks**.
- Weather: NASA POWER hourly temperature and humidity, 416 district-years.
- Method tested: the 1965 rule, nights of 20 to 26 °C with humidity of 90% or more, counted over the 14 nights before each week.
- Compared against a seasonal guess (district rate plus time of year), each year left out in turn.

| Test | Weeks | Seasonal guess | With weather | Gain | Needed |
|---|---|---|---|---|---|
| Odisha only | 4,272 | 0.659 | 0.676 | +0.017 | +0.02 |
| All four states | 15,670 | 0.679 | 0.681 | +0.003 | +0.02 |

**Verdict: FAIL.** The weather rule adds almost nothing once season and district are known. The disease risk percentages stay removed from the app. Re-test needs real scouting records, not call topics.

### Accuracy check and improvement, 25 December 2026

One year of images, 1 January to 24 December 2026. Landsat, a separate satellite, is the reference. Rules were chosen on
the 14 trial outlines. The table shows 20 other places (Karnal, Raichur, Bardhaman, West Godavari, Nagpur), scored once.

| Measure | Before | Now |
|---|---|---|
| Greenness agrees with Landsat (correlation, about 640 pairs) | 0.942 | 0.950 |
| Readings more than 0.10 away from Landsat | 13.4% | 12.4% |
| "Rising" or "falling" is right (precision) | 80 to 85% | 82 to 85% |
| Large changes caught | 69 to 75% | 79 to 83% |
| Said the opposite of what happened | 7 to 10 of about 180 | 1 to 2 of about 230 |
| An answer was given | 85% | 83% |
| Weak patch still there on the next clear image | 79% of 75 | 79% of 80 |

The ranges come from three ways of choosing the comparison dates. Answers from the same field a week apart are related,
so the real uncertainty is larger than the counts suggest.

**What changed:** thin haze that the cloud mask misses is now left out. "Now" means images within 12 days of the latest one.
Up to three images on each side are used, and earlier ones must be 25 to 60 days older.

**What did not improve:** weak patches, and speed (22 to 29 seconds on the two fields timed). Saving the readings each day
(`FIELD_MONITORING_PLAN.md`, step 2) is the fix for speed.

**What this does not show:** these are cropland squares, not farmers' fields. It proves the change in greenness is real, not
that the crop has a problem. A lasting weak patch may be a tree, a path or a different crop. Only field visits can tell.

Repeat it with `scripts/geo_accuracy_fetch.py` (downloads) and `scripts/geo_accuracy.py` (scores).

## 7. Kaggle: trial and full training

| | `v4-trial` | `v4-train` |
|---|---|---|
| Purpose | Check the code works from start to finish | Produce the real models |
| Photos | A small sample | All selected photos |
| Rounds for each final model | 2 | Up to 30 for paddy, 16 for PlantVillage |
| Time | About 10 minutes on GPU | Up to 9 hours on TPU |
| Result on 24 December | **Passed** | Running |
| Use its models? | **No** | Only if the scores on never-seen photos are good |

## Sources

[FarmVibes.AI code](https://github.com/microsoft/farmvibes-ai) · [requirements](https://microsoft.github.io/farmvibes-ai/docfiles/markdown/QUICKSTART.html) · [workflow list](https://microsoft.github.io/farmvibes-ai/docfiles/markdown/WORKFLOW_LIST.html) · [India weather request](https://github.com/microsoft/farmvibes-ai/issues/236) · [Earth Search](https://earth-search.aws.element84.com/v1) · [Planetary Computer](https://planetarycomputer.microsoft.com/) · [SoilGrids](https://rest.isric.org/) · [Rice blast forecasting review](https://core.ac.uk/works/66879343)

## Step 8 — real fields: the gate is built, the data does not exist yet

Steps 4 and 5 were built but held back because neither had ever been checked against a real field
outline or a real planting date. Step 8 is getting that data. Two parts:

**Part 1, done — the app no longer invents what it was not told.**
The registration form carried `sowing_date = "2026-10-15"` as its default, so a farmer who gave no
date still got one stored, and `_compute_growth_stage` fell back to `days = 30` and reported
"Vegetative / Tillering" as though it knew. Both are gone: the date defaults to empty, an unknown
or impossible date gives `days_after_sowing = None` and the stage "Sowing date not given", and the
form says why the date matters. Translated in all five languages. 5 tests.

**Part 2, done — the check that will score steps 4 and 5 once real fields exist.**
`backend/scripts/geo_real_fields.py` reads the fields farmers actually saved, throws out the ones
that cannot settle anything, and scores what is left. Step 5 is scored the only way that counts:
the radar guess against the date the farmer gave. 9 tests cover the gate, including that it
accepts a good outline, so "0 usable" cannot be a broken gate.

**Part 3, NOT done and not mine to do — there is no real field data yet.** Run today:

```
saved fields: 26
usable for a real check: 0
  thrown out,  20: outline has 3 corners, needs 4
  thrown out,   4: outline has 0 corners, needs 4
  thrown out,   2: no sowing date
```

Of the 26 saved farmers, 19 carry the sowing date `2026-10-15` that the form filled in, 19 carry
the same acreage 3.2, and 22 say "Guntur": these are test entries, not farms. Twenty have exactly
three corners, which is three taps on a map rather than a traced outline.

**So steps 4 and 5 stay BUILT, NOT RELEASED.** The scoring is ready and will run the day someone
draws real outlines with at least four corners and types the real sowing date. No accuracy or
agreement figure is claimed for either step until then.
