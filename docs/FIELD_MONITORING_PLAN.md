# Field monitoring and prediction: the plan

Written 25 December 2026. Nothing in this plan is built yet unless the table says so.

**Step 2 is built (25 December 2026), but has not passed yet:** its test needs 14 days in a row without a missed day.
`field_monitor.py` runs while the server is on, looks every hour for agreed fields not checked that day, and reads images only
when there is a new one. Tables: `db/009_field_checks.sql`. By hand: `scripts/monitor_fields.py`. Turn off: `DAILY_FIELD_CHECK=0`.
Weather is not saved yet.

**Goal:** every saved field is checked daily. The farmer hears about it only when something needs a look, and every
prediction is stored and later marked right or wrong.

**The rule that makes it reliable:** a prediction runs silently first. Farmers see it only after it passes its test on
real fields. If data is missing, the app says so.

## 1. What we already have

| Part | State | Where |
|---|---|---|
| Greenness and moisture of a field, trend, cloud handling | Working. 0.936 correlation with a second satellite | `geospatial_service.py` |
| Weak patches, planting date from radar | Built, not released: never checked in a real field | `geospatial_trials.py` |
| Weather now, forecast, spray days | Working | `weather_service.py` |
| Leaf photo diagnosis for paddy | 95.3% on 602 clean test photos. Farmers' own phones not tested | `ml_service.py` |
| Advice with sources, by state | Working | `knowledge_service.py` |
| Expert reviews a case and replies | Working, not tried on a real phone call | `case_store.py` |
| Disease risk from weather | **Failed its test** (gain 0.003, needed 0.02). Stays out | `STEP7_TEST_RULES.md` |

## 2. What is missing

1. Fields are one block inside the user's profile: one farm per user, no seasons.
2. Satellite and weather readings are not kept. They are read again each time.
3. Nothing runs daily. A field is checked only when someone opens the page.
4. No prediction is stored, so none can be marked right or wrong.
5. **No real field data.** Of 26 saved fields, 0 are usable. This is the biggest gap, and code cannot close it.

## 3. What it will predict

| Prediction | Method | Can it be released? |
|---|---|---|
| Field is rising, steady or falling | Satellite. Right 82 to 85% of the time, catches 79 to 83% of large changes | Yes, now |
| Heat, wind and rain in the next 5 days | Weather forecast, shown as a chance | Heat yes. Rain only with its measured hit rate |
| Crop stage | Sowing date and crop. Later, accumulated heat | After day ranges per crop are taken from the state guides and checked by an expert |
| Field is behind normal | Compared with its own past years and nearby fields at the same stage | After the field test |
| Weak patch to inspect | Existing patch code | After the field test |
| Water may be short | Daily water balance: crop water use, less rain and irrigation | After the field test. It says "check the soil", never litres |
| Pest or disease risk | Model trained on our own confirmed field checks | Only after enough confirmed cases, section 6 |
| Disease name from satellite, yield in kg, fertiliser dose | None | No |

### Rain forecast, measured today

1 June to 31 October 2026, forecast made one day ahead, days with 10 mm or more, against NASA POWER:

| Place | Rainy days caught | Rain warnings that were right | Highest temperature off by |
|---|---|---|---|
| Guntur | 2 of 11 | 2 of 16 | 1.3 °C |
| Karnal | 15 of 27 | 15 of 19 | 2.2 °C |
| Bardhaman | 30 of 55 | 30 of 49 | 1.0 °C |
| Nagpur | 19 of 25 | 19 of 39 | 1.6 °C |

NASA POWER covers a wide area and is not a rain gauge, so part of the error may be its own. Still, today's app must not
be trusted for "it will rain tomorrow". Step 3 compares other forecast models against rain gauge records.
Run it again with `scripts/forecast_check.py`.

## 4. How it works

```mermaid
flowchart LR
  A[Field, crop, sowing date] --> B[Daily job]
  S[Satellite] --> B
  W[Weather] --> B
  B --> R[(Saved readings)]
  R --> P[Predictions, stored before the outcome]
  P --> G{Passed its test?}
  G -- No --> Q[Silent log]
  G -- Yes --> F[One message: what, how sure, what to check]
  F --> O[Farmer photo or answer, expert check]
  O --> T[(Confirmed outcomes)]
  T --> X[Score and improve]
  Q --> X
  X --> P
```

The AI chat may explain a stored result. It never makes the prediction or changes a number.

### New tables, in `backend/local_data/fields.db`

Same pattern as `cases.db`: a local file now, Postgres later through one setting.

| Table | Holds |
|---|---|
| `fields` | Owner, outline, state, irrigated or not, consent |
| `seasons` | Field, crop, variety, sowing date, harvest date |
| `readings` | Field, date, source, greenness, moisture, clear share, pixels |
| `weather_days` | Rounded place, date, measured values, and each forecast with the day it was made |
| `predictions` | Field, type, rule version, made on, for which dates, chance, inputs used, released or silent |
| `observations` | Field, date, who saw it, what they found, photo, confirmed by an expert or not |
| `alerts` | Prediction, sent when, opened, farmer's answer |

## 5. Steps, in order

| Step | Build | Passes when |
|---|---|---|
| 1. Field records | `field_store.py`, several fields per user, seasons, add and edit screens | A user can see only their own fields. A field without 4 corners or a sowing date is marked "not enough for predictions" |
| 2. Daily job | `scripts/monitor_fields.py`: one field at a time, only new images, never loads the photo or language models | Running it twice adds nothing twice. One failing field does not stop the rest. 14 days in a row without a missed day |
| 3. Prediction log and weather score | `predictions` table, scoring script, 3 forecast models compared with rain gauges | Every prediction is stored before its outcome and scored by itself. The best rain source is chosen by result |
| 4. Field page and check-in | Timeline, last image date, "what to check", and a 10-second answer: fine, dry, yellow, pest, other, with photo | Works in 5 languages on a small phone, and with no image or no internet |
| 5. Field pilot | 30 or more real fields, one crop, one area of Andhra Pradesh | Visits done as in section 6 |
| 6. Release, one by one | Turn on each prediction that passed | Section 6 limits met |
| 7. Pest and disease model | Train on Kaggle with our own confirmed cases | Beats the seasonal guess on fields and seasons it has not seen |
| 8. Wider use | Always-on server, backups, a warning when the daily job stops, then more crops and states | Each new crop or state passes its own test |

Steps 1 to 4 need no money and no new model.

## 6. The tests

Limits are written now, before any result is seen. They must not be changed afterwards.

**Pilot fields:** at least 30, and enough visits to check **100 warnings**. With 30 warnings, a score of 70% could really
be 52 to 83%. With 100 it is 60 to 78%. Each field is half an acre or more, traced by walking the edge, with the real sowing date. Visit every
two weeks. At each visit check the flagged spot **and one random spot**, without telling the visitor which is which. The visitor also
records every problem seen in the field, warned or not, so that missed problems are counted.

| Prediction | Released only if |
|---|---|
| Weak patch, field behind normal | At least 70% of flagged spots have a visible problem, clearly more than the random spots, and at least 60% of the problems found were flagged |
| Water may be short | Soil is dry at 70% or more of warnings, over at least 100 warnings |
| Planting date from radar | Within 10 days on 80% of fields |
| Rain | On days we say "70% chance", it rains on 60 to 80% of them |
| Pest or disease | AUC at least 0.02 above the seasonal guess, with the 95% range above zero, on unseen fields and seasons |

**Pest and disease needs patience.** As a starting target: 100 confirmed cases of one problem, plus visits where it was
absent, over 2 seasons. This number is our judgement. Farmer calls cannot replace this: that was tried and failed.

**After release:** scores are recalculated weekly. If one falls below its limit, that prediction goes silent by itself.

**Too many alerts lose trust:** at most one message per field per week, except for severe weather.

## 7. Who does what

| You | Claude |
|---|---|
| Choose the first crop and area | Steps 1 to 4, with tests |
| Find 30 farmers who agree, with written consent | Consent text and visit form |
| Find a person to visit, and an agriculture expert (KVK or ANGRAU) to confirm | Visit list with hidden flagged and random spots |
| Restore Supabase and change its password, before other farmers use it | Move the tables, test the sign-in |
| Decide on the always-on server | Set it up and test it |

## 8. Main risks

| Risk | What we do |
|---|---|
| Monsoon cloud hides a field for up to 57 days | Show the image date. Use radar only after it passes |
| Fields under half an acre | Say "too small for satellite". Use photos, weather and check-ins |
| Wrong sowing date | Ask again when the satellite does not match it |
| Few farmers answer | One tap, and by phone call later |
| 8 GB Mac | One field at a time. Training on Kaggle |
| A Mac that sleeps misses the daily job | The job catches up on missed days. Move to a server in step 8 |
| Field location is private | Consent, own fields only, rounded place sent to weather services, delete on request |
