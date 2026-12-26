# District rice yield from ICRISAT data

Source: `docs/source/ICRISAT District-Level Data .../main merge (droped _merge==2) (560 dist 1990-2015).xls`
— 12,803 district-years, 555 districts, 20 states, 1990–2015, 107 columns.
After dropping district-years where no rice was grown: **11,944 rows, 539 districts**.
Andhra Pradesh: 338 rows, 13 districts, full 1990–2015.

Scripts live in `training/yield/`. Training is meant for Kaggle (`kaggle_train.py`); nothing
needs to run on the laptop.

## The headline: we are not shipping a yield forecast

A district's own **3-year rolling mean beat every model tried.**

| Forecast next year's yield, walk-forward 2010–15 | RMSE | MAE | R² |
|---|---|---|---|
| baseline: last year's yield | 623 | 387 | 0.620 |
| **baseline: 3-year rolling mean** | **559** | **373** | **0.693** |
| model, predicting yield | 553 | 368 | 0.700 |
| model, predicting the anomaly | 559 | 373 | 0.694 |

On the stricter 2013–15 test the baseline wins outright (501 vs 514 RMSE). Adding weather to
the lag features moved RMSE by 3.4%. Annual and seasonal climate aggregates do not carry
one-year-ahead rice yield, and no amount of tuning changed that. MAE sits around 16% of a
typical harvest either way.

Why this is believable: Indian rice is largely irrigated, which buffers the rainfall signal,
and yield damage depends on *timing* — drought at flowering, flood at harvest — which annual
and seasonal totals cannot see.

## What does work: flagging a bad season

Given the weather a district **actually got that season**, can we tell the harvest came in
more than 10% below its own normal? Base rate 26.6% of district-years.

| Held out how | ROC AUC | Honest? |
|---|---|---|
| random K-fold | — | No. A district's 2004 trains and its 2005 tests. |
| district blocked, years shared | 0.803 | **No.** See below. |
| year blocked (leave-one-year-out) | 0.669 | Yes |
| walk-forward, past only | 0.626 | Yes — this is what deployment gets |

At a usable threshold, walk-forward: flagging the riskiest 20% of district-years finds 27.6%
truly bad against a 19.3% base rate — **1.43× better than chance**, catching 28.5% of all bad
years. Useful for prioritising where to look. Not useful for telling one farmer anything.

## The measurement trap, written down so we don't fall in it again

`GroupKFold` by district holds out *districts* but not *years*. A held-out district's 2002 is
predicted by a model that saw fifty other districts' 2002, so it can learn "2002 was a drought
year" and apply it. That is leakage wearing the costume of generalisation.

```
district blocked, years shared     AUC 0.803
year blocked (leave-one-year-out)  AUC 0.669
                                   ----------
blocking the year costs            0.134 AUC  =  44% of the signal above chance
```

Separately, `RICE PRODUCTION` correlates **0.99945** with the target, because yield *is*
production ÷ area. It and every other crop's yield and production are dropped in `prep_icrisat.py`.

## What would actually improve this

Not a bigger model — a stacked ensemble cannot manufacture signal that the features lack.
What would help, in order:

1. **Within-season daily weather** (IMD 0.25° gridded, via `imdlib`) — dry spells at flowering
   and rain at harvest, not annual totals. This is the single biggest gap.
2. **Season split.** ICRISAT gives one annual rice figure; kharif and rabi rice behave differently.
3. **Irrigation type**, not just irrigated area — canal vs tubewell changes drought exposure.
4. **Satellite NDVI mid-season**, which we already compute in `geospatial_service.py` and which
   sees the crop rather than inferring it from rainfall.

## Status

Nothing from this is wired into the app, and on these numbers Task A should not be.
No claim from this file has gone into the pitch deck.

## Confirmed on Kaggle, 26 December 2026

The whole evaluation was re-run on Kaggle from the raw `.xls`, on a machine with none of this
project's state, as kernel `nexora-rice-yield-honest-splits`. It reproduced the local finding:

```
11934 district-years, 538 districts, 1990-2015

TASK A  forecast next year's yield, walk-forward 2010-15
  baseline: 3-year rolling mean   RMSE 563   MAE 375   R2 0.689
  model                           RMSE 558   MAE 372   R2 0.694
  -> the baseline is not beaten. Do not ship a yield forecast from this data.

TASK B  flag a harvest >10% below the district's normal
  district blocked, years shared  AUC 0.809   <- INFLATED
  YEAR blocked                    AUC 0.673   <- honest
  walk-forward, past only         AUC 0.635   <- what deployment gets
      PR AUC 0.275 against a base rate of 0.193
      flag riskiest 20%: 30.9% truly bad (1.60x chance), catches 31.9% of bad years
```

Blocking the year costs **0.174 AUC**, which is **47% of the signal above chance**. Most of what
a district-blocked split appears to measure is the model learning which years were bad nationally.

### What shipped, and what did not

Neither task clears the bar for telling a farmer anything, so **no prediction is served to
farmers**. Task A does not beat "assume this year is like the last three". Task B, at 1.6x chance,
would send two farmers in three to a problem that is not there.

What shipped instead is `app/services/district_history.py`: the **measured record** of each of
491 districts from the same ICRISAT tables - average rice yield, how often the harvest came in
more than 10% below that district's own normal, and the worst year. That is a fact about the
past, and the agent exposes it as `district_rice_history` with an explicit instruction never to
read it as a forecast.

The trained Task B classifier (`rice_bad_season_flag.joblib`) stays on Kaggle as a record of the
evaluation. It is not loaded by the backend.
