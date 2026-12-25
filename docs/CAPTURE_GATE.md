# The capture gate: refusing photos the model cannot read

## Why it exists

`paddy_doctor_v3` scores **0.9686 accuracy on its own test split**. Measured against 30
photos gathered from the web, it scored **21/30 = 70%**, and some of its errors were
confident ones:

```
blast       -> downy_mildew          92.3%
brown_spot  -> blast                 93.0%
bacterial_leaf_blight -> normal       77.0%
```

A confident wrong answer is the worst outcome this app can produce. It costs a marginal
farmer a pesticide spray he cannot afford, against a disease he does not have.

## What we measured

Running all 30 photos and recording the properties of each, one split the set almost
perfectly:

| | photos the model got right | photos it got wrong |
|---|---|---|
| foliage ratio (median) | **0.86** | **0.09** |
| sharpness (median) | 1770 | 459 |
| model's own confidence | 0.96 | 0.50 |

Every photo the model got right was a close-up of a crop filling the frame. Every photo it
got wrong was something else: a specimen on white paper, a diagram, a web thumbnail, a
wide field shot, or an out-of-focus frame.

A second cut makes the same point:

| photo type | correct |
|---|---|
| 480x640, crop filling the frame | **20 / 20** |
| any other framing | **1 / 10** |

Part of that is because 480x640 is the native size of the Paddy Doctor dataset, so those
photos resemble what the model trained on. That is the honest reading: **the model is
reliable on its own kind of photo and unreliable off it.** The gate does not fix that. It
declines to pretend otherwise.

## The rule

Checked in `ImageQualityService.assess`, in this order, with the thresholds in
`app/config.py`:

| check | threshold | reason returned |
|---|---|---|
| shorter side | `MIN_IMAGE_SIDE_PX` = 160 px | `too_small` |
| sharpness | `MIN_IMAGE_SHARPNESS` = 150 | `blurry` |
| is it a crop leaf | `LEAF_LIMIT` = 0.5 | `not_leaf` |
| foliage ratio, **paddy only** | `MIN_FOLIAGE_RATIO` = 0.80 | `not_crop` |

A photo with a reason never reaches the model. `POST /api/predict` returns **422** with
`{"code": "IMAGE_NOT_DIAGNOSABLE", "reason": ...}`, and the frontend turns the reason into
a retake instruction in the farmer's own language (`scan.capture.*` in all five locales).

With multiple frames, the best *passing* frame is used, so a farmer who takes three shots
is not punished for the two that were blurry. Only if every frame fails is the scan refused.

## Result on the 30 photos

```
served  22, correct 21  = 95.5%     (was 70% over all 30)
blocked  8, of which the model would have been wrong on 8/8
false rejects: 0
```

The thresholds sit inside a real gap, not on a knife edge: the lowest foliage ratio among
accepted photos is 0.842 and the highest among rejected is 0.704, with the bound at 0.80.

## Is it a leaf? (added 25 December 2026)

The colour check counts green and brown, nothing more. A drawn green bottle on a wooden table passed and was given a rice
disease, and 99 of 215 real leaf photos of other crops were refused because of their background. `services/leaf_check.py`
looks at what is in the photo: MobileNetV3-small with one trained layer, 3.8 MB, `models/leaf_check/leaf_check.pt` (in git).
Made and tested by `training/leaf_check.py`. None of these photos were used to train it:

| Test photos | Accepted as a leaf |
|---|---|
| Other crops, field photos | 246 of 247 |
| Paddy leaves | 500 of 500 |
| Lab leaves | 300 of 300 |
| Everyday photos (COCO) | 6 of 1,125 |
| Close-ups of one object | 6 of 1,551 |
| Bottles filling the photo | 0 of 45 |
| Plain walls, patterns, printed pages (drawn by code) | 0 of 150 |

Whole check, on 215 field photos of other crops: 181 pass (83 before), and v4 is right on 138 of them (66 before). When the app
calls the result sure: 106 of 113 right. On the 30 paddy web photos: 21 pass, 20 right; one good photo is now refused that passed before.

If the file cannot be loaded, the colour check decides alone, for every crop, as before.
A leaf that is not a crop, such as a weed or a house plant, can still pass. So can a plant part such as a flower.

## What it does not do

- **It cannot catch a model error on a good photo.** One photo gets through and is still
  wrong: a genuine close-up of brown spot read as blast at 0.93 confidence. A capture gate
  filters photos, not models. Fixing that needs calibration and a confidence threshold.
- **The blur bound is unvalidated.** Every blurry photo in the sample was also off-target,
  so the foliage bound already caught it. 150 is a conservative safety net set about 3x
  below the least sharp photo the model got right (486), not a fitted value.
- **Thirty photos is a small sample.** Treat every number here as provisional and re-fit
  when more real field photos exist.
- **A fully necrotic leaf may be refused.** The foliage test counts warm, saturated leaf
  tones as well as green, which is why a brown blighted leaf still passes in the sample.
  A leaf photographed after it has gone completely grey or straw-coloured, filling the
  frame with no living tissue behind it, could still fall below 0.80.

## Reproducing

```bash
cd backend && ../.venv/bin/python -m pytest tests/test_capture_gate.py -q
```
