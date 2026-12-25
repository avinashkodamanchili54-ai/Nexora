# Krishi Sakhi v4: accuracy report for other crops

Run `krishi-sakhi-v4-train` on Kaggle, finished 25 December 2026. Model: ConvNeXt-Tiny, 38 classes, 288 px.
Kept epoch 6 of 11 (time ran out before 16). **Paddy was not trained in this run.** ConvNeXt-Base was skipped: no time left.

| Photos | Number | Right | Right when the crop is known | Right answer in top 3 | Macro F1 |
|---|---|---|---|---|---|
| **Real photos, never trained on** | 247 | 69.2% | 77.7% | 91.5% | 0.683 |
| Real photos, same collection as training | 496 | 79.4% | 86.9% | 94.0% | 0.790 |
| Lab photos (single leaf, plain background) | 8326 | 99.7% | 99.7% | 100.0% | 0.996 |

Trust the first row most. The lab result says little about a farmer's photo.

**Confidence limit.** The run chose 0.30, using mostly lab photos. At that limit the model answers 98% of new real photos and is right on
70% of them. The limit must be set again on real photos before the app uses this model.

## Each class, weakest first

"Right" is the share of that class's photos the model named correctly. Most classes have 6 to 15 new photos, so one photo moves a result by 7 to 17 points.

| Class | New real photos | New, crop known | Same collection | Lab | Most common mistake on new photos |
|---|---|---|---|---|---|
| Tomato: healthy | 2 of 8 (25%) | 25% | 100% | 100% | Tomato: Leaf Mold (2) |
| Potato: Early blight | 4 of 14 (29%) | 29% | 50% | 100% | Potato: Late blight (9) |
| Tomato: Bacterial spot | 3 of 8 (38%) | 38% | 30% | 100% | Tomato: Septoria leaf spot (4) |
| Cherry (including sour): healthy | 4 of 10 (40%) | 100% | 60% | 99% | Peach: healthy (3) |
| Tomato: mosaic virus | 4 of 10 (40%) | 40% | 60% | 100% | Tomato: Yellow Leaf Curl Virus (3) |
| Potato: Late blight | 3 of 7 (43%) | 71% | 83% | 100% | Tomato: Late blight (2) |
| Tomato: Leaf Mold | 3 of 6 (50%) | 50% | 40% | 100% | Tomato: Late blight (2) |
| Tomato: Early blight | 5 of 9 (56%) | 56% | 47% | 97% | Tomato: Septoria leaf spot (2) |
| Tomato: Septoria leaf spot | 7 of 12 (58%) | 58% | 84% | 99% | Tomato: Early blight (3) |
| Corn: Northern Leaf Blight | 6 of 10 (60%) | 60% | 97% | 96% | Corn: Cercospora leaf spot Gray leaf spot (4) |
| Tomato: Late blight | 6 of 10 (60%) | 80% | 80% | 99% | Potato: Late blight (3) |
| Soybean: healthy | 5 of 8 (62%) | 100% | 80% | 100% | Raspberry: healthy (1) |
| Corn: Cercospora leaf spot Gray leaf spot | 2 of 3 (67%) | 67% | 64% | 98% | Corn: Northern Leaf Blight (1) |
| Apple: Apple scab | 7 of 10 (70%) | 80% | 50% | 100% | Apple: Cedar apple rust (2) |
| Blueberry: healthy | 8 of 11 (73%) | 100% | 95% | 100% | Apple: healthy (2) |
| Peach: healthy | 7 of 9 (78%) | 100% | 100% | 100% | Cherry (including sour): healthy (1) |
| Corn: Common rust | 8 of 10 (80%) | 80% | 80% | 100% | Corn: Northern Leaf Blight (2) |
| Squash: Powdery mildew | 5 of 6 (83%) | 100% | 96% | 100% | Grape: healthy (1) |
| Pepper, bell: healthy | 7 of 8 (88%) | 88% | 100% | 100% | Pepper, bell: Bacterial spot (1) |
| Apple: healthy | 8 of 9 (89%) | 100% | 95% | 100% | Tomato: Yellow Leaf Curl Virus (1) |
| Pepper, bell: Bacterial spot | 8 of 9 (89%) | 89% | 93% | 100% | Pepper, bell: healthy (1) |
| Apple: Cedar apple rust | 9 of 10 (90%) | 90% | 95% | 100% | Apple: healthy (1) |
| Grape: Black rot | 8 of 8 (100%) | 100% | 80% | 100% |  |
| Grape: healthy | 12 of 12 (100%) | 100% | 90% | 100% |  |
| Raspberry: healthy | 7 of 7 (100%) | 100% | 100% | 100% |  |
| Strawberry: healthy | 8 of 8 (100%) | 100% | 100% | 100% |  |
| Tomato: Yellow Leaf Curl Virus | 15 of 15 (100%) | 100% | 97% | 99% |  |
| Apple: Black rot | no photos | – | – | 100% |  |
| Cherry (including sour): Powdery mildew | no photos | – | – | 100% |  |
| Corn: healthy | no photos | – | – | 100% |  |
| Grape: Esca (Black Measles) | no photos | – | – | 100% |  |
| Grape: Leaf blight (Isariopsis Leaf Spot) | no photos | – | – | 100% |  |
| Orange: Haunglongbing (Citrus greening) | no photos | – | – | 100% |  |
| Peach: Bacterial spot | no photos | – | – | 100% |  |
| Potato: healthy | no photos | – | – | 100% |  |
| Strawberry: Leaf scorch | no photos | – | – | 100% |  |
| Tomato: Spider mites Two-spotted spider mite | no photos | – | – | 100% |  |
| Tomato: Target Spot | no photos | – | – | 99% |  |

**11 classes have no new real photos**, so their accuracy on farmers' photos is unknown.

Source: `backend/local_data/kaggle_v4/v4_train/plant_report.json`.

## Compared with the app's current model

The app now uses two MobileNetV2 models together (`plantvillage_model.keras` + `plantdoc_model.keras`). Neither model trained on these
photos. Both were run on the same 247, with the crop known, as in the app. 32 photos are of crops with only one class (blueberry,
raspberry, soybean, squash), where the app gives no diagnosis, so 215 are compared. The v4 rerun gave the training run's own scores exactly.

| 215 new real photos | App now | v4 |
|---|---|---|
| Right | 113 (53%) | **160 (74%)** |
| Right answer in top 3 | 184 (86%) | 206 (96%) |
| Healthy leaf called diseased | 31 of 64 | **7 of 64** |
| Diseased leaf called healthy | 3 of 151 | 2 of 151 |
| At confidence 0.70 (the app's limit): answered / right | 36% / 76% | 89% / 81% |
| At confidence 0.95: answered / right | 19% / 88% | 68% / 87% |

v4 alone was right on 62 photos, the app alone on 15 (exact McNemar test, p < 0.000001).

| Crop | App now | v4 | Photos |
|---|---|---|---|
| Tomato | 27 | **47** | 78 |
| Apple | 25 | 26 | 29 |
| Corn | 17 | 16 | 23 |
| Potato | **13** | 9 | 21 |
| Grape | 17 | 20 | 20 |
| Bell pepper | 9 | **15** | 17 |
| Cherry | 2 | **10** | 10 |
| Peach | 3 | **9** | 9 |
| Strawberry | 0 | **8** | 8 |

- Potato is the one crop where v4 looks worse, but 21 photos are too few to be sure (p = 0.29).
- Bug seen and fixed: on 4 cherry photos the older code said "model is not loaded" although it was loaded.

## In the app since 25 December 2026

- v4 answers for every crop other than paddy. Files: `models/krishi_sakhi_v4/`. The model file (113 MB) is over GitHub's limit and is
  not in git: copy it to each server, or the two older models are used.
- **Limit 0.95**, chosen on the 422 field photos of the "same collection" test part (70% answered, 94% right), then checked once on the
  215 new photos: 68% answered, 87% right.
  With potato left out, as the app does: 62% called sure, 92% of those right.
- **Potato is never called sure.** On new photos about 4 in 10 were right at almost any limit, so the farmer is sent to an expert.
- Crops with one class (blueberry, raspberry, soybean, squash, orange) are still refused.
