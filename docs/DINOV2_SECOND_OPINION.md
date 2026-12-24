# DINOv2 as a second opinion, run beside the ConvNeXt training

Two notebooks now train on the same photos. They are not alternatives to pick between on faith;
they answer different questions, and only one of those questions matters to a farmer.

| | `kaggle_krishi_sakhi_v4.ipynb` | `kaggle_krishi_sakhi_dino.ipynb` |
|---|---|---|
| backbone | ConvNeXt Tiny / Base, **fine-tuned** | `facebook/dinov2-large`, **frozen** |
| trainable parameters | ~28M / ~88M (all of them) | ~2M (the head only) |
| what is kept per photo | the decoded image | 2048 float16 = 4 KB |
| time | hours | about an hour, most of it decoding JPEGs |
| expected to win on | each dataset's own test split | photos from a source never trained on |

## Why both, instead of swapping

The published evidence is lopsided, and in opposite directions depending on which number you read.

- On a dataset's own test split, fine-tuned CNNs reach 97-99% on Paddy Doctor and 99.7% on
  PlantVillage.
- On field photos from a *different* source, those same models fall to 11-32%, while still
  reporting about 80% confidence. Temperature scaling and OOD scoring were measured on that
  failure and gave limited help.
- A frozen DINOv2-L/14 reaches roughly 0.74-0.77 macro F1 on in-the-wild sets (PlantWild,
  PlantDoc) - far short of 90%, and far ahead of 0.11-0.32.

So the literature says ConvNeXt will produce the better slide and DINOv2 the better product. It
does not say that about *our* photos, our class list or our splits. Running both and comparing the
`NEVER TRAINED ON` rows - `dhan` for paddy, `plantdoc_test` for the other crops - is how that
becomes a fact instead of a quotation.

## Why this notebook cannot run out of memory

The run that failed did so because `prepare()` held every decoded photo in one array and then
briefly held a second copy of it. The frozen backbone removes the reason to hold them at all:
each photo is visited once, not thirty times.

| | ConvNeXt notebook | DINOv2 notebook |
|---|---|---|
| all decoded photos in RAM | 7.4 GB (paddy), 15.2 GB (plant) | never built |
| peak image memory | the whole array | one chunk: ~0.15 GB |
| kept for all paddy photos | 7.4 GB | 0.07 GB |
| kept for all other-crop photos | 15.2 GB | 0.23 GB |
| machine RAM | 33.7 GB | 33.7 GB |

Three passes, none of which keeps pixels:

1. **fingerprint** - decode each photo, take its MD5 and a 64-bit look-alike hash, discard the pixels
2. **split** - de-duplicate and divide into train/val/test/held-out from the hashes alone
3. **embed** - decode in chunks of `KS_CHUNK`, run the frozen backbone, keep only the vectors

`KS_CHUNK` is the only setting that changes memory use. After every stage the notebook prints its
resident memory and stops with a `MemoryError` naming the number if it ever passes
`KS_RAM_CEILING_GB` (20 GB by default) - so a wrong assumption surfaces in minutes with an
explanation, instead of as a kill after four hours.

Measured, not assumed (`scratchpad/dino/test_memory.py`, dinov2-small on CPU):

```
  photos        vectors  vector MB   extra peak RAM GB
      64      (64, 768)       0.09               0.135
     640     (640, 768)       0.94               0.009
```

Ten times the photos cost no additional peak memory. Peak RSS for the entire test: 0.64 GB.

## No drift between the two notebooks

`load_paddy`, `load_plant`, the class lists, `report`, `fit_temperature` and `crop_mask` are not
re-typed in the DINOv2 script. `scratchpad/dino/mkdino.py` lifts them out of
`training/krishi_sakhi_v4.py` by name when the notebook is built. If they ever diverged, the
comparison between the two runs would be meaningless, so there is only one copy.

The de-duplication and splitting rules are reproduced (they had to lose their dependence on the
image array), including the rule that matters most: a photo that is a near copy of a held-out
photo is dropped rather than trained on. `test_split_has_no_leak` builds a source whose photos are
exact copies of training photos and asserts that every copy resolved to the held-out side.

## What to look at when both finish

Not validation accuracy - that flatters whichever model fine-tuned hardest. These:

- `paddy_dino_report.json` → `runs.<head>.eval."dhan (NEVER TRAINED ON)"`
- `plant_dino_report.json` → `runs.<head>.eval."plantdoc_test (NEVER TRAINED ON)"`

against the same keys in `paddy_report.json` and `plant_report.json`, on three numbers: `acc`,
`answered`, and `acc_when_answered`. A model that answers less often but is right when it answers
is the better one to put in front of a farmer.

## The thing that would have undone either model

`backend/app/services/ml_service.py` used to pick a disease from the photo's SHA-256 and report
85-98% confidence for it whenever the weights failed to load. The app reported "0/2 Models"
throughout the last live test, so that was the path a farmer actually hit.

It now raises `ModelUnavailableError`, the endpoint answers 503, and the app says in the farmer's
own language that no diagnosis was guessed. Nine tests in
`backend/tests/test_no_invented_diagnosis.py` hold it there, including two that read the module's
own source so the fallback cannot return under another name.

One existing test, `test_multiframe_smart_scan_picks_best_frame`, had been passing *because* of
the invented diagnosis. It is about which frame the scanner picks, not about the classifier, so
it now stubs the classifier instead.
