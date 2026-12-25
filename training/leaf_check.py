"""Leaf or not: how models/leaf_check/leaf_check.pt was made and tested, 25 December 2026.

ImageNet MobileNetV3-small features + one logistic layer. Train and test photos never overlap.
Leaves: PlantDoc (nirmalsankalana/plantdoc-dataset on Kaggle), Paddy Doctor, PlantVillage. Other things: COCO
validation photos, file 1 of 2 (detection-datasets/coco on Hugging Face). S is a folder holding pall/ (PlantDoc),
coco/val0.parquet and v4_out.json (the 247 test photo names).
"""
import io, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from PIL import Image
from torchvision import models
torch.set_num_threads(4)
R = "/Users/bokkadhanaraju/Documents/Nexora/Nexora/"; S = "/private/tmp/claude-501/s/970422840883/scratchpad/"
rng = random.Random(7)
net = models.mobilenet_v3_small(); net.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth"), weights_only=True)); net.eval()
M, D = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]


def load(x):
    im = Image.open(x if isinstance(x, str) else io.BytesIO(x)); im.draft("RGB", (448, 448))
    return torch.from_numpy(np.asarray(im.convert("RGB").resize((224, 224), Image.BILINEAR)).copy()).permute(2, 0, 1)


def feats(xs):
    out = []
    with ThreadPoolExecutor(6) as ex, torch.no_grad():
        for i in range(0, len(xs), 32):
            b = (torch.stack(list(ex.map(load, xs[i:i + 32]))) / 255. - M) / D
            out.append(net.avgpool(net.features(b)).flatten(1).numpy())
    return np.concatenate(out)


def files(root, n=None):
    fs = sorted(os.path.join(d, f) for d, _, ff in os.walk(root) for f in ff if f.lower().endswith((".jpg", ".jpeg", ".png")))
    rng.shuffle(fs); return fs[:n]


import pyarrow.parquet as pq
PLANT = {46, 47, 49, 50, 51, 58}          # fruit, vegetables and pot plants: neither clearly leaf nor not
train, test, bottles, close = [], [], [], []
k = 0
for b in pq.ParquetFile(S + "coco/val0.parquet").iter_batches(batch_size=32):
    for im, ob in zip(b["image"].to_pylist(), b["objects"].to_pylist()):
        cats = set(ob["category"])
        if cats & PLANT or not cats: continue
        k += 1
        if k % 2: train.append(im["bytes"])
        else:
            test.append(im["bytes"])
        # close-ups: one labelled thing filling the photo
        big = [(bb, c) for c, bb in zip(ob["category"], ob["bbox"]) if (bb[2] - bb[0]) > 90 and (bb[3] - bb[1]) > 90]
        if big:
            p = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
            for bb, c in rng.sample(big, min(2, len(big))):
                o = io.BytesIO(); p.crop(tuple(int(v) for v in bb)).save(o, "JPEG", quality=95)
                (train if k % 2 else close).append(o.getvalue())
        # a bottle cut out so it fills the photo, as when a farmer points the camera at one
        for c, bb in zip(ob["category"], ob["bbox"]):
            x0, y0, x1, y1 = bb
            if c == 39 and (x1 - x0) > 45 and (y1 - y0) > 100:
                p = Image.open(io.BytesIO(im["bytes"])).convert("RGB"); w, h = (x1 - x0) * .2, (y1 - y0) * .1
                o = io.BytesIO(); p.crop((int(max(0, x0 - w)), int(max(0, y0 - h)), int(min(p.width, x1 + w)), int(min(p.height, y1 + h)))).save(o, "JPEG", quality=95)
                (train if k % 2 else bottles).append(o.getvalue())
def made(n, seed):
    """Plain walls, cloth, stripes, tiles, speckle and pages of print, in many colours."""
    from PIL import ImageDraw, ImageFilter
    g, out = np.random.default_rng(seed), []
    for i in range(n):
        w, h = 480, 640; col, col2 = g.integers(10, 250, 3), g.integers(10, 250, 3); kind = i % 6
        a = np.tile(col.astype(float), (h, w, 1)); step = int(g.integers(3, 60))
        if kind == 1: a[(np.arange(h) // step) % 2 == 0] = col2
        if kind == 2: a[(np.arange(h) % step) < 2] = col2; a[:, (np.arange(w) % step) < 2] = col2
        if kind == 3: a += np.repeat(np.repeat(g.normal(0, 40, (h // 8, w // 8, 1)), 8, 0), 8, 1)
        if kind == 4: a = np.linspace(col, col2, h)[:, None].repeat(w, 1)
        a += g.normal(0, g.uniform(0, 25), (h, w, 1)); im = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
        if kind == 5:
            im = Image.new("RGB", (w, h), tuple(int(v) for v in g.integers(200, 255, 3))); d = ImageDraw.Draw(im)
            for y in range(20, h - 20, step // 2 + 12): d.text((20, y), "".join(chr(int(c)) for c in g.integers(65, 122, 60)), fill=(20, 20, 40))
        if g.random() < .3: im = im.filter(ImageFilter.GaussianBlur(2))
        o = io.BytesIO(); im.save(o, "JPEG", quality=90); out.append(o.getvalue())
    return out


train += made(400, 1)
leaf_train = files(S + "pall/train") + files(R + "processed/paddy_doctor/train", 1500) + files(R + "processed/plantvillage/train", 500)
sets = {"other-crop field leaves": [S + "pall/" + f for f in json.load(open(S + "v4_out.json"))], "paddy leaves": files(R + "processed/paddy_doctor/test", 500),
        "paddy web photos": files(R + "web_paddy_samples"), "lab leaves": files(R + "processed/plantvillage/test", 300)}
t = time.time()
P, N = feats(leaf_train), feats(train); print("train leaves", len(P), "objects", len(N), f"{time.time() - t:.0f}s", flush=True)
from sklearn.linear_model import LogisticRegression
X = np.concatenate([P, N]); mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit((X - mu) / sd, np.r_[np.ones(len(P)), np.zeros(len(N))])
w = clf.coef_[0] / sd; b = float(clf.intercept_[0] - (mu * w).sum())
sc = lambda F: 1 / (1 + np.exp(-(F @ w + b)))
np.savez(S + "leaf_head.npz", w=w.astype("float32"), b=np.float32(b))
E = {n: sc(feats(v)) for n, v in sets.items()}; E["objects"] = sc(feats(test)); E["close-ups"] = sc(feats(close)); E["bottles filling the photo"] = sc(feats(bottles)); E["plain and printed"] = sc(feats(made(150, 2)))
print("limit", *[f"{n} ({len(v)})" for n, v in E.items()], sep=" | ")
for th in (.05, .1, .2, .3, .5, .7, .9): print(th, *[f"{(v >= th).mean():.1%}" for v in E.values()], sep=" | ")
np.savez(S + "leaf_scores.npz", **{n.replace(" ", "_"): v for n, v in E.items()})
for i in np.argsort(-E["objects"])[:12]: open(S + f"coco/top_{E['objects'][i]:.2f}_{i}.jpg", "wb").write(test[i])
f = sets["other-crop field leaves"]
for i in np.argsort(E["other-crop field leaves"])[:8]: print(round(float(E["other-crop field leaves"][i]), 2), f[i].split("pall/")[1])
