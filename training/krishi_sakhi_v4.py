# %% [markdown]
# # Krishi Sakhi v4: paddy (10 classes) and other crops (38 classes)
# Keras 3 on the JAX engine, so the same notebook runs on a Kaggle **TPU** or **GPU**. TensorFlow is not needed.
#
# 1. Downloads only public datasets.
# 2. Removes duplicates and keeps look-alike / consecutive photos in the same split (no leakage).
# 3. Searches added dense layers {0, 1, 2} x learning rate {0.1, 0.01} on frozen features.
# 4. Compares full fine-tuning recipes (SGD 0.1, SGD 0.01, AdamW 1e-4), then trains the winner for longer.
# 5. Keeps the best epoch by validation score. Test sets are scored once, at the end.
# 6. Holds one whole source out of training (Dhan-Shomadhan for paddy, PlantDoc test for crops) as the real-world test.

# %%
import os, sys, subprocess
os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# Why cuda_async: with on-demand allocation, a device whose allocation stalls never joins the
# two-GPU collective, and the other device then waits for it forever with no timeout. That is
# how the v4 run hung for 9 hours at "== 2. fine-tuning recipe trial" -- the log showed
# "Acquire clique: devices=2:[0,1]; local_participants=2 ... Expected 2 threads to join the
# rendezvous, but not all of them arrived on time", 38 seconds after the stage began. The
# asynchronous allocator is the documented workaround for that stall.
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
# A single device needs no clique at all, so it cannot deadlock this way. Roughly twice as slow
# per epoch, and worth it for a rerun that must finish.
if os.environ.get("KS_ONE_GPU", "0") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

SMOKE = os.environ.get("KS_SMOKE", "0") == "1"       # tiny end-to-end trial
TASKS = os.environ.get("KS_TASKS", "paddy,plant").split(",")
OUT = os.environ.get("KS_OUT", "/kaggle/working")
LOCAL = os.environ.get("KS_LOCAL", "")                # only used for testing off Kaggle

def ensure(mod, pip_name=None):
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name or mod], check=True)

for m, p in [("optax", None), ("pyarrow", None), ("sklearn", "scikit-learn"), ("PIL", "pillow"), ("keras", None)]:
    ensure(m, p)

import glob, hashlib, io, json, math, re, time, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp, optax, keras
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, recall_score

T0 = time.time()
os.makedirs(OUT, exist_ok=True)
DEVICES = jax.devices()
MESH = Mesh(np.array(DEVICES), ("d",))
SHARD, REPL = NamedSharding(MESH, P("d")), NamedSharding(MESH, P())
print("keras", keras.__version__, "| jax", jax.__version__, "|", len(DEVICES), DEVICES[0].platform, DEVICES[0].device_kind, flush=True)
# A CPU-only machine cannot finish this and runs out of memory hours later. Stop now, not then.
if DEVICES[0].platform == "cpu" and os.environ.get("KS_ALLOW_CPU", "0") != "1":
    # RuntimeError, not SystemExit: a notebook runner can swallow SystemExit and carry on to the next cell.
    raise RuntimeError(
        "No accelerator. JAX sees only CPU, so this notebook would run for hours and then die of memory.\n"
        "In the Kaggle notebook: Settings -> Accelerator -> GPU T4 x2 (or P100), then Save & Run All.\n"
        "If the accelerator is already chosen, its weekly quota is used up: wait for the reset, or set KS_ALLOW_CPU=1 to run anyway."
    )

import faulthandler, socket
socket.setdefaulttimeout(120)                         # a dead download raises instead of waiting forever
STALL_MIN = float(os.environ.get("KS_STALL_MIN", "30"))
_STALL = open(f"{OUT}/stall_traceback.txt", "w")


def beat():
    """Progress was made. With none for STALL_MIN minutes, write where it hung and end the run.
    faulthandler uses a C thread, so it fires even when Python itself is blocked."""
    faulthandler.dump_traceback_later(STALL_MIN * 60, exit=True, file=_STALL)


def log(*a):
    beat()
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)

# batch = per_device x number of devices, so one machine never has to hold a batch meant for eight.
PER_DEVICE = {"paddy": int(os.environ.get("KS_PADDY_BATCH", "16")), "plant": int(os.environ.get("KS_PLANT_BATCH", "32"))}
CFG = {
    "paddy": dict(size=384, batch=PER_DEVICE["paddy"] * len(DEVICES), epochs=30, trial_epochs=4,
                  archs=["ConvNeXtTiny", "ConvNeXtBase"]),
    "plant": dict(size=288, batch=PER_DEVICE["plant"] * len(DEVICES), epochs=16, trial_epochs=2,
                  archs=["ConvNeXtTiny", "ConvNeXtBase"]),
}
# Kaggle stops a GPU notebook at 12 hours. These leave room for loading the photos and the final scoring.
DEADLINE = {"paddy": 3.2 * 60, "plant": 6.0 * 60}   # minutes after start; no new epochs after this
if os.environ.get("KS_DEADLINE_H"):                   # one task per notebook: it gets the whole budget
    DEADLINE = {t: float(os.environ["KS_DEADLINE_H"]) * 60 for t in DEADLINE}
SEED = 42
if SMOKE:
    for c in CFG.values():
        c.update(size=int(os.environ.get("KS_SIZE", "128")), batch=max(8, len(DEVICES) * 2), epochs=2, trial_epochs=1,
                 archs=os.environ.get("KS_ARCHS", "ConvNeXtTiny,ConvNeXtBase").split(","))
    PER_CLASS = int(os.environ.get("KS_PER_CLASS", "24"))
else:
    PER_CLASS = None
BLOCK = 2 if SMOKE else 10    # consecutive photos kept together

# %% [markdown]
# ## Public data

# %%
def kaggle_dataset(slug):
    """Folder of a public Kaggle dataset: the attached copy if present, otherwise download it."""
    if LOCAL:
        return os.path.join(LOCAL, slug.split("/")[1])
    owner, name = slug.split("/")
    for c in (f"/kaggle/input/{name}", f"/kaggle/input/datasets/{owner}/{name}"):
        if os.path.isdir(c):
            return c
    ensure("kagglehub")
    import kagglehub
    return kagglehub.dataset_download(slug)

def hf_parquet(repo, files):
    out = []
    for f in files:
        dst = os.path.join("/tmp", repo.replace("/", "_") + "_" + f.replace("/", "_"))
        if not os.path.exists(dst):
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{f}"
            for k in range(5):
                try:
                    urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst); break
                except Exception as e:
                    log("retry", f, e); time.sleep(5 * (k + 1))
            else:
                raise RuntimeError(f"could not download {url}")
        out.append(dst)
    return out

def hf_records(repo, files, label_map, source):
    import pyarrow.parquet as pq
    recs, n = [], 0
    for f in hf_parquet(repo, files):
        for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["image", "label"]):
            for im, lab in zip(b["image"].to_pylist(), b["label"].to_pylist()):
                n += 1
                if lab in label_map:
                    recs.append(dict(raw=im["bytes"], order=n, label=label_map[lab], source=source))
    return recs

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
def num_key(p):
    d = re.findall(r"\d+", os.path.basename(p))
    return (re.sub(r"\d+", "#", os.path.basename(p)), [int(x) for x in d])

def folder_records(root, name_map, source):
    """root/<class folder>/*.jpg -> records, numbered in natural file order."""
    recs = []
    for d in sorted(os.listdir(root)):
        key = re.sub(r"[_\s]+", " ", d).strip().lower()
        if key not in name_map:
            continue
        fs = sorted((os.path.join(root, d, f) for f in os.listdir(os.path.join(root, d)) if f.lower().endswith(IMG_EXT)), key=num_key)
        recs += [dict(path=f, order=i, label=name_map[key], source=source) for i, f in enumerate(fs)]
    return recs

def find_dir(root, child):
    """First folder under root that directly contains a folder called child."""
    for dp, dn, _ in os.walk(root):
        if child in dn:
            return dp
    raise FileNotFoundError(f"{child} not found under {root}")

PADDY = ["bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight", "blast", "brown_spot",
         "dead_heart", "downy_mildew", "hispa", "normal", "tungro"]

def load_paddy():
    pd_root = find_dir(kaggle_dataset("imbikramsaha/paddy-doctor"), "bacterial_leaf_blight")
    r = folder_records(pd_root, {c.replace("_", " "): c for c in PADDY}, "paddy_doctor")
    r += folder_records(find_dir(kaggle_dataset("nirmalsankalana/rice-leaf-disease-image"), "Bacterialblight"),
                        {"bacterialblight": "bacterial_leaf_blight", "blast": "blast", "brownspot": "brown_spot", "tungro": "tungro"}, "india")
    if not LOCAL:
        r += hf_records("Project-AgML/rice_leaf_bacterial_fungal", [f"raw/train-0000{i}-of-00002.parquet" for i in range(2)],
                        {0: "bacterial_leaf_blight", 1: "brown_spot", 2: "normal", 3: "blast", 6: "hispa"}, "bangladesh")
        r += hf_records("Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification", [f"data/train-0000{i}-of-00002.parquet" for i in range(2)],
                        {0: "brown_spot", 1: "brown_spot", 3: "blast", 4: "tungro", 5: "tungro"}, "dhan")
    return r, PADDY, {"dhan"}

PLANTDOC_MAP = {
    "apple scab leaf": "Apple___Apple_scab", "apple leaf": "Apple___healthy", "apple rust leaf": "Apple___Cedar_apple_rust",
    "bell pepper leaf": "Pepper,_bell___healthy", "bell pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy", "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_", "peach leaf": "Peach___healthy", "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight", "raspberry leaf": "Raspberry___healthy", "soyabean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew", "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight", "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato leaf": "Tomato___healthy", "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight", "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot"}

def load_plant():
    root = kaggle_dataset("abdallahalidev/plantvillage-dataset")
    color = next(os.path.join(dp, "color") for dp, dn, _ in os.walk(root) if "color" in dn)
    classes = sorted(d for d in os.listdir(color) if "___" in d)
    assert len(classes) == 38, len(classes)
    r = folder_records(color, {re.sub(r"[_\s]+", " ", c).strip().lower(): c for c in classes}, "plantvillage")
    pdoc = kaggle_dataset("nirmalsankalana/plantdoc-dataset")
    base = find_dir(pdoc, "test")
    for split, src in (("train", "plantdoc"), ("test", "plantdoc_test")):
        d = next(os.path.join(base, x) for x in os.listdir(base) if x.lower() == split)
        r += folder_records(d, PLANTDOC_MAP, src)
    return r, classes, {"plantdoc_test"}

# %% [markdown]
# ## Decode, remove duplicates, split without leakage

# %%
def decode(rec, size):
    raw = rec["raw"] if "raw" in rec else open(rec["path"], "rb").read()
    try:
        im = Image.open(io.BytesIO(raw))
        info = (im.format, im.mode, im.size)
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGB")
        g = np.asarray(im.convert("L").resize((9, 9), Image.BILINEAR), dtype=np.int16)
        bits = np.concatenate([(g[:8, 1:] > g[:8, :-1]).ravel(), (g[1:, :8] > g[:-1, :8]).ravel()])
        return np.asarray(im.resize((size, size), Image.BICUBIC)), hashlib.md5(raw).hexdigest(), np.packbits(bits).view(np.uint64), info
    except Exception:
        return None

def prepare(task):
    recs, classes, heldout = dict(paddy=load_paddy, plant=load_plant)[task]()
    if PER_CLASS:
        by = defaultdict(list)
        for r in recs:
            by[r["source"], r["label"]].append(r)
        recs = [r for v in by.values() for r in v[:PER_CLASS]]
    size = CFG[task]["size"]
    log(task, "records", len(recs), dict(Counter(r["source"] for r in recs)))
    X = np.empty((len(recs), size, size, 3), np.uint8)
    H = np.zeros((len(recs), 2), np.uint64); md5 = [None] * len(recs); infos = []
    def work(i):
        o = decode(recs[i], size); recs[i].pop("raw", None)
        if o is None:
            return
        X[i], md5[i], H[i] = o[0], o[1], o[2]; infos.append((recs[i]["source"],) + o[3][:2])
    with ThreadPoolExecutor(min(64, (os.cpu_count() or 4) * 2)) as ex:
        list(ex.map(work, range(len(recs))))
    log("formats", dict(Counter(infos)), "| unreadable", sum(m is None for m in md5))

    # exact duplicates: keep one (held-out copy wins); drop photos that carry two different labels
    groups = defaultdict(list)
    for i, m in enumerate(md5):
        if m:
            groups[m].append(i)
    keep, conflict = [], 0
    for ids in groups.values():
        if len({recs[i]["label"] for i in ids}) > 1:
            conflict += len(ids); continue
        keep.append(next((i for i in ids if recs[i]["source"] in heldout), ids[0]))
    log("after exact de-duplication", len(keep), "| dropped for conflicting labels", conflict)
    keep = np.array(sorted(keep))

    y = np.array([classes.index(recs[i]["label"]) for i in keep])
    src = np.array([recs[i]["source"] for i in keep]); order = np.array([recs[i]["order"] for i in keep]); h = H[keep]
    # groups = blocks of 10 consecutive photos, joined when photos of one class look nearly identical
    parent = np.arange(len(keep))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    first = {}
    for j in range(len(keep)):
        k = (src[j], y[j], order[j] // BLOCK)
        parent[find(j)] = find(first.setdefault(k, j))
    drop_near = np.zeros(len(keep), bool); is_held = np.isin(src, list(heldout))
    for c in range(len(classes)):
        ix = np.where(y == c)[0]
        for s in range(0, len(ix), 1024):
            a = ix[s:s + 1024]
            dist = np.bitwise_count(h[a][:, None, :] ^ h[ix][None, :, :]).sum(-1)
            for p, q in zip(*np.where(dist <= 4)):
                i, j = a[p], ix[q]
                if i < j:
                    if is_held[i] != is_held[j]:
                        drop_near[j if is_held[i] else i] = True      # never train on a near copy of a held-out photo
                    else:
                        parent[find(i)] = find(j)
    g = np.array([find(j) for j in range(len(keep))])
    log("near copies of held-out photos dropped", int(drop_near.sum()), "| largest group", Counter(g).most_common(1)[0][1])

    split = np.array(["train"] * len(keep), dtype=object); rng = np.random.default_rng(SEED)
    for s in sorted(set(src)):
        if s in heldout:
            split[src == s] = "heldout"; continue
        for c in range(len(classes)):
            m = np.where((src == s) & (y == c) & ~drop_near)[0]
            if len(m) < 8:
                continue
            gs = list(dict.fromkeys(g[m])); rng.shuffle(gs)
            size_of = Counter(g[m]); want = 0.15 * len(m); got = {"test": 0, "val": 0}
            for gr in gs:
                for part in ("test", "val"):
                    if got[part] < want and got[part] + size_of[gr] <= 1.6 * want + 1:
                        split[m[g[m] == gr]] = part; got[part] += size_of[gr]; break
    split[drop_near] = "drop"
    # a group can span sources: keep it out of training if any member is used for validation or test
    bad = set(g[np.isin(split, ["val", "test"])])
    fix = np.array([a in bad for a in g]) & (split == "train"); split[fix] = "drop"
    bad_t = set(g[split == "test"]); split[np.array([a in bad_t for a in g]) & (split == "val")] = "drop"
    # Move the photos we keep to the front, in place. X[keep] would briefly hold a second copy of
    # every photo (about 8 GB for paddy, 15 GB for the other crops) and that is what ran the machine out of memory.
    for new, old in enumerate(keep):
        if new != old:
            X[new] = X[old]
    X = X[:len(keep)]   # a view of the same memory, not a copy
    for s in sorted(set(src)):
        log(f"  {s:14s}", {k: int(((src == s) & (split == k)).sum()) for k in ("train", "val", "test", "heldout", "drop")})
    missing = [classes[c] for c in range(len(classes)) if not ((y == c) & (split == "train")).any()]
    assert not missing, missing
    return dict(X=X, y=y, src=src, split=split, classes=classes)

# %% [markdown]
# ## Image changes on the accelerator (zoom, flips, light, blur, erase, MixUp / CutMix)

# %%
def aug_one(key, x):
    s = x.shape[0]; k = jax.random.split(key, 16)
    area = jax.random.uniform(k[0], (), minval=0.30, maxval=1.10)
    ar = jnp.exp(jax.random.uniform(k[1], (), minval=-0.35, maxval=0.35))
    zh, zw = 1 / jnp.sqrt(area * ar), 1 / jnp.sqrt(area / ar)
    ty = jax.random.uniform(k[2]) * (s - s * zh); tx = jax.random.uniform(k[3]) * (s - s * zw)
    x = jax.image.scale_and_translate(x, x.shape, (0, 1), jnp.array([zh, zw]), jnp.array([ty, tx]), "linear", antialias=False)
    x = jnp.where(jax.random.bernoulli(k[4]), x[:, ::-1], x)
    x = jnp.where(jax.random.bernoulli(k[5], 0.3), x[::-1], x)
    x = jnp.where(jax.random.bernoulli(k[6], 0.3), jnp.swapaxes(x, 0, 1), x)
    x = jnp.clip(x / 255.0, 0, 1)
    x = x ** jnp.exp(jax.random.uniform(k[7], (), minval=-0.35, maxval=0.35))
    x = x * jax.random.uniform(k[8], (), minval=0.75, maxval=1.25) * jax.random.uniform(k[9], (3,), minval=0.9, maxval=1.1)
    m = x.mean(); x = (x - m) * jax.random.uniform(k[10], (), minval=0.75, maxval=1.25) + m
    gr = x.mean(-1, keepdims=True); x = gr + (x - gr) * jax.random.uniform(k[11], (), minval=0.6, maxval=1.4)
    sig = jax.random.uniform(k[12], (), minval=0.3, maxval=2.0); t = jnp.arange(-4, 5.0)
    w = jnp.exp(-t ** 2 / (2 * sig ** 2)); w = w / w.sum(); c = jnp.transpose(x, (2, 0, 1))[:, None]
    c = jax.lax.conv(c, w[None, None, :, None], (1, 1), "SAME"); c = jax.lax.conv(c, w[None, None, None, :], (1, 1), "SAME")
    x = jnp.where(jax.random.bernoulli(k[13], 0.25), jnp.transpose(c[:, 0], (1, 2, 0)), x)
    cy, cx = jax.random.uniform(k[14], (2,)) * s; r = jax.random.uniform(k[15], (), minval=0.0, maxval=0.14) * s
    yy, xx = jnp.mgrid[0:s, 0:s]
    x = jnp.where(((abs(yy - cy) < r) & (abs(xx - cx) < r))[..., None], 0.45, x)
    return jnp.clip(x, 0, 1) * 255.0

def augment(key, x, y1h, mix):
    k = jax.random.split(key, 6); n, s = x.shape[0], x.shape[1]
    x = jax.vmap(aug_one)(jax.random.split(k[0], n), x.astype(jnp.float32))
    x2, y2 = jnp.roll(x, 1, 0), jnp.roll(y1h, 1, 0)
    lam = jax.random.beta(k[1], 0.3, 0.3)
    lc = jax.random.uniform(k[2], minval=0.4, maxval=1.0); hs = jnp.sqrt(1 - lc) * s / 2
    cy, cx = jax.random.uniform(k[3], (2,), minval=0.25, maxval=0.75) * s
    yy, xx = jnp.mgrid[0:s, 0:s]; box = (abs(yy - cy) < hs) & (abs(xx - cx) < hs); lcut = 1 - box.mean()
    pick = jax.random.uniform(k[4])
    xm = jnp.where(pick < 0.5, lam * x + (1 - lam) * x2, jnp.where(box[None, ..., None], x2, x))
    lm = jnp.where(pick < 0.5, lam, lcut)
    on = mix & jax.random.bernoulli(k[5], 0.6)
    return jnp.where(on, xm, x), jnp.where(on, lm * y1h + (1 - lm) * y2, y1h)

# %% [markdown]
# ## Model, sampler, training loop

# %%
def head_layers(x, n_dense, n_cls):
    for i, u in enumerate([512, 256][:n_dense]):
        x = keras.layers.Dense(u, activation="gelu", name=f"head_dense{i}")(x)
        x = keras.layers.Dropout(0.3, name=f"head_drop{i}")(x)
    if n_dense == 0:
        x = keras.layers.Dropout(0.2, name="head_drop")(x)
    return keras.layers.Dense(n_cls, dtype="float32", name="head_out")(x)

def build(arch, size, n_dense, n_cls, weights="imagenet"):
    base = getattr(keras.applications, arch)(include_top=False, weights=weights, input_shape=(size, size, 3), pooling="avg")
    return base, keras.Model(base.input, head_layers(base.output, n_dense, n_cls))

def batches(n, bs):
    for i in range(0, n, bs):
        ix = np.arange(i, min(i + bs, n)); yield np.concatenate([ix, np.zeros(bs - len(ix), int)]), len(ix)

def make_predict(model):
    def f(tv, ntv, x):
        out, _ = model.stateless_call(tv, ntv, x.astype(jnp.float32), training=False); return out.astype(jnp.float32)
    return jax.jit(f)

def predict(pf, tv, ntv, X, ix, bs, tta=False):
    s = X.shape[1]; m = int(s * 0.08); outs = []
    def crop(x):
        return jax.image.resize(x[:, m:s - m, m:s - m].astype(jnp.float32), x.shape, "linear")
    views = [lambda x: x, lambda x: x[:, :, ::-1], crop, lambda x: crop(x)[:, :, ::-1]] if tta else [lambda x: x]
    for b, n in batches(len(ix), bs):
        x = jax.device_put(X[ix[b]], SHARD)
        outs.append(np.asarray(sum(pf(tv, ntv, v(x)) for v in views) / len(views))[:n]); beat()
    return np.concatenate(outs) if outs else np.zeros((0, 1))

def macro(y, q):
    return f1_score(y, q, average="macro", labels=sorted(set(y)), zero_division=0)

def source_score(y, q, src):
    """Average macro F1 over sources, so one big source cannot hide a weak one."""
    return float(np.mean([macro(y[src == s], q[src == s]) for s in sorted(set(src))]))

def sampler(D, ix, rng, n):
    """Softly balance classes, then sources inside each class."""
    y, src = D["y"][ix], D["src"][ix]; w = np.zeros(len(ix))
    for c in set(y):
        ss = set(src[y == c]); nc = (y == c).sum()
        for s in ss:
            m = (y == c) & (src == s); w[m] = nc ** 0.4 * m.sum() ** 0.5 / sum(((y == c) & (src == t)).sum() ** 0.5 for t in ss) / m.sum()
    return ix[rng.choice(len(ix), n, p=w / w.sum())]

def search_head(D, arch, cfg, tr, va):
    n_cls = len(D["classes"]); base = getattr(keras.applications, arch)(include_top=False, weights="imagenet", input_shape=(cfg["size"],) * 2 + (3,), pooling="avg")
    tv = jax.device_put([v.value for v in base.trainable_variables], REPL); ntv = jax.device_put([v.value for v in base.non_trainable_variables], REPL)
    pf = make_predict(base); F = predict(pf, tv, ntv, D["X"], np.concatenate([tr, va]), cfg["batch"]); Ft, Fv = F[:len(tr)], F[len(tr):]
    yt, yv = D["y"][tr], D["y"][va]; res = []
    for nd in (0, 1, 2):
        for lr in (0.1, 0.01):
            keras.utils.set_random_seed(SEED); inp = keras.Input((F.shape[1],)); m = keras.Model(inp, head_layers(inp, nd, n_cls))
            steps = max(1, len(tr) // 256) * (2 if SMOKE else 30); opt = optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(optax.cosine_decay_schedule(lr, steps), 0.9, nesterov=True))
            t, nt = [v.value for v in m.trainable_variables], [v.value for v in m.non_trainable_variables]; st = opt.init(t)
            @jax.jit
            def step(t, nt, st, x, y):
                def L(t):
                    o, n2 = m.stateless_call(t, nt, x, training=True); return optax.softmax_cross_entropy(o, optax.smooth_labels(jax.nn.one_hot(y, n_cls), 0.1)).mean(), n2
                g, n2 = jax.grad(L, has_aux=True)(t); u, st2 = opt.update(g, st, t); return optax.apply_updates(t, u), n2, st2
            rng = np.random.default_rng(SEED); loc = {a: i for i, a in enumerate(tr)}
            for s in range(steps):
                if s % 50 == 0: pool = np.array([loc[a] for a in sampler(D, tr, rng, 256 * 50)])
                b = pool[(s % 50) * 256:(s % 50 + 1) * 256]; t, nt, st = step(t, nt, st, Ft[b], yt[b])
            q = np.asarray(m.stateless_call(t, nt, Fv, training=False)[0]).argmax(1)
            res.append(dict(dense=nd, lr=lr, val_score=source_score(yv, q, D["src"][va]), val_acc=float((q == yv).mean()))); log("  head search", res[-1])
    keras.utils.clear_session(free_memory=True)
    return max(res, key=lambda r: r["val_score"]), res

def lr_scale(path, head_ids, v, decay):
    if id(v) in head_ids: return 1.0
    m = re.search(r"stage_(\d)", path) or re.search(r"downsampling_block_(\d)", path)
    return 0.1 * decay ** (3 - int(m.group(1))) if m else 0.1 * (decay ** 4 if "stem" in path else 1.0)

def fit(D, arch, cfg, tr, va, n_dense, recipe, epochs, tag):
    """recipe = ('sgd', 0.1) | ('sgd', 0.01) | ('adamw', 1e-3): head rate; the pretrained base learns at a tenth of it or less."""
    keras.utils.set_random_seed(SEED); n_cls, bs = len(D["classes"]), cfg["batch"]
    base, model = build(arch, cfg["size"], n_dense, n_cls); bids = {id(v) for v in base.trainable_variables}
    head_ids = {id(v) for v in model.trainable_variables if id(v) not in bids}
    scales = [lr_scale(v.path, head_ids, v, 0.7) for v in model.trainable_variables]
    steps = max(2, len(tr) // bs); total = steps * epochs; warm = max(1, min(steps * 2, total // 5)); kind, lr = recipe
    sched = optax.warmup_cosine_decay_schedule(lr * 0.02, lr, warm, total, lr * 0.01)
    decay_mask = [v.value.ndim > 1 for v in model.trainable_variables]
    core = optax.sgd(1.0, 0.9, nesterov=True) if kind == "sgd" else optax.adamw(1.0, weight_decay=0.05, mask=decay_mask)
    opt = optax.chain(optax.clip_by_global_norm(1.0), *([optax.add_decayed_weights(1e-4, decay_mask)] if kind == "sgd" else []), core)
    tv = jax.device_put([v.value for v in model.trainable_variables], REPL); ntv = jax.device_put([v.value for v in model.non_trainable_variables], REPL)
    st = jax.device_put(opt.init(tv), REPL); ema = jax.tree.map(jnp.copy, tv); ema_d = 0.998 if total > 1000 else 0.98
    @jax.jit
    def step(tv, ntv, st, ema, x, y, key, i, mix):
        def L(t):
            xa, ya = augment(key, x, jax.nn.one_hot(y, n_cls), mix); o, n2 = model.stateless_call(t, ntv, xa, training=True)
            return optax.softmax_cross_entropy(o.astype(jnp.float32), optax.smooth_labels(ya, 0.1)).mean(), n2
        (loss, n2), g = jax.value_and_grad(L, has_aux=True)(tv); u, st2 = opt.update(g, st, tv); r = sched(i)
        tv2 = [p + r * s * d for p, s, d in zip(tv, scales, u)]
        e = jax.tree.map(lambda a, b: a * ema_d + b * (1 - ema_d), ema, tv2); return tv2, n2, st2, e, loss
    pf = make_predict(model); rng = np.random.default_rng(SEED); key = jax.random.key(SEED); best = dict(score=-1); hist = []; wait = 0; i = 0
    for ep in range(epochs):
        order, ls, t = sampler(D, tr, rng, steps * bs), [], time.time(); mix = jnp.array(ep < epochs * 0.85)
        for s in range(steps):
            b = order[s * bs:(s + 1) * bs]; key, k = jax.random.split(key)
            tv, ntv, st, ema, loss = step(tv, ntv, st, ema, jax.device_put(D["X"][b], SHARD), jax.device_put(D["y"][b], SHARD), k, i, mix); i += 1; ls.append(loss)
            if s % 25 == 0: jax.block_until_ready(loss); beat()      # real progress, not just queued work
        loss = float(jnp.mean(jnp.stack(ls)))
        if not math.isfinite(loss): log(f"  {tag} diverged"); break
        q = predict(pf, ema, ntv, D["X"], va, bs).argmax(1); score = source_score(D["y"][va], q, D["src"][va]); acc = float((q == D["y"][va]).mean())
        hist.append(dict(epoch=ep + 1, loss=loss, val_score=score, val_acc=acc)); wait += 1
        if score > best["score"]: best = dict(score=score, acc=acc, epoch=ep + 1, tv=[np.asarray(a) for a in ema], ntv=[np.asarray(a) for a in ntv]); wait = 0
        log(f"  {tag} ep {ep+1}/{epochs} loss {loss:.3f} val_acc {acc:.4f} val_score {score:.4f} {'*' if wait == 0 else ''} ({time.time()-t:.0f}s)")
        if wait >= 8 or (time.time() - T0) / 60 > DEADLINE[CURRENT]: break
    return model, best, hist

# %% [markdown]
# ## Honest scoring

# %%
def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def fit_temperature(z, y):
    ts = np.linspace(0.3, 3, 55); return float(ts[np.argmin([-np.log(softmax(z / t)[np.arange(len(y)), y] + 1e-9).mean() for t in ts])])

def crop_mask(p, y, classes):
    """What the app does for other crops: the farmer has already picked the crop."""
    crop = np.array([c.split("___")[0] for c in classes]); m = crop[None] == crop[y][:, None]; p = p * m; return p / np.maximum(p.sum(1, keepdims=True), 1e-9)

def report(name, p, y, classes, thr):
    q, c = p.argmax(1), p.max(1); ok = q == y; a = c >= thr; top3 = (np.argsort(-p, 1)[:, :3] == y[:, None]).any(1)
    r = dict(n=int(len(y)), acc=float(ok.mean()), top3=float(top3.mean()), macro_f1=float(macro(y, q)), threshold=thr, answered=float(a.mean()),
             acc_when_answered=float(ok[a].mean()) if a.any() else None, recall={classes[k]: float((q[y == k] == k).mean()) for k in sorted(set(y))})
    log(f"  {name:34s} n={r['n']} acc={r['acc']:.4f} top3={r['top3']:.4f} macroF1={r['macro_f1']:.4f} | answers {r['answered']:.0%} of photos, right {r['acc_when_answered'] or 0:.1%}")
    return r

def int8_weights(tv):
    """Weights rounded to 8 bits, one scale per output channel (last axis in Keras). Biases stay float."""
    out = []
    for a in map(np.asarray, tv):
        if a.ndim > 1:
            ax = 2 if a.ndim == 4 and a.shape[3] == 1 else a.ndim - 1      # depthwise kernels keep channels on axis 2
            sc = np.maximum(np.abs(a).max(tuple(i for i in range(a.ndim) if i != ax), keepdims=True), 1e-8) / 127
            a = (np.round(a / sc) * sc).astype(a.dtype)
        out.append(a)
    return out

def run(task):
    global CURRENT
    CURRENT = task
    cfg = CFG[task]; D = prepare(task); sp, src, y = D["split"], D["src"], D["y"]; res = dict(task=task, classes=D["classes"], config=cfg, runs={})
    tr, va = np.where(sp == "train")[0], np.where(sp == "val")[0]; T = cfg["archs"][0]
    save = lambda: json.dump(res, open(f"{OUT}/{task}_report.json", "w"), indent=1)
    log("== 1. added dense layers x learning rate (frozen base)"); head, res["head_search"] = search_head(D, T, cfg, tr, va); save()
    log("== 2. fine-tuning recipe trial"); trials = []
    for rec in (("sgd", 0.1), ("sgd", 0.01), ("adamw", 1e-3)):
        _, b, _ = fit(D, T, cfg, tr, va, head["dense"], rec, cfg["trial_epochs"], f"trial {rec}"); trials.append(dict(recipe=rec, score=b["score"])); keras.utils.clear_session(free_memory=True)
    res["recipe_trial"] = trials; recipe = max(trials, key=lambda t: t["score"])["recipe"]; log("chosen: dense", head["dense"], recipe); save()
    if task == "paddy" and "bangladesh" in set(src):
        log("== 3. unseen-source check: train without Bangladesh photos, test on them"); a, b_ = tr[src[tr] != "bangladesh"], va[src[va] != "bangladesh"]
        m, b, _ = fit(D, T, cfg, a, b_, head["dense"], recipe, max(cfg["trial_epochs"], cfg["epochs"] // 2), "no-bangladesh"); ix = np.where((src == "bangladesh") & (sp != "drop"))[0]
        res["unseen_bangladesh"] = report("unseen Bangladesh", softmax(predict(make_predict(m), jax.device_put(b["tv"], REPL), jax.device_put(b["ntv"], REPL), D["X"], ix, cfg["batch"], True)), y[ix], D["classes"], 0.6); save(); keras.utils.clear_session(free_memory=True)
    log("== 4. full training"); win = None
    for arch in cfg["archs"]:
        if win and (time.time() - T0) / 60 > DEADLINE[task] * 0.8: log("no time left for", arch); break
        m, b, h = fit(D, arch, cfg, tr, va, head["dense"], recipe, cfg["epochs"], arch); res["runs"][arch] = dict(best_epoch=b["epoch"], val_score=b["score"], val_acc=b["acc"], history=h)
        exp = keras.Model(m.input, keras.layers.Softmax(dtype="float32", name="probs")(m.output))
        for v, a in zip(m.trainable_variables, b["tv"]): v.assign(a)
        for v, a in zip(m.non_trainable_variables, b["ntv"]): v.assign(a)
        exp.save(f"{OUT}/{task}_{arch}.keras"); tv, ntv = jax.device_put(b["tv"], REPL), jax.device_put(b["ntv"], REPL); pf = make_predict(m)
        zv = predict(pf, tv, ntv, D["X"], va, cfg["batch"], True); t = fit_temperature(zv, y[va]); pv = softmax(zv / t)
        if task == "plant": pv = crop_mask(pv, y[va], D["classes"])
        c, ok = pv.max(1), pv.argmax(1) == y[va]; thr = next((float(x) for x in np.arange(0.3, 0.99, 0.01) if (c >= x).any() and ok[c >= x].mean() >= 0.97), 0.98)
        ev = dict(temperature=t, threshold=thr); res["runs"][arch]["eval"] = ev
        for s in sorted(set(src)):
            for part in ("test", "heldout"):
                ix = np.where((src == s) & (sp == part))[0]
                if not len(ix): continue
                p = softmax(predict(pf, tv, ntv, D["X"], ix, cfg["batch"], True) / t); nm = f"{s} ({'NEVER TRAINED ON' if part == 'heldout' else 'test'})"
                ev[nm] = report(nm, p, y[ix], D["classes"], thr)
                if task == "plant": ev[nm + " crop known"] = report(nm + " crop known", crop_mask(p, y[ix], D["classes"]), y[ix], D["classes"], thr)
                if part == "heldout": ev[nm]["confusion"] = confusion_matrix(y[ix], p.argmax(1), labels=range(len(D["classes"]))).tolist()
        log("-- same model with 8-bit weights"); q8 = jax.device_put(int8_weights(b["tv"]), REPL); res["runs"][arch]["int8_weights"] = i8 = {}
        for s in sorted(set(src[sp == "heldout"])):
            ix = np.where((src == s) & (sp == "heldout"))[0]
            i8[s] = report(f"{s} (NEVER TRAINED ON) int8", softmax(predict(pf, q8, ntv, D["X"], ix, cfg["batch"], True) / t), y[ix], D["classes"], thr)
        save()
        if win is None or b["score"] > win[1]: win = (arch, b["score"])
        keras.utils.clear_session(free_memory=True)
    res["winner"] = win[0]; save(); log(task, "WINNER by validation:", win); return res

# %%
RESULTS = {t: run(t) for t in TASKS}
json.dump({t: r["classes"] for t, r in RESULTS.items()}, open(f"{OUT}/class_mapping_v4.json", "w"), indent=1)
log("finished", {t: r["winner"] for t, r in RESULTS.items()})
faulthandler.cancel_dump_traceback_later()
