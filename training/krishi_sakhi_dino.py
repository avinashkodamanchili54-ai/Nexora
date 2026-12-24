# %% [markdown]
# # Krishi Sakhi - DINOv2 frozen backbone
#
# A second opinion on the same photos the ConvNeXt notebook trains on, built to be compared
# with it rather than to replace it.
#
# The difference that matters: **the backbone is frozen**. Every photo passes through
# `facebook/dinov2-large` exactly once; only the 2048 numbers that come out are kept. Nothing
# backpropagates through the 304M parameters, so the heads train on a matrix of vectors in
# seconds instead of on images for hours.
#
# Published reason to try it: on photos from a source the model never trained on, a frozen
# DINOv2-L/14 reaches about 0.74-0.77 macro F1, while fine-tuned CNNs trained on PlantVillage
# fall to 0.11-0.32 on PlantDoc. Fine-tuning wins on the dataset's own test split and loses in
# a field. The two notebooks together are what tells us which happens on our data.
#
# ## Why this one cannot run out of memory
#
# The ConvNeXt notebook holds every decoded photo in one array (7.4 GB for paddy, ~15 GB for
# the other crops) because training revisits each photo thirty times. This one visits each photo
# once, so it never builds that array:
#
# | | ConvNeXt notebook | this notebook |
# |---|---|---|
# | all photos decoded in RAM | 7.4 / 15.2 GB | never |
# | peak image RAM | same | one chunk: ~0.1 GB |
# | what is kept per photo | 384x384x3 bytes | 2048 float16 = 4 KB |
# | kept for all paddy photos | 7.4 GB | 0.07 GB |
#
# Three passes, none of which keeps pixels:
# 1. **fingerprint** - decode, take the MD5 and a 64-bit look-alike hash, throw the pixels away
# 2. **split** - de-duplicate and divide into train/val/test/held-out from hashes alone
# 3. **embed** - decode in chunks, run the frozen backbone, keep only the vectors
#
# There is a RAM ceiling checked after every stage, so if this is ever wrong it stops with a
# number rather than being killed hours later.

# %%
import os, sys, subprocess

SMOKE = os.environ.get("KS_SMOKE", "0") == "1"        # tiny end-to-end trial
TASKS = os.environ.get("KS_TASKS", "paddy,plant").split(",")
OUT = os.environ.get("KS_OUT", "/kaggle/working")
LOCAL = os.environ.get("KS_LOCAL", "")                 # only used for testing off Kaggle
BACKBONE = os.environ.get("KS_BACKBONE", "facebook/dinov2-large")
SIZE = int(os.environ.get("KS_SIZE", "224"))           # DINOv2 patch 14 -> 224 gives 16x16 patches
CHUNK = int(os.environ.get("KS_CHUNK", "256"))         # photos decoded at once; the memory dial
GPU_BATCH = int(os.environ.get("KS_GPU_BATCH", "32"))  # photos through the backbone at once
RAM_CEILING_GB = float(os.environ.get("KS_RAM_CEILING_GB", "20"))


def ensure(mod, pip_name=None):
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name or mod], check=True)


for m, p in [("torch", None), ("transformers", None), ("pyarrow", None), ("sklearn", "scikit-learn"), ("PIL", "pillow")]:
    ensure(m, p)

import gc, glob, hashlib, io, json, math, re, time, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

T0 = time.time()
os.makedirs(OUT, exist_ok=True)
SEED = 42
torch.manual_seed(SEED)


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


def rss_gb():
    """Resident memory of this process, in GB. Used to prove the ceiling holds, not to guess at it."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = peak / (1024 ** 3) if sys.platform == "darwin" else peak / (1024 ** 2)
    except Exception:
        peak = float("nan")
    try:
        with open("/proc/self/statm") as f:
            now = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
    except Exception:
        now = float("nan")
    return now, peak


def checkpoint(where):
    now, peak = rss_gb()
    log(f"RAM after {where}: {now:.2f} GB now, {peak:.2f} GB peak")
    if now != now:
        now = peak          # no /proc (not Linux): fall back to the peak, which can only fire early
    if now == now and now > RAM_CEILING_GB:
        # Stop here with a number. Being killed by the scheduler tells us nothing.
        raise MemoryError(
            f"RAM at {now:.2f} GB after {where}, above the {RAM_CEILING_GB} GB ceiling this notebook "
            f"is designed to stay under. Lower KS_CHUNK (now {CHUNK}) and run again; the chunk size is "
            f"the only thing here that scales with memory."
        )


DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":
    log("torch", torch.__version__, "|", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0),
        f"| {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB each")
else:
    log("torch", torch.__version__, "| no GPU")
# Embedding 75,000 photos through a 304M-parameter backbone on CPU takes many hours. Stop now, not then.
if DEV == "cpu" and os.environ.get("KS_ALLOW_CPU", "0") != "1":
    # RuntimeError, not SystemExit: a notebook runner can swallow SystemExit and carry on.
    raise RuntimeError(
        "No accelerator. torch sees no GPU, so the embedding pass would run for hours.\n"
        "In the Kaggle notebook: Settings -> Accelerator -> GPU T4 x2 (or P100), then Save & Run All.\n"
        "If the accelerator is already chosen, its weekly quota is used up: wait for the reset, "
        "or set KS_ALLOW_CPU=1 to run anyway."
    )

if SMOKE:
    PER_CLASS = int(os.environ.get("KS_PER_CLASS", "24"))
else:
    PER_CLASS = None
BLOCK = 2 if SMOKE else 10    # consecutive photos kept together
HEADS = os.environ.get("KS_HEADS", "linear,mlp").split(",")
HEAD_EPOCHS = int(os.environ.get("KS_HEAD_EPOCHS", "40" if not SMOKE else "8"))

# %% [markdown]
# ## Public data, identical to the ConvNeXt notebook
#
# These functions are not re-written here. They are lifted straight out of `krishi_sakhi_v4.py`
# when this notebook is built, so the two runs see the same photos, the same class names and the
# same source labels. If they ever drifted apart the comparison would be worthless.

# %% SHARED FROM krishi_sakhi_v4.py: ensure, kaggle_dataset, hf_parquet, hf_records, num_key, folder_records, find_dir, load_paddy, load_plant, macro, source_score, softmax, fit_temperature, crop_mask, report, PADDY, PLANTDOC_MAP, IMG_EXT

# %% [markdown]
# ## Pass 1 - fingerprint every photo, keep no pixels
#
# `decode` in the other notebook returns the resized photo as well. This one returns only the
# two hashes, so a photo's pixels live for as long as one function call.

# %%
def fingerprint(rec):
    """MD5 of the file and a 64-bit look-alike hash. The decoded photo is discarded on return."""
    raw = rec["raw"] if "raw" in rec else open(rec["path"], "rb").read()
    try:
        im = Image.open(io.BytesIO(raw))
        im.draft("RGB", (64, 64))
        g = np.asarray(im.convert("L").resize((9, 9), Image.BILINEAR), dtype=np.int16)
        bits = np.concatenate([(g[:8, 1:] > g[:8, :-1]).ravel(), (g[1:, :8] > g[:-1, :8]).ravel()])
        return hashlib.md5(raw).hexdigest(), np.packbits(bits).view(np.uint64)
    except Exception:
        return None


def load_pixels(rec, size):
    """Decode one photo to size x size. Called only inside an embedding chunk."""
    raw = rec["raw"] if "raw" in rec else open(rec["path"], "rb").read()
    try:
        im = Image.open(io.BytesIO(raw))
        im.draft("RGB", (size * 2, size * 2))
        return np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))
    except Exception:
        return None


# %% [markdown]
# ## Pass 2 - de-duplicate and split, from hashes alone
#
# Same rules as the ConvNeXt notebook, and for the same reason: a photo that is a near copy of a
# held-out photo must never be trained on, or the held-out score is a lie. Blocks of consecutive
# photos stay together, because consecutive files are usually the same leaf from another angle.

# %%
def plan_split(task):
    """Decide each photo's class, source and split without ever holding more than one photo."""
    recs, classes, heldout = dict(paddy=load_paddy, plant=load_plant)[task]()
    if PER_CLASS:
        by = defaultdict(list)
        for r in recs:
            by[r["source"], r["label"]].append(r)
        recs = [r for v in by.values() for r in v[:PER_CLASS]]
    log(task, "records", len(recs), dict(Counter(r["source"] for r in recs)))

    H = np.zeros((len(recs), 2), np.uint64)
    md5 = [None] * len(recs)

    def work(i):
        o = fingerprint(recs[i])
        if o is not None:
            md5[i], H[i] = o

    with ThreadPoolExecutor(min(64, (os.cpu_count() or 4) * 2)) as ex:
        list(ex.map(work, range(len(recs))))
    log("unreadable", sum(m is None for m in md5))
    checkpoint("fingerprinting")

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
    src = np.array([recs[i]["source"] for i in keep])
    order = np.array([recs[i]["order"] for i in keep])
    h = H[keep]
    parent = np.arange(len(keep))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    first = {}
    for j in range(len(keep)):
        k = (src[j], y[j], order[j] // BLOCK)
        parent[find(j)] = find(first.setdefault(k, j))
    drop_near = np.zeros(len(keep), bool)
    is_held = np.isin(src, list(heldout))
    for c in range(len(classes)):
        ix = np.where(y == c)[0]
        for s in range(0, len(ix), 1024):
            a = ix[s:s + 1024]
            dist = np.bitwise_count(h[a][:, None, :] ^ h[ix][None, :, :]).sum(-1)
            for p, q in zip(*np.where(dist <= 4)):
                i, j = a[p], ix[q]
                if i < j:
                    if is_held[i] != is_held[j]:
                        drop_near[j if is_held[i] else i] = True   # never train on a near copy of a held-out photo
                    else:
                        parent[find(i)] = find(j)
    g = np.array([find(j) for j in range(len(keep))])
    log("near copies of held-out photos dropped", int(drop_near.sum()),
        "| largest group", Counter(g).most_common(1)[0][1])

    split = np.array(["train"] * len(keep), dtype=object)
    rng = np.random.default_rng(SEED)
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
    bad = set(g[np.isin(split, ["val", "test"])])
    fix = np.array([a in bad for a in g]) & (split == "train"); split[fix] = "drop"
    bad_t = set(g[split == "test"]); split[np.array([a in bad_t for a in g]) & (split == "val")] = "drop"
    for s in sorted(set(src)):
        log(f"  {s:14s}", {k: int(((src == s) & (split == k)).sum()) for k in ("train", "val", "test", "heldout", "drop")})
    missing = [classes[c] for c in range(len(classes)) if not ((y == c) & (split == "train")).any()]
    assert not missing, missing
    kept_recs = [recs[i] for i in keep]
    del recs, H, md5, groups
    gc.collect()
    return dict(recs=kept_recs, y=y, src=src, split=split, classes=classes, heldout=heldout)

# %% [markdown]
# ## Pass 3 - the frozen backbone
#
# Each photo goes through `facebook/dinov2-large` once, under `no_grad` and in float16, and what
# comes back is the CLS token next to the mean of the patch tokens - 2048 numbers. Concatenating
# the two is what the published study calls a hybrid head, and it beat either one alone.
#
# Chunks are decoded on the CPU threads while the GPU works on the previous one, and each chunk's
# pixels are released before the next is read. `KS_CHUNK` is the only dial that changes memory.

# %%
def load_backbone():
    from transformers import AutoModel
    m = AutoModel.from_pretrained(BACKBONE, torch_dtype=torch.float16 if DEV == "cuda" else torch.float32)
    m.eval().to(DEV)
    for p in m.parameters():
        p.requires_grad_(False)          # frozen: stated once, here, and never undone
    n = sum(p.numel() for p in m.parameters())
    log("backbone", BACKBONE, f"{n / 1e6:.0f}M parameters, frozen,",
        f"{n * (2 if DEV == 'cuda' else 4) / 1024 ** 3:.2f} GB of weights")
    return m, m.config.hidden_size


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def embed(recs, model, dim):
    """One float16 vector per photo. Peak image memory is one chunk, whatever len(recs) is."""
    E = np.zeros((len(recs), dim * 2), np.float16)
    bad = []
    with ThreadPoolExecutor(min(32, (os.cpu_count() or 4) * 2)) as ex:
        for start in range(0, len(recs), CHUNK):
            part = recs[start:start + CHUNK]
            pix = list(ex.map(lambda r: load_pixels(r, SIZE), part))
            ok = [i for i, p in enumerate(pix) if p is not None]
            bad += [start + i for i, p in enumerate(pix) if p is None]
            for b in range(0, len(ok), GPU_BATCH):
                sel = ok[b:b + GPU_BATCH]
                x = np.stack([pix[i] for i in sel]).astype(np.float32) / 255.0
                x = (x - MEAN) / STD
                t = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(DEV)
                if DEV == "cuda":
                    t = t.half()
                with torch.no_grad():
                    o = model(pixel_values=t).last_hidden_state
                    v = torch.cat([o[:, 0], o[:, 1:].mean(1)], dim=1)
                E[[start + i for i in sel]] = v.float().cpu().numpy().astype(np.float16)
                del t, o, v
            for r in part:
                r.pop("raw", None)       # parquet rows carry their bytes; drop them once embedded
            pix.clear()
            if start % (CHUNK * 20) == 0:
                if DEV == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                log(f"  embedded {min(start + CHUNK, len(recs))}/{len(recs)}"
                    f" | RAM {rss_gb()[0]:.2f} GB"
                    + (f" | GPU {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB" if DEV == "cuda" else ""))
    log("embedded", len(recs), "photos |", len(bad), "unreadable |",
        f"{E.nbytes / 1024 ** 3:.3f} GB of vectors")
    checkpoint("embedding")
    return E, np.array(bad, int)

# %% [markdown]
# ## The heads
#
# Two, both trained on the vectors: a plain linear probe, and a one-hidden-layer MLP. This is the
# whole trainable model - a few million parameters against the backbone's 304 million. Each takes
# seconds, which is what makes it affordable to pick the confidence threshold properly instead of
# guessing at it.

# %%
class MLP(torch.nn.Module):
    def __init__(self, d, n, hidden=1024, drop=0.3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(d), torch.nn.Linear(d, hidden), torch.nn.GELU(),
            torch.nn.Dropout(drop), torch.nn.Linear(hidden, n))

    def forward(self, x):
        return self.net(x)


def train_head(kind, Etr, ytr, Eva, yva, n_cls, epochs, lr=None, wd=1e-4):
    d = Etr.shape[1]
    model = (torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, n_cls)) if kind == "linear"
             else MLP(d, n_cls)).to(DEV)
    lr = lr or (1e-3 if kind == "linear" else 3e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs)
    # class weights: the rare diseases are the ones a farmer most needs named correctly
    cnt = np.bincount(ytr, minlength=n_cls).astype(np.float32)
    w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32, device=DEV)
    w = w / w.mean()
    lossf = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    Xtr = torch.tensor(Etr, dtype=torch.float32, device=DEV); Ytr = torch.tensor(ytr, device=DEV)
    Xva = torch.tensor(Eva, dtype=torch.float32, device=DEV)
    best, hist = None, []
    for e in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        tot = 0.0
        for i in range(0, len(perm), 4096):
            b = perm[i:i + 4096]
            opt.zero_grad()
            loss = lossf(model(Xtr[b]), Ytr[b])
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            zv = model(Xva).cpu().numpy()
        score = float(macro(yva, zv.argmax(1)))
        hist.append(dict(epoch=e, loss=tot / len(perm), val_macro_f1=score))
        if best is None or score > best["score"]:
            best = dict(epoch=e, score=score, state={k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best["state"])
    log(f"  head {kind:7s} best epoch {best['epoch']:3d} val macroF1 {best['score']:.4f}")
    return model, best["score"], hist


def logits(model, E, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(E), bs):
            x = torch.tensor(E[i:i + bs], dtype=torch.float32, device=DEV)
            out.append(model(x).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))

# %% [markdown]
# ## Honest scoring
#
# The same report as the ConvNeXt notebook, so the two can be put side by side: per source,
# with `NEVER TRAINED ON` marking the sources held out whole, plus what share of photos the model
# answered at all and how often it was right when it did.

# %%
def run(task):
    D = plan_split(task)
    y, src, sp, classes = D["y"], D["src"], D["split"], D["classes"]
    res = dict(task=task, backbone=BACKBONE, classes=classes,
               config=dict(size=SIZE, chunk=CHUNK, gpu_batch=GPU_BATCH, head_epochs=HEAD_EPOCHS, heads=HEADS),
               runs={})
    save = lambda: json.dump(res, open(f"{OUT}/{task}_dino_report.json", "w"), indent=1)

    model, dim = load_backbone()
    log("== embedding", len(D["recs"]), "photos")
    E, bad = embed(D["recs"], model, dim)
    del model
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    np.save(f"{OUT}/{task}_dino_embeddings.npy", E)        # 0.07 GB for paddy; reusable without a GPU
    json.dump(dict(y=y.tolist(), src=src.tolist(), split=list(sp), classes=classes),
              open(f"{OUT}/{task}_dino_index.json", "w"))

    if len(bad):
        sp = sp.copy(); sp[bad] = "drop"
    tr, va = np.where(sp == "train")[0], np.where(sp == "val")[0]
    res["counts"] = {k: int((sp == k).sum()) for k in ("train", "val", "test", "heldout", "drop")}
    log("== heads on", len(tr), "train /", len(va), "val vectors")

    win = None
    for kind in HEADS:
        head, score, hist = train_head(kind, E[tr], y[tr], E[va], y[va], len(classes), HEAD_EPOCHS)
        res["runs"][kind] = dict(val_macro_f1=score, history=hist)
        torch.save(head.state_dict(), f"{OUT}/{task}_dino_{kind}.pt")

        zv = logits(head, E[va])
        t = fit_temperature(zv, y[va])
        pv = softmax(zv / t)
        if task == "plant":
            pv = crop_mask(pv, y[va], classes)
        c, ok = pv.max(1), pv.argmax(1) == y[va]
        thr = next((float(x) for x in np.arange(0.3, 0.99, 0.01) if (c >= x).any() and ok[c >= x].mean() >= 0.97), 0.98)
        ev = dict(temperature=t, threshold=thr)
        res["runs"][kind]["eval"] = ev
        for s in sorted(set(src)):
            for part in ("test", "heldout"):
                ix = np.where((src == s) & (sp == part))[0]
                if not len(ix):
                    continue
                p = softmax(logits(head, E[ix]) / t)
                nm = f"{s} ({'NEVER TRAINED ON' if part == 'heldout' else 'test'})"
                ev[nm] = report(nm, p, y[ix], classes, thr)
                if task == "plant":
                    ev[nm + " crop known"] = report(nm + " crop known", crop_mask(p, y[ix], classes), y[ix], classes, thr)
                if part == "heldout":
                    ev[nm]["confusion"] = confusion_matrix(y[ix], p.argmax(1), labels=range(len(classes))).tolist()
        save()
        if win is None or score > win[1]:
            win = (kind, score)
    res["winner"] = win[0]
    save()
    del E
    gc.collect()
    checkpoint(f"{task} finished")
    log(task, "WINNER by validation:", win)
    return res


# %%
RESULTS = {t: run(t) for t in TASKS}
json.dump({t: r["classes"] for t, r in RESULTS.items()}, open(f"{OUT}/class_mapping_dino.json", "w"), indent=1)
log("finished", {t: r["winner"] for t, r in RESULTS.items()})
log("compare with the ConvNeXt run's NEVER TRAINED ON rows: dhan for paddy, plantdoc_test for the rest")
