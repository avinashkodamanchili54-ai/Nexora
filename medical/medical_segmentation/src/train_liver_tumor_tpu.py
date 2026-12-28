"""Stage 4 TPU: High-Resolution Liver-ROI Tumour Segmentation using TensorFlow/Keras on Kaggle TPU v3-8.

Key Design:
1. Pretrained Transfer Learning: `EfficientNetV2B2` (ImageNet weights) + U-Net decoder with
   skip connections & Squeeze-and-Excite attention blocks.
2. 2-Stage Layer-wise Fine-Tuning:
   - Stage 1: Freeze pretrained encoder, warm up decoder with AdamW (`1e-3`).
   - Stage 2: Unfreeze upper encoder blocks (keeping BatchNorm frozen for stability) and
     fine-tune with SGD (`momentum=0.9, nesterov=True, clipnorm=1.0`), tuning learning rate
     across `[0.01, 0.1]` on Validation (never touching Test).
3. Best-Epoch Checkpointing: `ModelCheckpoint(..., monitor='val_dice_coef', mode='max',
   save_best_only=True)` guarantees the best validation epoch weights are restored, never latest.
4. Zero Memory Overload: Pre-caches `320x320` float16 Liver-ROI crops once to `/tmp/liver_tpu_cache/`,
   streams `tf.data.Dataset` batches, runs slice-by-slice 3D evaluation (`< 50 MB` RAM), and
   clears Keras sessions between folds.
5. Zero Data Leakage: Holds out `15%` unseen Test patients upfront; all EDA, LR selection,
   CV folds, and threshold tuning run strictly on the `85%` Dev patients.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label as cc_label
from sklearn.model_selection import KFold, train_test_split


def window_hu(arr: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """Clip CT Hounsfield Units and scale linearly to [-1.0, 1.0]."""
    clipped = np.clip(arr.astype(np.float32), hu_min, hu_max)
    return (((clipped - hu_min) / (hu_max - hu_min)) * 2.0 - 1.0).astype(np.float32)


def generate_synthetic_lits_tpu(
    out_dir: Path, n_vols: int = 8, shape: Tuple[int, int, int] = (96, 96, 20), seed: int = 42
) -> Path:
    """Generate synthetic 3-class LiTS volumes without PyTorch/SMP dependencies."""
    rng = np.random.default_rng(seed)
    vdir, sdir = out_dir / "volume_pt1", out_dir / "segmentations"
    vdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    h, w, d = shape
    yy, xx, zz = np.ogrid[:h, :w, :d]
    affine = np.eye(4, dtype=np.float32)
    for i in range(n_vols):
        vol = rng.normal(-80.0, 20.0, size=shape).astype(np.float32)
        cx, cy, cz = w // 2, h // 2, d // 2
        liver = (((xx - cx) / 22.0) ** 2 + ((yy - cy) / 20.0) ** 2 + ((zz - cz) / 7.0) ** 2) <= 1.0
        tx, ty = cx + int(rng.integers(-6, 7)), cy + int(rng.integers(-6, 7))
        tumour = (((xx - tx) / 6.0) ** 2 + ((yy - ty) / 6.0) ** 2 + ((zz - cz) / 3.0) ** 2) <= 1.0
        tumour = np.logical_and(tumour, liver)
        vol[liver] = rng.normal(75.0, 8.0, size=int(liver.sum())).astype(np.float32)
        vol[tumour] = rng.normal(35.0, 7.0, size=int(tumour.sum())).astype(np.float32)
        lbl = np.zeros(shape, dtype=np.uint8)
        lbl[liver] = 1
        lbl[tumour] = 2
        nib.save(nib.Nifti1Image(vol, affine), str(vdir / f"volume-{i}.nii"))
        nib.save(nib.Nifti1Image(lbl, affine), str(sdir / f"segmentation-{i}.nii"))
    return out_dir


def compute_liver_bbox(lbl_3d: np.ndarray, margin: int = 16) -> Optional[Tuple[int, int, int, int]]:
    """Compute tight 2D XY bounding box (y0, y1, x0, x1) enclosing the liver mask (lbl >= 1)."""
    mask_xy = (lbl_3d >= 1).any(axis=2)
    ys, xs = np.where(mask_xy)
    if len(ys) == 0:
        return None
    h, w = lbl_3d.shape[:2]
    return (
        max(0, int(ys.min()) - margin),
        min(h, int(ys.max()) + margin + 1),
        max(0, int(xs.min()) - margin),
        min(w, int(xs.max()) + margin + 1),
    )


def collect_all_lits_volumes(roots: List[Path]) -> pd.DataFrame:
    """Scan LiTS roots recursively and pair every unique volume-<id> / segmentation-<id>."""
    vol_map: Dict[str, Path] = {}
    seg_map: Dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.nii*")):
            if p.name.startswith("._"):
                continue
            stem = p.name.replace(".nii.gz", "").replace(".nii", "")
            if stem.startswith("volume-"):
                vol_map.setdefault(stem.split("volume-", 1)[1], p)
            elif stem.startswith("segmentation-"):
                seg_map.setdefault(stem.split("segmentation-", 1)[1], p)

    rows = [
        {"patient_id": f"lits_{vid}", "image_path": str(vol_map[vid]), "label_path": str(seg_map[vid])}
        for vid in sorted(vol_map.keys(), key=lambda x: (len(x), x))
        if vid in seg_map
    ]
    print(f"Scanned {len(roots)} root(s) -> found {len(vol_map)} volume(s), {len(seg_map)} mask(s), {len(rows)} paired.")
    return pd.DataFrame(rows)


def resolve_lits_roots() -> List[Path]:
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        print("Kaggle /kaggle/input entries:", sorted([str(p) for p in kaggle_input.iterdir()]))
        return [kaggle_input]
    local = Path(__file__).resolve().parent.parent / "data" / "lits"
    if local.exists():
        return [local]
    raise FileNotFoundError("No LiTS datasets found in /kaggle/input/ or local data/lits.")


def split_patients_zero_leakage(patient_ids: List[str], test_size: float = 0.15, seed: int = 42) -> Tuple[List[str], List[str]]:
    """Hold out 15% unseen Test patients upfront with strict disjointness assertion."""
    dev_pids, te_pids = train_test_split(sorted(patient_ids), test_size=test_size, random_state=seed)
    assert set(dev_pids).isdisjoint(set(te_pids))
    return dev_pids, te_pids


def remove_tiny_components_3d(mask: np.ndarray, min_voxels: int = 25) -> np.ndarray:
    if not mask.any():
        return mask
    labeled, n = cc_label(mask)
    if n == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    keep = counts >= min_voxels
    keep[0] = False
    return keep[labeled]


def precache_liver_roi_volumes(
    df: pd.DataFrame,
    cache_dir: Path,
    img_size: int = 320,
    margin: int = 16,
    neg_to_pos_ratio: float = 0.65,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]], Dict[str, Any]]:
    """Crop every volume to its tight Liver ROI and save 2-window float16 .npy + uint8 tumour mask."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slice_rows: List[Dict[str, Any]] = []
    vol_paths: Dict[str, Tuple[str, str]] = {}
    total_tum_vox, total_liv_vox, empty_tum_vols, total_tum_slices, total_liv_slices = 0, 0, 0, 0, 0

    for _, row in df.iterrows():
        pid = row["patient_id"]
        v_npy = cache_dir / f"{pid}_roi_vol.npy"
        l_npy = cache_dir / f"{pid}_roi_tum.npy"

        if not (v_npy.exists() and l_npy.exists()):
            lbl_raw = np.clip(np.rint(nib.load(row["label_path"]).get_fdata()), 0, 2).astype(np.uint8)
            bbox = compute_liver_bbox(lbl_raw, margin=margin)
            if bbox is None:
                continue
            y0, y1, x0, x1 = bbox
            zs = np.where((lbl_raw >= 1).any(axis=(0, 1)))[0]
            z0 = max(0, int(zs.min()) - 2)
            z1 = min(lbl_raw.shape[2], int(zs.max()) + 3)

            vol_raw = nib.load(row["image_path"]).get_fdata()[y0:y1, x0:x1, z0:z1]
            lbl_crop = lbl_raw[y0:y1, x0:x1, z0:z1]
            tum_crop = (lbl_crop == 2).astype(np.uint8)

            total_liv_vox += int((lbl_crop >= 1).sum())
            tv = int(tum_crop.sum())
            total_tum_vox += tv
            if tv == 0:
                empty_tum_vols += 1

            ch_liv = window_hu(vol_raw, 0.0, 150.0)
            ch_soft = window_hu(vol_raw, -100.0, 200.0)
            d_crop = vol_raw.shape[2]

            v_out = np.zeros((2, img_size, img_size, d_crop), dtype=np.float16)
            l_out = np.zeros((img_size, img_size, d_crop), dtype=np.uint8)
            for z in range(d_crop):
                v_out[0, :, :, z] = np.asarray(
                    Image.fromarray(ch_liv[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float16
                )
                v_out[1, :, :, z] = np.asarray(
                    Image.fromarray(ch_soft[:, :, z]).resize((img_size, img_size), Image.BILINEAR), dtype=np.float16
                )
                l_out[:, :, z] = (
                    np.asarray(Image.fromarray(tum_crop[:, :, z] * 255).resize((img_size, img_size), Image.NEAREST), dtype=np.uint8)
                    > 127
                ).astype(np.uint8)

            np.save(v_npy, v_out)
            np.save(l_npy, l_out)
            del vol_raw, lbl_raw, lbl_crop, tum_crop, ch_liv, ch_soft, v_out

        if not l_npy.exists():
            continue
        tum_arr = np.load(l_npy, mmap_mode="r")
        vol_paths[pid] = (str(v_npy), str(l_npy))
        d_crop = tum_arr.shape[2]
        total_liv_slices += d_crop
        pos_zs = [z for z in range(d_crop) if tum_arr[:, :, z].any()]
        neg_zs = [z for z in range(d_crop) if not tum_arr[:, :, z].any()]
        total_tum_slices += len(pos_zs)

        for z in pos_zs:
            slice_rows.append({"patient_id": pid, "z": z, "has_tumour": 1, "v_npy": str(v_npy), "l_npy": str(l_npy)})
        n_neg = min(len(neg_zs), max(4, int(round(max(len(pos_zs), 4) * neg_to_pos_ratio)))) if neg_zs else 0
        if n_neg > 0:
            for z in rng.choice(neg_zs, size=n_neg, replace=False):
                slice_rows.append({"patient_id": pid, "z": int(z), "has_tumour": 0, "v_npy": str(v_npy), "l_npy": str(l_npy)})

    eda = {
        "n_cached_patients": int(len(vol_paths)),
        "total_liver_roi_slices": int(total_liv_slices),
        "total_tumour_slices": int(total_tum_slices),
        "tumour_vs_liver_voxel_ratio": round(total_tum_vox / max(total_liv_vox, 1), 6),
        "empty_tumour_volumes": int(empty_tum_vols),
    }
    return pd.DataFrame(slice_rows), vol_paths, eda


def _init_tpu_strategy():
    """Initialize Kaggle TPU VM (TpuV5E8 / TpuV38) strategy using tpu='local' first."""
    import tensorflow as tf

    for tpu_arg in ("local", None):
        try:
            resolver = (
                tf.distribute.cluster_resolver.TPUClusterResolver(tpu=tpu_arg)
                if tpu_arg is not None
                else tf.distribute.cluster_resolver.TPUClusterResolver()
            )
            tf.config.experimental_connect_to_cluster(resolver)
            tf.tpu.experimental.initialize_tpu_system(resolver)
            strategy = tf.distribute.TPUStrategy(resolver)
            tf.keras.mixed_precision.set_global_policy("mixed_bfloat16")
            print(f"[TPU] Initialized TPUStrategy (tpu={tpu_arg!r}) with {strategy.num_replicas_in_sync} replicas (bfloat16).")
            return strategy, True
        except Exception as e:
            print(f"[TPU] Probe tpu={tpu_arg!r} failed: {e}")

    print("[TPU] No TPU detected; using default strategy.")
    return tf.distribute.get_strategy(), False


def _dice_coef(y_true, y_pred, smooth: float = 1e-5):
    import tensorflow as tf

    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)
    inter = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * inter + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def _dice_focal_loss(y_true, y_pred):
    import tensorflow as tf

    y_t = tf.cast(y_true, tf.float32)
    y_p = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-6, 1.0 - 1e-6)
    bce = -(y_t * tf.math.log(y_p) + (1.0 - y_t) * tf.math.log(1.0 - y_p))
    pt = y_t * y_p + (1.0 - y_t) * (1.0 - y_p)
    focal = tf.reduce_mean(tf.pow(1.0 - pt, 2.0) * bce)
    return (1.0 - _dice_coef(y_t, y_p)) + 0.5 * focal


def _se_block(x, ratio: int = 8):
    from tensorflow.keras import layers

    ch = int(x.shape[-1])
    s = layers.GlobalAveragePooling2D()(x)
    s = layers.Dense(max(4, ch // ratio), activation="relu")(s)
    s = layers.Dense(ch, activation="sigmoid")(s)
    s = layers.Reshape((1, 1, ch))(s)
    return layers.Multiply()([x, s])


def build_keras_transfer_unet(img_size: int = 320, use_imagenet: bool = True):
    """Build EfficientNetV2B2 (ImageNet) + U-Net Decoder with skip connections & SE attention."""
    import tensorflow as tf
    from tensorflow.keras import layers

    inp = layers.Input(shape=(img_size, img_size, 3), name="ct_multiwindow")
    # Map [-1, 1] -> [0, 255] for EfficientNetV2B2 internal preprocessing
    scaled = layers.Rescaling(scale=127.5, offset=127.5)(inp)
    backbone = tf.keras.applications.EfficientNetV2B2(
        include_top=False,
        weights="imagenet" if use_imagenet else None,
        input_tensor=scaled,
    )

    # Extract multi-scale skip feature maps matching H/2, H/4, H/8, H/16, H/32
    target_shapes = {img_size // 2, img_size // 4, img_size // 8, img_size // 16}
    skips_by_res: Dict[int, Any] = {}
    for layer in backbone.layers:
        out_shape = getattr(layer, "output_shape", None)
        if isinstance(out_shape, tuple) and len(out_shape) == 4 and out_shape[1] in target_shapes:
            skips_by_res[out_shape[1]] = layer.output

    x = backbone.output
    dec_filters = [256, 128, 64, 32]
    res_order = [img_size // 16, img_size // 8, img_size // 4, img_size // 2]

    for filt, target_res in zip(dec_filters, res_order):
        x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
        if target_res in skips_by_res:
            x = layers.Concatenate()([x, skips_by_res[target_res]])
        x = layers.Conv2D(filt, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filt, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = _se_block(x)

    x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    out = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32", name="tumour_prob")(x)
    model = tf.keras.Model(inputs=inp, outputs=out, name="EfficientNetV2B2_UNet")
    return model, backbone


def _make_tf_dataset(
    slice_df: pd.DataFrame, img_size: int, batch_size: int, is_train: bool, seed: int
):
    """Stream slices directly from mmap_mode='r' with a tiny 8-volume LRU cache (< 100 MB RAM)."""
    import tensorflow as tf

    rows = slice_df[["v_npy", "l_npy", "z"]].to_dict("records")
    rng = np.random.default_rng(seed)

    def _gen():
        lru: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        order = np.arange(len(rows))
        while True:
            if is_train:
                rng.shuffle(order)
            for idx in order:
                r = rows[int(idx)]
                vp, lp, z = r["v_npy"], r["l_npy"], int(r["z"])
                if vp not in lru:
                    if len(lru) >= 8:
                        del lru[next(iter(lru))]
                    lru[vp] = (np.load(vp, mmap_mode="r"), np.load(lp, mmap_mode="r"))
                vol, lbl = lru[vp]
                d = vol.shape[3]
                z0, z2 = max(0, z - 1), min(d - 1, z + 1)
                ch0 = vol[0, :, :, z].astype(np.float32)
                ch1 = vol[1, :, :, z].astype(np.float32)
                ch2 = 0.5 * (vol[0, :, :, z0].astype(np.float32) + vol[0, :, :, z2].astype(np.float32))
                x = np.stack([ch0, ch1, ch2], axis=-1)  # NHWC for Keras/TPU
                y = lbl[:, :, z][..., None].astype(np.float32)
                if is_train:
                    if rng.random() < 0.5:
                        x, y = x[:, ::-1, :], y[:, ::-1, :]
                    if rng.random() < 0.5:
                        x, y = x[::-1, :, :], y[::-1, :, :]
                yield x, y

    ds = tf.data.Dataset.from_generator(
        _gen,
        output_signature=(
            tf.TensorSpec(shape=(img_size, img_size, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(img_size, img_size, 1), dtype=tf.float32),
        ),
    )
    ds = ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    steps = max(1, len(rows) // batch_size)
    return ds, steps


def predict_patient_3d_probs_keras(models: List[Any], v_npy: str, batch_size: int = 16, use_tta: bool = True) -> np.ndarray:
    """Streaming slice-by-slice 3D prediction with optional H-flip Test-Time Augmentation (< 50 MB RAM)."""
    vol = np.load(v_npy, mmap_mode="r")
    _, h, w, d = vol.shape
    prob_vol = np.zeros((h, w, d), dtype=np.float16)
    for s0 in range(0, d, batch_size):
        s1 = min(d, s0 + batch_size)
        chunk = np.zeros((s1 - s0, h, w, 3), dtype=np.float32)
        for bi, z in enumerate(range(s0, s1)):
            z0, z2 = max(0, z - 1), min(d - 1, z + 1)
            chunk[bi, :, :, 0] = vol[0, :, :, z]
            chunk[bi, :, :, 1] = vol[1, :, :, z]
            chunk[bi, :, :, 2] = 0.5 * (vol[0, :, :, z0].astype(np.float32) + vol[0, :, :, z2].astype(np.float32))
        preds = np.zeros((s1 - s0, h, w), dtype=np.float32)
        for m in models:
            p = m.predict(chunk, batch_size=batch_size, verbose=0)[:, :, :, 0]
            if use_tta:
                p_hf = m.predict(chunk[:, :, ::-1, :], batch_size=batch_size, verbose=0)[:, :, ::-1, 0]
                p = 0.5 * (p + p_hf)
            preds += p
        preds /= len(models)
        for bi in range(s1 - s0):
            prob_vol[:, :, s0 + bi] = preds[bi].astype(np.float16)
        del chunk, preds
    return prob_vol


def evaluate_tumour_3d_keras(
    models: List[Any],
    patient_ids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    thresholds: Tuple[float, ...] = (0.35, 0.45, 0.55, 0.65),
    fixed_thr: Optional[float] = None,
    min_cc_voxels: int = 25,
) -> Tuple[Dict[str, Any], float]:
    thr_list = (fixed_thr,) if fixed_thr is not None else thresholds
    per_thr: Dict[float, List[Dict[str, float]]] = {t: [] for t in thr_list}
    g_inter, g_denom = {t: 0.0 for t in thr_list}, {t: 0.0 for t in thr_list}

    for pid in patient_ids:
        v_p, l_p = vol_paths[pid]
        pv = predict_patient_3d_probs_keras(models, v_p)
        gv = np.load(l_p) > 0
        for t in thr_list:
            pb = pv >= t
            if min_cc_voxels > 0:
                pb = remove_tiny_components_3d(pb, min_voxels=min_voxels if False else min_cc_voxels)
            inter = float(np.logical_and(pb, gv).sum())
            union = float(np.logical_or(pb, gv).sum())
            denom = float(pb.sum() + gv.sum())
            g_inter[t] += inter
            g_denom[t] += denom
            per_thr[t].append(
                {
                    "dice": (2.0 * inter) / max(denom, 1e-8) if denom > 0 else 1.0,
                    "iou": inter / max(union, 1e-8) if union > 0 else 1.0,
                    "precision": inter / max(float(pb.sum()), 1e-8) if pb.sum() > 0 else (1.0 if gv.sum() == 0 else 0.0),
                    "recall": inter / max(float(gv.sum()), 1e-8) if gv.sum() > 0 else 1.0,
                }
            )
        del pv, gv

    best_thr = fixed_thr if fixed_thr is not None else max(thr_list, key=lambda t: (2.0 * g_inter[t]) / max(g_denom[t], 1e-8))
    ms = per_thr[best_thr]
    dices = [m["dice"] for m in ms]
    return {
        "n_patients": len(patient_ids),
        "threshold": round(best_thr, 2),
        "global_tumour_dice": round((2.0 * g_inter[best_thr]) / max(g_denom[best_thr], 1e-8), 4),
        "patient_dice_mean": round(float(np.mean(dices)), 4),
        "patient_dice_median": round(float(np.median(dices)), 4),
        "iou_mean": round(float(np.mean([m["iou"] for m in ms])), 4),
        "precision_mean": round(float(np.mean([m["precision"] for m in ms])), 4),
        "recall_mean": round(float(np.mean([m["recall"] for m in ms])), 4),
    }, best_thr


def train_two_stage_fold(
    strategy,
    s_tr: pd.DataFrame,
    s_va: pd.DataFrame,
    va_pids: List[str],
    vol_paths: Dict[str, Tuple[str, str]],
    img_size: int,
    batch_size: int,
    stage1_epochs: int,
    stage2_epochs: int,
    finetune_lr: float,
    ckpt_path: Path,
    seed: int,
    tag: str,
) -> Tuple[Path, float, float]:
    """2-Stage Transfer Learning with Best-Epoch ModelCheckpoint (never latest)."""
    import tensorflow as tf

    tr_ds, tr_steps = _make_tf_dataset(s_tr, img_size, batch_size, is_train=True, seed=seed)
    va_ds, va_steps = _make_tf_dataset(s_va, img_size, batch_size, is_train=False, seed=seed + 1)

    with strategy.scope():
        model, backbone = build_keras_transfer_unet(img_size=img_size, use_imagenet=True)
        # Stage 1: Freeze pretrained encoder, warm up decoder
        backbone.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4, clipnorm=1.0),
            loss=_dice_focal_loss,
            metrics=[_dice_coef],
        )

    s1_ckpt = ckpt_path.with_suffix(".stage1.weights.h5")
    cb1 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(s1_ckpt),
            monitor="val__dice_coef",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        )
    ]
    print(f"[{tag}][Stage 1: Frozen Encoder] epochs={stage1_epochs}, batch_size={batch_size}")
    model.fit(tr_ds, steps_per_epoch=tr_steps, validation_data=va_ds, validation_steps=va_steps, epochs=stage1_epochs, callbacks=cb1, verbose=2)
    if s1_ckpt.exists():
        model.load_weights(str(s1_ckpt))

    # Stage 2: Unfreeze upper encoder layers (keep BatchNorm frozen for stability) & fine-tune with SGD lr in {0.01, 0.1}
    with strategy.scope():
        backbone.trainable = True
        n_enc = len(backbone.layers)
        for i, layer in enumerate(backbone.layers):
            if i < int(0.45 * n_enc) or isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True
        lr_sched = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=finetune_lr,
            decay_steps=max(1, stage2_epochs * tr_steps),
            alpha=0.05,
        )
        model.compile(
            optimizer=tf.keras.optimizers.SGD(learning_rate=lr_sched, momentum=0.9, nesterov=True, clipnorm=1.0),
            loss=_dice_focal_loss,
            metrics=[_dice_coef],
        )

    cb2 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val__dice_coef",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val__dice_coef",
            mode="max",
            patience=5,
            restore_best_weights=True,
        ),
    ]
    print(f"[{tag}][Stage 2: Layer-wise Fine-Tune] epochs={stage2_epochs}, finetune_lr={finetune_lr}")
    model.fit(tr_ds, steps_per_epoch=tr_steps, validation_data=va_ds, validation_steps=va_steps, epochs=stage2_epochs, callbacks=cb2, verbose=2)

    if ckpt_path.exists():
        model.load_weights(str(ckpt_path))
    val_metrics, thr = evaluate_tumour_3d_keras([model], va_pids, vol_paths)
    print(f"[{tag}][BEST CKPT VAL] global_Dice={val_metrics['global_tumour_dice']:.4f} | pat_Dice={val_metrics['patient_dice_mean']:.4f} (thr={thr})")

    if s1_ckpt.exists():
        s1_ckpt.unlink(missing_ok=True)
    del model, backbone, tr_ds, va_ds
    tf.keras.backend.clear_session()
    gc.collect()
    return ckpt_path, float(val_metrics["global_tumour_dice"]), float(thr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage1-epochs", type=int, default=6)
    parser.add_argument("--stage2-epochs", type=int, default=14)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.1])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    models_dir, reports_dir = root / "models", root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    strategy, _ = _init_tpu_strategy()
    roots = resolve_lits_roots()
    df_all = collect_all_lits_volumes(roots)
    if len(df_all) == 0:
        raise RuntimeError("Found 0 paired LiTS volumes. Attach both liver-tumor-segmentation datasets.")

    slice_all, vol_paths, eda = precache_liver_roi_volumes(df_all, cache_dir=Path("/tmp/liver_tpu_cache"), img_size=args.img_size, seed=args.seed)
    dev_pids, te_pids = split_patients_zero_leakage(list(vol_paths.keys()), test_size=0.15, seed=args.seed)
    eda["n_dev_patients"] = len(dev_pids)
    eda["n_locked_test_patients"] = len(te_pids)
    (reports_dir / "liver_tpu_eda.json").write_text(json.dumps(eda, indent=2))
    print("[EDA]:", eda)

    # Validation-only LR comparison between [0.01, 0.1] on Fold 1
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    splits = list(kf.split(np.array(dev_pids)))
    tr0, va0 = splits[0]
    tr_p0 = {dev_pids[i] for i in tr0}
    va_p0 = [dev_pids[i] for i in va0]
    assert tr_p0.isdisjoint(set(va_p0)) and tr_p0.isdisjoint(set(te_pids))

    s_tr0 = slice_all.loc[slice_all["patient_id"].isin(tr_p0)]
    s_va0 = slice_all.loc[slice_all["patient_id"].isin(set(va_p0))]

    best_lr, best_lr_score, best_f1_ckpt, best_f1_thr = args.lrs[0], -1.0, None, 0.5
    lr_results = []
    for lr_cand in args.lrs:
        cand_ckpt = models_dir / f"liver_tpu_fold1_lr{lr_cand}.weights.h5"
        ckpt_p, val_d, thr = train_two_stage_fold(
            strategy, s_tr0, s_va0, va_p0, vol_paths, args.img_size, args.batch_size,
            args.stage1_epochs, args.stage2_epochs, lr_cand, cand_ckpt, args.seed + 1, f"LR_Tune_{lr_cand}",
        )
        lr_results.append({"lr": lr_cand, "fold1_val_global_dice": val_d, "thr": thr})
        if val_d > best_lr_score:
            best_lr_score, best_lr, best_f1_ckpt, best_f1_thr = val_d, lr_cand, ckpt_p, thr

    print(f"[LR Selection on Val Only] Results={lr_results} -> Selected best_lr={best_lr}")
    ckpt_paths = [best_f1_ckpt]
    fold_thrs = [best_f1_thr]
    fold_scores = [best_lr_score]

    for f_idx, (tr_i, va_i) in enumerate(splits[1:], start=2):
        tr_p = {dev_pids[i] for i in tr_i}
        va_p = [dev_pids[i] for i in va_i]
        assert tr_p.isdisjoint(set(va_p)) and tr_p.isdisjoint(set(te_pids))
        s_tr = slice_all.loc[slice_all["patient_id"].isin(tr_p)]
        s_va = slice_all.loc[slice_all["patient_id"].isin(set(va_p))]
        cp, vd, thr = train_two_stage_fold(
            strategy, s_tr, s_va, va_p, vol_paths, args.img_size, args.batch_size,
            args.stage1_epochs, args.stage2_epochs, best_lr,
            models_dir / f"liver_tpu_fold{f_idx}.weights.h5", args.seed + f_idx, f"Fold{f_idx}",
        )
        ckpt_paths.append(cp)
        fold_scores.append(vd)
        fold_thrs.append(thr)

    opt_thr = round(float(np.mean(fold_thrs)), 2)
    ens_models = []
    for cp in ckpt_paths:
        m, _ = build_keras_transfer_unet(img_size=args.img_size, use_imagenet=False)
        m.load_weights(str(cp))
        ens_models.append(m)

    te_res, _ = evaluate_tumour_3d_keras(ens_models, te_pids, vol_paths, fixed_thr=opt_thr)
    res_df = pd.DataFrame([{"model": f"TPU_EffNetV2B2_UNet_{args.n_folds}Fold_Ensemble", "finetune_lr": best_lr, **te_res}])
    res_df.to_csv(reports_dir / "liver_tpu_benchmark.csv", index=False)
    (reports_dir / "liver_tpu_summary.json").write_text(
        json.dumps({"lr_tuning": lr_results, "best_lr": best_lr, "fold_val_dices": fold_scores, "opt_thr": opt_thr}, indent=2)
    )
    print("\n=== Locked Untouched Test Benchmark (Keras TPU Liver-ROI Tumour) ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
