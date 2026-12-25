# Why the Kaggle training run failed, and what was changed

Run: `avinashkodamanchili/krishi-sakhi-v4-train`, status ERROR.
Kaggle's message to the farmer-facing account was "your notebook allocated more memory than available".

## What the log actually says

Read from the run's own log (103 records, 19 lines of our own output):

| Time | Line |
|---|---|
| 0.0m | `keras 3.13.2 | jax 0.11.1 | 1 cpu cpu` |
| 3.5m | data prepared |
| 257.0m | `== 2. fine-tuning recipe trial` |
| ~259m | `nbclient.exceptions.DeadKernelError: Kernel died` |

Two separate things went wrong.

## Cause 1: no accelerator was attached

The notebook's saved settings did ask for one:

```json
"enable_gpu": false, "enable_tpu": true, "machine_shape": "TpuV5E8"
```

But the machine that ran it reported `1 cpu cpu`. JAX found no TPU and fell back to the CPU
without complaining, so 4.3 hours were spent on the layer search alone.

**Checked, not assumed.** Two probe notebooks were run on the same account:

| Probe | Settings asked for | What the machine gave |
|---|---|---|
| `ks-probe-tpu` | `enable_tpu: true`, `TpuV5E8` | `devices: 1 | platform: cpu` — 33.7 GB RAM, 4 CPUs, no TPU |
| `ks-probe-gpu` | `enable_gpu: true` | `2 gpu Tesla T4` — 2 × 15360 MiB, 33.7 GB RAM, 4 CPUs |

So the TPU request is accepted and then silently ignored on this account, while GPU works.
(Kaggle requires phone verification before it will attach a TPU.)

## Cause 2: the photos were held in memory twice

In `prepare()` the photos are decoded into one array and then filtered:

```python
X = np.empty((len(recs), size, size, 3), np.uint8)   # every record
...
X = X[keep]                                          # a second, full-size copy
```

`X[keep]` builds a new array before the old one is released, so for a moment both exist:

| Task | Photos | Size | One copy | Both copies |
|---|---|---|---|---|
| paddy | 16,811 of 18,069 | 384 px | 7.4 GB | **15.4 GB** |
| other crops | ~61,000 | 288 px | ~15.2 GB | **~30 GB** |

On a 33.7 GB machine the second one alone would not fit beside training. Together with a
CPU-only backward pass at `batch=128`, `size=384`, the kernel was killed.

## What was changed

1. **Stop on CPU instead of wasting hours.** Cell 1 now ends the run immediately if
   `jax.devices()[0].platform == "cpu"`, naming the setting to change. Overridable with
   `KS_ALLOW_CPU=1`.
2. **No second copy of the photos.** The kept photos are moved to the front of the same array
   and `X[:len(keep)]` returns a view, not a copy.
   Proven on 200 random cases to give exactly what `X[keep]` gave, using 916 bytes of extra
   memory in place of 98 MB in the test.
3. **The batch follows the hardware.** `batch = per_device x len(DEVICES)`, so a machine with
   two devices is never handed a batch sized for eight. Defaults 16 per device for paddy,
   32 for the other crops.
4. **Settings point at the GPU that exists**: `enable_gpu: true`, `enable_tpu: false`.
5. **The run fits Kaggle's 12-hour cut-off.** Deadlines lowered from 4.2 h + 8.0 h (12.2 h,
   over the limit) to 3.2 h + 6.0 h, leaving room for loading photos and final scoring.

## Cause 3: the notebook was pinned to an image without CUDA

Found by the first smoke run, which failed in about a minute with:

```
An NVIDIA GPU may be present on this machine, but a CUDA-enabled jaxlib is not installed. Falling back to cpu.
keras 3.13.2 | jax 0.11.1 | 1 cpu cpu
```

So the GPU machine *was* attached this time, and JAX still could not use it. The kernel's saved
settings pinned the exact image it was created with, back when TPU was selected:

```json
"docker_image": "gcr.io/kaggle-images/python@sha256:7de5e...27c66"
```

That image carries a TPU-capable jaxlib with no CUDA build, so on a GPU machine JAX falls back to
the CPU. The probe notebook saw `2 gpu Tesla T4` on the same account precisely because it pinned
no image and Kaggle gave it the one matching the accelerator.

**Fix:** the `docker_image` pin was removed, so Kaggle picks the image that matches the accelerator.

This is also the first proof that the new guard works: the run stopped after about a minute with
the message above, instead of spending 4.3 hours and then dying.

## Not yet proven

Whether the full run now finishes inside 12 hours on 2 x T4, and what accuracy it reaches.
A short smoke run (`ks-smoke-gpu`: 24 photos a class, 128 px, 2 epochs) goes first to show the
notebook runs end to end on this machine. Nothing here claims an accuracy figure.

---

## Cause 4 - the two GPUs deadlocked on a collective (found 25 Dec 2026)

The rerun trained paddy to completion, then hung for over nine hours at
`== 2. fine-tuning recipe trial` for the other crops. The log never moved past 12,272 s.

It was not slow and it was not missing logging. `fit()` prints a line after every epoch, and a
plant epoch takes 8-11 minutes (614 steps over 39,323 photos, then 8,798 validation photos). Nine
hours of silence is about sixty missing lines.

The cause was already in the log, 38 seconds after that stage began:

```
E1224 20:34:33 rendezvous.cc:116 [id=0] This thread has been waiting for
`Acquire clique: devices=2:[0,1]; local_participants=2; communication_id=1`
for 10 seconds and may be stuck.
Expected 2 threads to join the rendezvous, but not all of them arrived on time.
```

Both T4s must join a clique before a sharded collective can run. One never arrived.

**Why that stage and not paddy.** XLA compiles per shape. Paddy ran at 384 px with batch 32 and
acquired clique `communication_id=0` successfully. The other crops run at 288 px with batch 64,
which forces a fresh compile and a *second* clique - `communication_id=1`, as the error says.

**Why a thread fails to arrive.** `XLA_PYTHON_CLIENT_PREALLOCATE=false` means memory is taken on
demand. A device whose allocation stalls at the new shape never reaches the collective, and the
other device waits for it with no timeout. This matches a reported case where allocator failures
caused a permanent `Acquire clique` stall, with the asynchronous allocator as the workaround.

**The fix, in `training/krishi_sakhi_v4.py`:**

- `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` - the documented workaround for that stall.
- `KS_ONE_GPU=1` - sets `CUDA_VISIBLE_DEVICES=0` before JAX is imported. One device needs no
  clique, so this class of hang becomes impossible. About twice as slow per epoch.

**Not yet proven.** Neither has run on Kaggle. The allocator change is the lighter fix; the
single-GPU switch is the one that cannot fail this way.

**What survived.** Paddy finished and `paddy_report.json` was written before the hang. Its
held-out result is the one that matters, and it is poor: on `dhan`, a source never trained on,
it answered 83% of photos and was right 13.3% of them, against 0.9678 on Paddy Doctor's own test
split. The frozen DINOv2 run answered 17% of the same photos and was right 38.1%.
