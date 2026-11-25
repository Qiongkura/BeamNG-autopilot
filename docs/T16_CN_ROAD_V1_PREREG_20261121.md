# CN-Road-V1 预注册 — 双通道解耦 + 中国场景增强 + 训练总览面板

Date: 2026-11-21
Status: FROZEN before code (contract below is the authority; code must match it)
Scope: Worker A / B / C parallel, Worker D merge + training

This prereg freezes the interface contract for a four-worker build. It exists
because the source plan (pasted 2026-11-21) contained thirteen assertions that
did not match the repository, six of which would have produced silent
corruption rather than an error. Every correction below cites the line it was
checked against. Where the plan and this document disagree, this document wins.

---

## §0. What this round is NOT

- Not a licence-complete round. RLMD has no rights-holder instrument (see
  `docs/T16_STAGE6_RLMD_OFFICIAL_CHANNEL_AND_FREEZE_20261120.md`). Any model
  trained on RLMD here is **internal research only**: no deployment, no
  redistribution of weights, no commercial use. This is stated because
  `--cn-quotas` gives RLMD the largest share.
- Not a replacement for Stage 8. Stage 8 remains the flagship
  (`stage8_realfull_s43/best.pt`); CN-Road-V1 is a separate line.
- Not a claim that the symbol channel works. First round has **no pass gate**
  on `symbol_iou` (ruling #3) because there is no prior baseline.

## §1. Frozen corrections to the source plan

### C1. `qual_mask` widens 3 → 4 and this is a silent-corruption risk

`losses.py:211` is `q_road, q_line, q_sub = q[:, 0], q[:, 1], q[:, 2]`.
Inserting `symbol` at index 2 makes `q_sub` read the **symbol** gate, so the
subclass loss would be computed on the wrong qualification mask while still
producing a decreasing loss. Measured, not inferred: this is the exact line.

Frozen: `assert q.shape[1] in (3, 4)`; 3-wide keeps the current unpack, 4-wide
unpacks `q_road, q_line, q_sym, q_sub = q[:,0], q[:,1], q[:,2], q[:,3]`.

### C2. Second and third hard-coded `q[b, 2]` in the training script

`train_road_perception.py:205` (`if bool(q[b, 2]):` gates `subclass_macro_iou`)
must become `q[b, 3]` under a 4-wide mask, and the symbol IoU statistic must
read `q[b, 2]`.
`train_road_perception.py:181` is
`pred_sub = np.where(pred_line, pred_sub_fg, 0)` — after decoupling, crosswalk
and arrow pixels (subclass 5/6) live on `pred_symbol`, not `pred_line`, so this
zeroes them. Frozen: `np.where(pred_line | pred_symbol, pred_sub_fg, 0)`.

### C3. `_line_ohem_ce` / `_line_tversky` do not exist

The plan said to reuse them. `losses.py` has one `_line_terms()` returning
`(ce, tversky, cldice)`. Frozen: add `compute_cldice: bool = True` to
`_line_terms`; the symbol call passes `compute_cldice=False` because a
crosswalk is an area symbol, not a skeleton. No duplicated loss code.

### C4. `recognizer.py:292` is `strict=True` and must stay strict by default

A blanket `strict=False` would swallow real key errors. Frozen:
try `strict=True`; only if `RuntimeError` is raised AND every missing key starts
with `symbol_head.` AND there are no unexpected keys, retry `strict=False` and
set `_has_symbol_head = False`. Otherwise re-raise unchanged.

### C5. `recognizer.py:320-343` `l_prob` is 2-channel and feeds entropy

`l_prob` is `(B, 2, H, W)`; `ent_l` at :337 uses `l_prob.shape[1]`, and the
return slices `l_prob[0]`. Overwriting it with a single channel breaks both.
Frozen: compute `sym_prob`, apply the **same** flip-TTA averaging as `line`,
then `fg = torch.maximum(l_prob[:, 1], sym_prob[:, 1])` and rebuild
`l_prob = torch.stack([1.0 - fg, fg], dim=1)`.

### C6. `subclass_head` input channels must not change

`model.py:248-251` builds `subclass_head` on `detail_c + n_line_classes`, and
`:300` feeds `torch.cat([detail, line_h])`. Concatenating `symbol_h` there
makes every Stage 4-8 checkpoint fail with a shape mismatch on
`subclass_head.0.block.0.weight`. Frozen: `symbol_head` hangs off `detail`
only, in parallel with `line_head`.

### C7. `train_road_perception.py:691-696` targets dict has no `symbol`

The four keys are `road / line / subclass / qual_mask`. `losses.py` would
`KeyError` on the first batch. Frozen: add `"symbol"` when present in the batch.

### C8. `FastCacheDataset` must expose `.samples`

`:352` and `:381` read `cm_all.samples` / `bdd_all.samples` and unpack
`(stem, image_path, label_path)` under `--group-split`. Frozen:
`self.samples = [(p.stem, p, p) for p in npz_files]`.

### C9. `train_history.json` schema — keep the old shape, append only

All 13 existing files are
`{mode, seed, epochs: int, history: [{epoch, sec, train_loss{...}, val{...}}]}`
with **no** `status`, `current_epoch`, `updated_at`, or `val_symbol_iou`.
The plan's flat `epochs: [...]` is incompatible with every one of them.

Frozen: keep `epochs` (int), `history` (list), and the nested `val` dict.
**Append** top-level `status` (`running`|`done`|`failed`), `current_epoch`,
`updated_at`, `dual_head`; append `symbol_iou` inside each `history[].val`.
A file without `status` reads as `done`. `metrics.jsonl` is **cancelled** —
single source of truth is `train_history.json`, written atomically
(`.tmp` + `os.replace`).

### C10. `offroad_fp` does not exist in the training code

`grep offroad_fp scripts/train_road_perception.py road_perception/*.py` → no
hits. `_evaluate_internal_val` (`:153-250`) computes only `road_iou`,
`line_iou`, `line_precision`, `subclass_macro_iou`, `empty_line_rate`,
`selection_score`. Frozen: do **not** add it to training validation; measure it
after training with the external harness, same protocol as Stage 8.

### C11. Data paths

Plan said `data/rlmd`, `data/bdd100k`, `data/comma10k`. Actual:
`data/real_datasets/rlmd`, `data/real_datasets/bdd100k_seg`,
`data/real_datasets/comma10k`. Cache subdirectories use the **actual** names:
`rlmd` / `bdd100k_seg` / `comma10k`.

### C12. Training config is not free — but the whitelist can be bypassed

`train_road_perception.py:471-487` hard-rejects any `--stage6-source`
combination except Stage 6 (`sim_only/Fold C/20x50`) and Stage 8
(`real_only/30x200/batch8/lr3.5e-4/448x448/128`). A 35-epoch 512x512 run would
be refused at argument parsing.

Frozen (ruling C): **do not pass `--stage6-source`**. `CQRoadNet` then loads
the encoder from the local
`data/real_datasets/pretrained_segformer_b2` bundle (`model.py:119-140`,
`pretrained=not args.no_pretrained`). This is a real pretrained encoder, not
random init, and it leaves the Stage 6/8 whitelist untouched.

### C13. Dataset qualification rulings

- comma10k `subclass` → `STATUS_UNKNOWN` (ruling #4). `decode_comma10k_mask_rgb`
  guesses white/yellow from chroma and cannot separate solid/dashed or find
  crosswalks, so it is not a subclass ground truth. `subclass_head` is then
  supervised only by RLMD (7 real classes) and BDD (off-road `SUB_NONE`
  negatives).
- BDD100K `symbol` → `STATUS_MEASURED` (ruling #5), documented as
  **off-road hard negatives only**: `tid 0..1` (road/sidewalk) is
  `IGNORE_INDEX`, only `tid 2..18` is `0`. `_line_terms` already has the
  `fp / val_f.sum()` suppression term for all-negative frames.

## §2. Acceptance gates (frozen; ruling #1)

Measured on the **comma10k 200-frame sealed holdout** and BDD val, same
protocol as Stage 8. Stage 8 reference values in brackets.

| Metric | Gate | Stage 8 |
|---|---|---|
| line IoU | >= 0.47 | 0.4914 |
| night line IoU | >= 0.47 | 0.5014 |
| empty-frame rate | <= 0.05 | 0.0225 |
| BDD road IoU | >= 0.90 | 0.9220 |
| BDD offroad_fp | <= 2.0e-4 | 1.2e-4 |
| symbol IoU | **report only** | no baseline |
| 3 real photos | visual check | — |

The earlier `line IoU >= 0.62` figure in the source plan was a transcription
error: `0.635` is the **internal val** number from
`stage8_realfull_s43/train_history.json` last row, not the sealed holdout.
Recording it here so the two are not confused again.

## §3. Worker ownership (no file appears in two whitelists)

| Worker | May create / modify | Must not touch |
|---|---|---|
| A | `scripts/prepare_fast_cache.py` (new), `road_perception/augmentations.py`, `tests/test_cn_augmentations.py` (new) | everything else |
| B | `road_perception/{contracts,model,losses,datasets,recognizer}.py`, `tests/test_dual_channel_decoupling.py` (new) | `augmentations.py`, `train_road_perception.py`, `road_perception_studio.py` |
| C | `scripts/plot_training_curves.py`, `scripts/road_perception_studio.py`, `启动训练总览面板.vbs` (new), `tests/test_training_dashboard.py` (new) | `road_perception/*`, `train_road_perception.py`, `m5_training_view.py`, existing `.vbs` |
| D | `scripts/train_road_perception.py` | A/B/C files (read-only) |

**A/B parallel rule (ruling #6):** B does **not** pass `symbol=` into the
augmentor and does **not** wrap the call in `try/except TypeError`. B's
`FastCacheDataset` is tested with `augmentor=None`. D wires the fifth argument
at merge time.

## §4. Protected files (absolute)

`beamng_autopilot/vision/seg_losses.py`, `scripts/m5_train_seg.py`,
`tests/test_seg_loss_band_weight.py`, every existing `docs/T16_*.md`, plus
`logs/`, `weights/`, `data/`.

## §5. Order of execution (per the scheduling instruction)

1. A / B / C run in parallel. **No real training starts.**
2. **C is delivered first and verified against the 13 existing
   `train_history.json` files** — the dashboard must render real curves before
   any training exists. User inspects `http://localhost:7866/#training`.
3. D merges and runs `--epochs 2` as a live-smoke: epoch 1 must atomically
   write `status="running"`, and the panel's 10 s poll must pick it up.
4. **Only after the user approves** does the full CN-Road-V1 run start.

## §6. Result reporting rules

- Every gate above is reported as measured, per domain, never as a pooled
  single number.
- `symbol_iou` is reported as a number with no pass/fail label.
- `offroad_fp` is measured by the external harness after training; if that step
  fails, it is UNKNOWN, not zero.
- Any Worker that deviates from this contract records the deviation here in §7
  before merge.
- Failure logs, aborted runs and quarantine artifacts are kept.

## §7. Deviations (append-only, after freeze)

### D1. Ruling C's "同起点" premise does not hold (found at dispatch time)

Ruling C said: not passing `--stage6-source` reuses the ImageNet `mit-b2`
init, so CN-Road-V1 starts from the same point as Stage 8.

Measured, both paths:

| | source | evidence |
|---|---|---|
| Stage 8 actually used | `nvidia/mit-b2` (ImageNet), sha256 `4500b566…` | `stage8_realfull_s43/train_history.json` → `stage6_provenance.source` |
| Omitting `--stage6-source` loads | **Cityscapes** 19-class fine-tuned encoder | `data/real_datasets/pretrained_segformer_b2/config.json` → `id2label` = road/sidewalk/building/… |

`model.py:123` prefers `_LOCAL_SEGFORMER_DIR` whenever `config.json` is present,
and that bundle is the Cityscapes fine-tune, not ImageNet. So the bypass in
C12 gives a **Cityscapes** start, not an ImageNet one.

This is functionally fine (both are real pretrained encoders, neither is random
init) but it invalidates the "same starting point as Stage 8" claim. Stage 6
already measured Cityscapes−ImageNet as INCONCLUSIVE in all four cells, so the
difference may not matter numerically — but it must not be described as
identical.

Two ways to actually get the ImageNet start, both requiring a decision:

- **D1-a (no code change)**: pass `--stage6-source imagenet --stage6-weight
  I:/projects/tmp_stage3p/stage6_imagenet_source_3bb39e/pytorch_model.bin` and
  accept the whitelist's fixed config (30 epochs / 448x448 / batch 8 /
  lr 3.5e-4). Same encoder and same hyper-parameters as Stage 8.
- **D1-b (small change)**: add a `--pretrained-dir` flag so
  `_LOCAL_SEGFORMER_DIR` can point at the ImageNet bundle without touching the
  Stage 6/8 whitelist. Costs one Worker-D change and a new test.

Status at dispatch: **undecided**. Workers A/B/C are unaffected by this (none
of them touch the init path). Decision needed before Worker D starts training.

### D1 decision: D1-b via `--init-imagenet-weight` (no `model.py` change)

Chosen: reuse the already-verified path instead of adding a `--pretrained-dir`
to `model.py`, which Worker B is editing.

Implementation, all inside `scripts/train_road_perception.py` (Worker D's own
file):

1. New optional flag `--init-imagenet-weight <path>`.
2. When it is passed and `--stage6-source` is **not**: build the model with
   `pretrained=False, segformer_config=_stage6_config()`
   (`train_road_perception.py:536-540` already does this whenever `stage6` is
   true, so the config branch exists and is exercised by the 15 historical
   arms).
3. Then call `_stage6_load(model, "imagenet", Path(args.init_imagenet_weight))`
   — the same function, the same SHA-256 check
   (`4500b5665471b593e6757e15bcca5034f433fe3902fe8ec2b7230774a57f264f`), the
   same HuggingFace-key conversion → the encoder ends up **bit-identical** to
   Stage 8's initial encoder.
4. `--stage6-source` and `--init-imagenet-weight` are mutually exclusive; passing
   both is an argument error.
5. The Stage 6/8 whitelist at `:462-487` is **not touched**. This flag is a new
   path that bypasses it by not setting `stage6 = True` for the whitelist check.

**Watch-out for D**: the provenance block (`:546-575+`) reads
`multi_ds.entries[0][1]` and `val_loaders[0][1].dataset` to record the split.
That block currently only runs when `stage6` is true. When using
`--init-imagenet-weight` the same provenance is wanted, so either reuse the
block or write an equivalent one — but do not let it silently record an empty
split. If the fast cache changes the dataset class, verify
`_ds_rows` still resolves the stems.

Evidence the path is sound: the ImageNet bundle is on disk at
`I:/projects/tmp_stage3p/stage6_imagenet_source_3bb39e/pytorch_model.bin`
(98,978,917 bytes) with a `config.json` whose SHA-matched weights Stage 8
recorded.

### D2. Worker A: `portrait_9x16_p` consumes the main rng on landscape input

`colored_pavement_p` and `whiten_p` derive an independent seed from the caller's
rng **without advancing it** (`augmentations.py:68-70`, `_seed_from_state`), so a
0-vs-p arm pair sees a bit-identical stream. `portrait_9x16_p` does not:
`augmentations.py:250-251` reads

```python
if self.portrait_9x16_p > 0.0 and rgb.shape[1] > rgb.shape[0] \
        and rng.random() < self.portrait_9x16_p:
```

Measured, two arms `p=0.0` vs `p=0.5`, same seed 7, 128x128 output:

| input | rng state identical after call | output pixels identical |
|---|---|---|
| landscape 320x180 | **False** | **False** |
| portrait 180x320 | True | True |

So the short-circuit is exact for portrait images (no draw is taken) but a
landscape image with `p=0` and one with `p>0` diverge from the first draw
onward. The docstring at `:248-249` claims "竖图先短路，连概率判定都不抽随机数"
which is true, but the implication that the flag is rng-neutral is not.

Severity: **low, and currently zero impact.** Both new flags default to `0.0`
and no production call site (`grep` over the repo excluding
`augmentations.py` and its own tests) sets either one. The CN-Road-V1 arms in
§2 do not enable them. Recording it rather than fixing it, because a fix would
change the rng stream of the `whiten_p` arm that already ran, and that arm's
results would then not be reproducible.

If a later round wants a paired `portrait_9x16_p` arm, the draw must move
inside `_portrait_crop` behind the orientation test, or be derived with
`_seed_from_state` like the other two.

### D3. Worker C: out-of-contract `_load_recognizer_tolerant()` bridge in the studio

Worker C's whitelist (§3) allowed `scripts/road_perception_studio.py` but its
brief did not include touching weights loading. While C was working, Worker B
landed `symbol_head` in `model.py` (C6) but C4's tolerant-loading path was not
yet in `recognizer.py`, so **every Stage 4-8 checkpoint failed `load_state_dict`
and the studio could not start at all**.

C added a local `_load_recognizer_tolerant()` helper inside the studio to
restore startup. That was the right call under the circumstances — the
alternative was a studio that does not run — but it duplicates C4's logic in
the wrong module. Once `recognizer.py` carries the C4 path, the studio helper
should degrade to a pass-through; if it does not, it is dead code that will
silently diverge from the real loader.

C also replaced builtin `hash()` with `sha1` for Matplotlib export filenames,
because `PYTHONHASHSEED` randomisation made the names irreproducible between
processes. Accepted: reproducible filenames are required for the export tests.

Both are recorded here per §6. Verify at merge (Worker D) that the studio
helper is a pass-through and delete it if so.

**Resolved 2026-11-21:** verified `recognizer.py:298-331` now implements C4, so
the studio bridge could never fire. Collapsed to a documented pass-through;
loading semantics are defined in exactly one place again. Verified by loading
all 14 real checkpoints in `data/road_perception_models/*/best.pt` through the
collapsed path: 14/14 load, each resolves its own backbone from its own
checkpoint config (`resnet18` / `segformer_b2`), all report
`_has_symbol_head=False` — correct, since none was trained with a symbol head.

### D4. C2 escalated from latent to active once C1 landed

At freeze time C2 was a latent hazard: `train_road_perception.py:205` read
`q[b, 2]` for the subclass gate, which was correct while every ds emitted a
3-wide mask. C1 changed that. **`_pack_tensors` now emits 4-wide unconditionally
whenever a symbol mask is present** (`datasets.py:263-266`), verified:

| call | qual_mask |
|---|---|
| `symbol=` passed | `(4,) [True, True, False, True]` |
| `symbol=` omitted | `(3,) [True, True, True]` |

All five dataset classes pass `symbol=`, so training today gets 4-wide. Index 2
is now `has_symbol`, not `has_subclass`. On comma10k — ruling #4, `symbol =
UNKNOWN` — the gate is **False**, so the entire subclass-IoU block at `:205-212`
is skipped: `sub_inter`/`sub_union` stay zero, `sub_macro` collapses to its
denominator, and `subclass_macro_iou` reports a wrong value on every epoch.

This is not cosmetic. `subclass_macro_iou` carries weight **0.16** in the
linear score (`:229`) and is one of the four inputs to `collapse_guard`
(`:236-241`), which multiplies and hard-zeroes. A wrong subclass term therefore
changes which epoch wins `is_best` at `:751`. A run started before C2 is fixed
would select the wrong checkpoint while printing a decreasing loss.

Severity: **blocking for training.** C2 must land before any CN-Road-V1 run.
Measured, not inferred. The `q[b, 3]` fix and the new symbol-IoU statistic
reading `q[b, 2]` are both Worker D's, plus the `pred_line | pred_symbol` fix at
`:181` so crosswalk/arrow pixels are not zeroed out of `pred_sub`.

### D5. Worker D: C2 fixed, proven by reverting it

Landed in `scripts/train_road_perception.py`:

- `:208` `pred_fg = pred_line if pred_symbol is None else (pred_line | pred_symbol)`
- `:245` `if bool(q[b, 3] if q.shape[1] >= 4 else q[b, 2]):` — the 3-wide fallback
  keeps every historical arm bit-identical.
- New symbol-IoU statistic reading `q[b, 2]` and `targets["symbol"]`, reported as
  `symbol_iou` and **deliberately excluded from `selection_score`** so Stage 8's
  formula stays byte-identical.

`tests/test_train_c2_symbol_gates.py` (4 tests). The tests were validated by
reverting both C2 edits and re-running: two of them fail on the pre-fix code
(`subclass_macro_iou` drops from 1.0 to 0.0; the symbol-head subclass pixels go
to `0.0 > 0.0`). A test that only passes on fixed code proves nothing; this pair
fails on the old code and passes on the new.

### D6. Worker D: fast-cache wiring, and the trap it avoids

`--fast-cache <dir>` + `--fast-cache-max N`. Per-domain qualification is copied
as literals with the source line cited next to each, because the online
datasets build their `SampleQualification` inside `__getitem__` and it cannot be
read from outside. A missing domain raises instead of being skipped — silently
dropping a domain would change the quota ratios and make the cached arm
incomparable to the online arm.

Two hazards found while wiring, both of which would have been silent:

1. **comma10k must not gain symbol truth from the cache.** `FastCacheDataset`
   decides "this file has symbol supervision" purely from
   `np.any(symbol != IGNORE_INDEX)`. If the cache had written a plausible
   `symbol`, comma10k would silently acquire symbol ground truth, violating
   ruling #4. Worker A's tool writes `symbol = 255` for comma10k, and the
   measurement confirms it survives the round trip: `qual_mask =
   [True, True, False, False]`, `symbol` all 255.
2. **`--fast-cache-max` below the split threshold empties the pool.** At 50
   samples with `--fast-cache-max 50` the per-domain pool fell under the 16-sample
   minimum and every domain was skipped; the builder then raised
   `快速缓存里没有任何可用域` rather than training on nothing. Message now names
   the threshold.

Verified end to end with a 300-file probe cache (50 images × 3 domains ×
train/val): `rlmd/comma10k/bdd100k_seg` → `train=42 val=8` each, quotas
`0.48/0.30/0.22`, 2 epochs trained, loss 7.0833 → 6.5334. All validation
metrics were 0.0000 because the probe arm is an untrained resnet18 at 3 steps ×
2 epochs — **that is not evidence the metric path works**, only that it runs.
The metric path is covered by the four `test_train_c2_symbol_gates.py` tests
above, which use synthetic logits so the expected value is known.

**Not run:** the full `data/fast_cache_768` build. The user chose the
50-image validation path. Any real CN-Road-V1 run must build it first.

### D7. `train_history.json` now streams, and `status` survives the reader

Written atomically (`.tmp` + `os.replace`) after every epoch, plus once with
`status="running", current_epoch=0` before the first epoch so the panel shows
activity immediately, and `status="failed"` in an `except BaseException` that
re-raises. Old files without `status` still read as `done`
(`plot_training_curves.py:214-218`).

Observed a live run through the reader: `running 0 0` → `done 4 4`. The
per-epoch `running` state exists but a 4-epoch run at 192 px finishes faster
than the 10 s poll, so the panel will show `running` on real runs, not on this
probe.



### D8. CN-Road-V1 used the 8×-small data mirror — my error, found in review

C11 recorded `data/real_datasets/{comma10k,bdd100k_seg}` as the data paths and
never discovered the larger mirror Stage 8's own provenance points at:
`data/real_datasets/stage8_realfull/{comma10k,bdd100k_seg}` with **2,400**
comma10k (vs 260) and **6,580 + 760** BDD (vs 420 + 80). CN-Road-V1's
`data/fast_cache_768` was therefore built from 260 + 420 + 650 = 1,330 samples,
not the 2,400 + 7,340 + 750 available.

That is the primary reason V1 underperforms, and it is **my** oversight, not a
property of the training config: 8× less data for the two domains that carry
road supervision, while 48% of every batch had `road=UNKNOWN` (RLMD).

V2 fixes this. Read-only verification before building (2026-11-21): both roots
use `images/` + `labels/` (not `masks/`), the comma10k palette is identical
(`[0,0,255]` in stage8 is RGB `(255,0,0)`, already handled by
`decode_comma10k_mask_rgb`), BDD `id2label.json` is present in both and
`tid` values decode to `road ∈ {0,1,2,255}` in both. Spot-decoded one sample
per root through the real decoders: clean.

### D8-b. `--real-root` is per-domain, and must print its fallbacks

`prepare_fast_cache.py` had `DATASET_ROOTS` hard-coded to the small roots, so
the big mirror was unreachable. Added `--real-root`. The override is
**per-domain**: `stage8_realfull/` has no `rlmd`, so `rlmd` falls back to the
default root and prints one line each time. Silent fallback would erase "which
copy of the data was used" from the log.

### D8-c. 6 BDD pairs are transposed and are quarantined, not repaired

`collect_tasks` finds 6,580 + 760 BDD pairs; `build_task` wrote 6,576 + 758.
The 6 missing are **landscape labels paired with portrait images** — e.g.
`3d581db5-2564fb7e.jpg` is `(1280, 720)` while its `_train_id.png` is
`(720, 1280)`. `decode_bdd100k_sample` raises `SampleDecodeError` on the shape
mismatch, which is correct.

**Not repaired.** Transposing the label to make the count round up would be
fabricating supervision; the transpose is not known to be the right alignment
for these frames. They are recorded here as quarantined: 6 / 7,340 = 0.08%.

Note the online `BDD100KSegDataset` path does **not** shape-check at all
(`datasets.py:499-508`), so `_downscale_for_cache` would silently squash such a
label to the image's aspect ratio. The cache builder is stricter than the
online path here, which means a V2 cache-arm result and an online-arm result
would differ on these 6 frames if they ever appeared in validation. They do not
appear in the v2 cache, and the online arm is not part of this round.

### D8-d. `--fast-cache-max` was broken; `_split` read `.samples` off a Subset

`_split` took `samples = getattr(ds_all, "samples", [])`, but when
`--fast-cache-max` is set `ds_all` is a `torch.utils.data.Subset`, which has no
`samples` attribute. `n` was therefore 0 for every domain, every domain printed
`only <N> samples, skipped (need >= 16 to split train/val)` with `N > 16`, and
the function raised `快速缓存里没有任何可用域`.

Fixed by passing `samples` in explicitly (clipped to `max_samples`) and
slicing `samples[:keep]` alongside the Subset. `tests/test_train_domain_quotas.py::test_fast_cache_max_subsets_still_get_split`
covers the end-to-end path against the real v2 cache.

### D8-e. `--domain-quotas`, because the V2 quotas were unreachable from code

`_build_fast_cache_datasets` hard-coded `real_only` to `0.48/0.30/0.22`. The
V2 ruling is `real_comma 0.45 / real_bdd 0.35 / real_rlmd 0.20`, so "run V2 as
specified" was impossible without a code change.

Quota resolution is now a pure function, `_resolve_domain_quotas`, with this
precedence:

1. mode default (`joint_cq` 0.38/0.24/0.16, `real_only` 0.48/0.30/0.22)
2. `compliant_only` defaults (`0.65/0.35/0.0`)
3. explicit `--domain-quotas` override
4. `compliant_only` licence guard, **last**: rejects `real_rlmd > 0` and forces
   it to 0. RLMD has no rights-holder instrument, so no flag may add it back.
5. clip to domains actually present, then renormalise

Step 2 must come **before** step 3. My first version had it after, which meant
`compliant_only` silently overwrote an explicit 0.5/0.5 to 0.65/0.35. Caught by
`test_compliant_only_wins_over_override_for_the_other_domains`.

Verified against the real v2 cache: `build_datasets_for_mode(..., domain_quotas={"real_comma":0.45,"real_bdd":0.35,"real_rlmd":0.20})`
→ `quotas={'real_rlmd': 0.2, 'real_comma': 0.45, 'real_bdd': 0.35}`, three
internal val loaders, and per-domain qualification matches C13 exactly
(`rlmd [F,T,T,T] road=UNKNOWN`; `comma10k [T,T,F,F] symbol/sub=IGNORE`;
`bdd100k [T,T,T,T]`).

### D8-f. V2 cache inventory (built 2026-11-21)

| domain | train npz | val npz | note |
|---|---|---|---|
| comma10k | 2,400 | 0 | Stage 8 has no `val/` split dir; the builder slices 12% internally |
| bdd100k_seg | 6,576 | 758 | 4 + 2 transposed pairs quarantined (D8-c) |
| rlmd | 650 | 100 | default root; `stage8_realfull` has no rlmd |
| **total** | **9,626** | **858** | 10,484 files, 0 zero-byte, 0 `.part` residue |

V1 for comparison: **1,330** train npz (260 comma10k + 420 bdd100k + 650 rlmd)
and 240 val. The two road-supervised domains go 680 → 8,976 train npz,
**13.2×**. V1's cache also had real `val/` dirs for comma10k and BDD (60 + 80);
V2 has none for comma10k because the Stage 8 mirror has no `val/` dir, so both
arms split 12% internally from `train/` — same code path, different directory
layout.

### D8-g. `eval_bdd100k_suite` crashed the whole run on one bad pair

Discovered when smoke-testing the external evaluator against Stage 8's own
checkpoint: the suite raised

```
ValueError: operands could not be broadcast together with shapes (1280,720) (720,1280)
```

on the transposed BDD pairs (D8-c). A single bad pair aborted the **entire**
evaluation, so no arm could produce a JSON at all — and Stage 8 was only ever
evaluated successfully because it happened not to hit one of these (they are in
`val`, 2/760, and the suite is order-independent, so Stage 8 *would* have hit
them; it presumably never ran this exact suite on this exact directory).

Fixed by shape-checking before decode and quarantining: the suite now reports
`n_frames` (evaluated), `n_pairs_found`, `n_quarantined_shape_mismatch`, and the
first 50 `quarantined_stems`. Nothing is silently dropped — a shrinking
`n_frames` is visible in the JSON.

Checked the other two suites for the same defect: comma10k holdout 200/200 and
RLMD val 100/100 pairs are all shape-consistent, so no change was needed there.

### D8-h. External evaluator smoke test — the ruler is calibrated

`scripts/eval_cn_road_v1v2.py` reuses `eval_comma10k_suite`,
`eval_bdd100k_suite`, `eval_rlmd_suite` and `_CQRunner` **verbatim** from
`eval_cross_domain.py`; no metric logic is duplicated. Run against Stage 8 with
`--eval-long-side 768`:

| gate | value | verdict |
|---|---|---|
| comma line IoU | 0.4828 | PASS (≥ 0.47) |
| comma night line IoU | 0.4905 | PASS (≥ 0.47) |
| BDD road IoU | 0.9229 | PASS (≥ 0.90) |
| offroad line FP rate | 1.23e-4 | PASS (≤ 2.0e-4) |
| RLMD val line IoU | 0.0176 | not a gate |

Stage 8 passes all four gates on its own checkpoint, which is the required
sanity check: if the harness reported FAIL for the arm the gates were frozen
against, the harness would be wrong, not the model.

RLMD 0.0176 is *expected* for Stage 8: it was trained `--compliant-only`, so it
never saw RLMD. V1 and V2 both train on RLMD, so this number is where their
advantage will show — and it is explicitly **not** a gate.

### D8-i. The empty-line-rate gate was declared but never scored

§2 froze **five** gates. `scripts/eval_cn_road_v1v2.py` declared all five in
`GATES`, but `_gate_row()` only ever computed four: `empty_line_rate_max` was
never read, and `eval_comma10k_suite()` never counted empty frames. So on every
run of §8 and §9 the result contained four verdicts, and the missing one was
neither PASS nor FAIL — it was **absent**, which reads identically to "no
problem" in a summary table.

This is the same class of defect as an unasserted test: the gate existed on
paper and could never fail. It was found while re-reading `_gate_row` to check
its UNKNOWN handling, not by any test.

Fix, in three parts:

1. `eval_comma10k_suite()` now counts per frame whether GT has any marking
   pixel and, among those frames, whether the prediction is entirely empty.
   The denominator is **GT-positive frames only** — frames whose GT is blank
   score nothing for predicting blank, and including them would dilute the gate
   into "what fraction of frames have no markings".
2. `_gate_row()` emits `empty_line_rate` and `empty_line_rate_gate`, using the
   same `judge()` path as the other four (so UNKNOWN on `n_gt_line_frames == 0`,
   and ≤ boundary counts as PASS).
3. Both the per-arm log line and the gate-summary table now print it, so it
   cannot silently disappear from the human-readable output either.

`tests/test_eval_gates_empty_line.py` (11 tests) pins the mapping
`GATES → verdict key` **explicitly** rather than deriving it from key names —
the first version of that test derived `line_iou_gate` from `line_iou_min` and
would have reported a phantom gap. It also asserts that adding a key to `GATES`
without a corresponding verdict fails the test, which is what makes the
regression non-repeatable.

Re-run of all three arms with the fifth gate live (`cn_road_v1v2_vs_stage8_c5rev.json`):

| arm | line | night | empty_line | bdd_road | offroad_fp |
|---|---|---|---|---|---|
| CN-Road-V1 | 0.3566 FAIL | 0.4331 FAIL | 0.0169 **PASS** | 0.8861 FAIL | 9.7e-5 PASS |
| CN-Road-V2 | 0.2558 FAIL | 0.3922 FAIL | 0.0337 **PASS** | 0.9123 PASS | 8.5e-5 PASS |
| Stage-8 | 0.4828 PASS | 0.4905 PASS | 0.0225 **PASS** | 0.9229 PASS | 1.23e-4 PASS |

All three arms clear the fifth gate, so **the V2 verdict does not change**:
three of five PASS, with line and night-line failing. The gate was still worth
restoring, because it measures something pixel-pooled IoU structurally cannot:
whether the model goes *silent* on individual frames. Pooling 200 frames means
one dead frame contributes a tiny error to the IoU and is invisible, while the
things a planner consumes are per-frame. V2 loses 6 of 178 GT-positive frames
to empty output (3.4%), Stage 8 loses 4 (2.2%), V1 loses 3 (1.7%) — all under
the 5% limit, but the ranking is the opposite of the IoU ranking, which is the
point of having two gates instead of one.

## §8. CN-Road-V2 result (2026-11-22) — and a defect the three-way eval exposed

### 8.1 Internal val (training's own selection metric)

`cn_road_v2_s43` finished 30/30 in 5,289 s. Best by `selection_score` is
epoch 29, `best.pt` written.

| metric | CN-Road-V1 (ep 17) | CN-Road-V2 (ep 29) | delta |
|---|---|---|---|
| road_iou | 0.8615 | **0.8882** | +0.0267 |
| line_iou | 0.4677 | **0.5508** | **+0.0831 (+17.8%)** |
| line_precision | 0.6736 | **0.7088** | +0.0352 |
| subclass_macro_iou | 0.2435 | 0.2186 | −0.0249 |
| empty_line_rate | 0.0189 | 0.0211 | +0.0022 |
| selection_score | 0.3932 | **0.4534** | **+0.0602** |

The quota change did what it was supposed to do: line IoU up 17.8% and road IoU
up 2.7pp. `subclass_macro_iou` fell 10% — expected, because comma10k is now 45%
of the batch and comma10k's subclass channel is `UNKNOWN` (ruling #4), so a
larger share of each batch contributes nothing to that metric.

### 8.2 External sealed eval — the first run looked like a catastrophe

`scripts/eval_cn_road_v1v2.py`, frozen gates, 200 comma10k holdout frames
(100 night), 758 BDD val frames, 100 RLMD val frames:

| arm | comma line | night | BDD road | offroad_fp |
|---|---|---|---|---|
| CN-Road-V1 | 0.0694 FAIL | 0.1442 FAIL | 0.8861 FAIL | 9.1e-4 FAIL |
| CN-Road-V2 | 0.0712 FAIL | 0.1501 FAIL | 0.9123 PASS | 5.4e-3 FAIL |
| Stage-8 | 0.4828 PASS | 0.4905 PASS | 0.9229 PASS | 1.2e-4 PASS |

V1 and V2 have internal `line_iou` of 0.4677 / 0.5508 but external 0.0694 /
0.0712 — a 7× discrepancy on the same metric name. That is too large to be a
model difference, so I stopped and diagnosed it instead of reporting it.

### 8.3 Root cause: the symbol head saturates on comma10k, and `l_prob` is a union

`recognizer.py:398-400` (contract C5) fuses the two heads before anything else
sees the probabilities:

```python
if lane_prob is not None and sym_prob is not None:
    fg = torch.maximum(l_prob[:, 1], sym_prob[:, 1])
    l_prob = torch.stack([1.0 - fg, fg], dim=1)
```

That is deliberate and pre-existing: zebra crossings / stop lines / arrows live
on the symbol head, and downstream `l_prob[1]` has to see them. It is **not** an
evaluator artefact, so it cannot be removed to make a number look better.

Measured fraction of pixels above 0.54, per domain, per head (12 frames each,
768×768):

| arm | domain | symbol_frac | line_frac |
|---|---|---|---|
| V1 | rlmd (trained) | 0.0061 | 0.0128 |
| V1 | bdd (trained) | 0.0319 | 0.0121 |
| V1 | **comma** | **0.8035** | 0.0051 |
| V2 | rlmd (trained) | 0.0078 | 0.0144 |
| V2 | bdd (trained) | **0.0012** | 0.0013 |
| V2 | **comma** | **0.7698** | 0.0054 |
| S8 | any | no symbol head at all | — |

On comma10k the symbol head calls 77-80% of pixels foreground while the line
head calls 0.5%. comma10k's `symbol` channel is `IGNORE_INDEX` (ruling #4), so
the symbol head **never received a single negative example on comma textures** —
it never learned "comma pavement is not a zebra". The union then floods the line
mask, and since comma's GT has real line pixels, `tp` stays tiny while `fp`
explodes.

V2's symbol head is 27× quieter than V1's on BDD (0.0012 vs 0.0319) but that
does not help on comma, which is the domain that carries the line gate.

### 8.4 The line head itself is fine — and V2's is the best of the three

Isolating the heads (thresholds fixed at the frozen 0.54/0.45, 200 comma
holdout frames, 768×768):

| measurement | V1 | V2 | Stage-8 |
|---|---|---|---|
| line head only, comma line IoU | 0.5757 | **0.6484** | 0.4828 |
| symbol head only, comma line IoU | 0.0024 | 0.0012 | n/a |
| deployed union (C5), comma line IoU | 0.0049 | 0.0049 | 0.4828 |

**V2's line head beats Stage 8's by 0.166 absolute on the sealed holdout.** The
0.07 in §8.2 is the C5 union projected through a symbol head that was never
trained against comma negatives.

BDD, same protocol (200 frames), showing the symbol head is not uniformly bad:

| arm | road_iou | offroad_fp (union) | offroad_fp (line head) |
|---|---|---|---|
| V1 | 0.8586 | 5.7e-3 | 8.9e-5 |
| V2 | 0.8768 | **0.0** | 0.0 |
| Stage-8 | 0.9058 | 1.3e-2 | 0.0 |

On BDD the symbol head is harmless for V2 and actively harmful for Stage 8's
union (`1.3e-2` vs `0.0`), which is the opposite direction from comma — more
evidence this is a per-domain calibration defect, not a global one.

### 8.5 What this means for the gates — no gate is moved

§2 is frozen and stayed frozen. Under the **deployed** union semantics, V2 fails
the comma line, night and offroad_fp gates, and passes BDD road. That is the
honest result and it is what gets reported.

I am **not** re-scoring V2 with the line head to claim a pass: choosing the
scoring rule after seeing the numbers is exactly the move the prereg exists to
prevent. The head isolation in §8.4 is a *diagnosis*, labelled as such.

### 8.6 Defect ticket: symbol head has no comma10k negatives

`CN-Road-V2` is not promoted (standing rule: 不擅自晋级模型). The blocking defect
is in the **data contract**, not in V2's training run:

* comma10k sets `symbol = IGNORE_INDEX` (ruling #4, `datasets.py:606`).
* BDD sets symbol `0` on `tid 2..18` and `IGNORE_INDEX` on `tid 0..1` (ruling #5).
* So on any pavement-heavy real image the symbol head has seen almost no
  negatives, and C5's `max()` makes it the line mask.

Candidate fixes, none applied in this round (each needs its own prereg):

1. Give the symbol head explicit comma10k negatives. comma10k has no symbol
   truth, but `tid`/palette regions that are provably not markings (sky,
   vegetation, hood) could be masked in as `0`. Needs a ruling, because that is
   new supervision on a dataset whose symbol channel was ruled UNKNOWN.
2. Emit line and symbol separately from the recognizer and let the consumer
   decide; keep C5's union only where the symbol head is calibrated.
3. Gate C5's union on the symbol head's own confidence on the frame (e.g. skip
   the union when symbol_frac > some bound). Cheap, but it is a post-hoc
   heuristic on a deployed path — needs its own measurement.

Option 1 is the only one that fixes the cause rather than masking it.

### 8.7 Unresolved / UNKNOWN

* **The 3 real photos the user asked for.** No originals exist anywhere in the
  repo. `data/road_perception_eval/gallery/compare_real_*.png` are 3-panel
  composites built from **dataset** frames (`eval_cross_domain.py:382-440` reads
  comma10k val and RLMD val), not user photographs. **UNKNOWN — blocked on the
  user supplying paths.**
* RLMD val line IoU is `0.4715` for V2 vs `0.0176` for Stage 8. That is a real
  and large advantage (Stage 8 never trained on RLMD by design), but RLMD val is
  an **internal** split, not a sealed holdout, and RLMD has no rights-holder
  instrument. Reported, not gated, not promotable.

### 8.8 Correction to §8.3/§8.6: C5 is new this round, and both runs predate it

Checked before finalising, and it changes the framing:

* `git show HEAD:road_perception/recognizer.py` has **no** `torch.maximum` and
  `_forward_probs` returns **four** values with `l_prob` as the pure line head.
  The symbol-head fusion (C5) is part of this round's **uncommitted** changes.
* `recognizer.py` mtime is `2026-11-21T18:11`.
* `cn_road_v1_s43` finished `2026-11-21T13:50Z`; `cn_road_v2_s43` finished
  `2026-11-21T16:22Z`. **Both trained before C5 landed.**

So for both runs, training-time validation used the pure line head, while the
external eval goes through C5's union. That is a train/eval **pipeline
mismatch introduced by this round's own work**, not a property of V1 or V2 as
trained.

What survives from §8.3 unchanged: the measurements. On comma10k the symbol head
fires on 77-80% of pixels while the line head fires on 0.5%; §8.4's head
isolation still shows V2's line head at 0.6484 vs Stage 8's 0.4828.

What changes: the defect is **in the round's C5 wiring**, and it is one I
shipped. Stage 8 is unaffected only because its checkpoint has no symbol head, so
`_has_symbol_head` is False and the union is skipped — Stage 8 accidentally
bypasses a bug that every new dual-head checkpoint walks straight into.

This also means §8.2's table is not a fair three-way comparison as it stands:
Stage 8 is scored on the line head, V1/V2 on the union. The honest statement is
"under the deployed C5 path, V1 and V2 fail; measured on their line heads alone,
V2 leads Stage 8 by 0.166" — both halves, neither alone.

Consequence for the next round, stated plainly: C5's `max()` fusion cannot ship
as-is for comma-like domains. The blocker is the fusion, and the fix belongs in
`recognizer.py` with its own prereg, not in a re-score of these checkpoints.

## §9. C5-Rev — symbol head decoupled, with an out-of-domain saturation breaker

Ruling (2026-11-22, user): adopt **option ② (separate outputs) + option ③
(per-frame `symbol_frac > 0.35` breaker)**. Do not retrain. Re-run the full
external sealed eval under the new deployed path first; decide on V3 only after
looking at the three real photos.

### 9.1 What changed

`road_perception/recognizer.py`

* `_forward_probs` no longer computes `max(line_fg, symbol_fg)`. `l_prob` is the
  pure `line_head` distribution again, so `ent_l` and every existing consumer of
  `l_prob[1]` see the line head only. Four-value legacy return is untouched.
* New `_fuse_symbol_head()` decides per frame:
  - no symbol head → `(fuse=False, frac=0.0, saturated=False)`, bit-identical to
    pre-C5 behaviour;
  - `symbol_frac > symbol_saturation_frac` → `fuse=False`, `saturated=True`;
  - otherwise → `fuse=True`, `frac` reported.
  `symbol_frac` is counted with the same `line_prob_threshold` the decoder uses,
  so the reported number and the thing that gets decoded can never disagree.
* `recognize()` applies the fusion **after** the breaker decision, and on a
  saturated frame raises uncertainty to `uncertainty_gate`, which makes
  `unknown_mask` cover the frame. A saturated symbol head is not silently
  ignored — it is marked "this frame's symbol channel is out of distribution".
* `meta` now always carries `symbol_fused`, `symbol_frac`, `symbol_saturated`,
  `symbol_saturation_frac`. Without these, the same `line_iou` number means
  different things on different frames.

`road_perception/contracts.py`

* `RoadPerceptionConfig.symbol_saturation_frac: float = 0.35`. A config field,
  not a constant, so the threshold is recorded with every run and can be varied
  in a future arm.

### 9.2 Why the breaker is needed at all, given the heads are now separate

Because "separate" alone is not sufficient for the deployed output: `line_mask`
must still contain zebra crossings and stop lines, which live on the symbol head
(contract C3/C5). Dropping the fusion entirely would silently delete them from
the deployed mask. So fusion stays, but only on frames where the symbol head is
demonstrably in distribution.

The 0.35 threshold comes from measurement, not taste: on comma10k (symbol
channel = `IGNORE_INDEX`, ruling #4) the symbol head fires on 77-80% of pixels;
on RLMD and BDD, where it saw truth, it fires on 0.6-3%. 0.35 sits in the empty
gap between those populations with ~2× margin on both sides.

### 9.3 Tests updated, not deleted

`tests/test_dual_channel_decoupling.py`:

* `test_legacy_fusion_keeps_two_channel_line_prob` → replaced by
  `test_forward_probs_keeps_line_head_unfused`. It now asserts `l_prob[1] ==
  lane_prob[1]` **and** that `l_prob[1] != max(line, symbol)`, so a reintroduced
  fusion fails immediately instead of quietly reverting the ruling.
* Four new tests: fusion happens below the threshold; a saturated head is not
  fused, the frame is marked unknown, and the line channel stays thin; a legacy
  (no symbol head) checkpoint never fuses and reports `frac=0.0`; the threshold
  is read from config.

Two construction traps hit while writing these, both worth recording because
they would otherwise produce tests that pass for the wrong reason:

1. A black input image hits `_decode_pixel_masks`' `extreme_blind` gate
   (`gray <= 4`), which blanks `road_mask`, which then clips `line_mask` to
   nothing. The fusion test would "pass" by measuring an empty mask. Fixed by
   using mid-gray input.
2. `RoadRecognizer(config=...)` without a checkpoint always has a symbol head,
   so `_has_symbol_head` is `True`. The "no symbol head" test must go through
   the real legacy-load path (`_dummy_ckpt(drop_symbol=True)`).

Result: 53 tests across five files, all passing. `m5_debt_meter.py --check`: OK.

### 9.4 First C5-Rev implementation was wrong twice — both caught by re-running the eval

**Bug 1: the breaker killed the line mask it was supposed to protect.**

I raised `unc_s` to `uncertainty_gate` on a saturated frame. But
`_decode_pixel_masks` computes
`line_mask = (line_prob >= thr) & ~unknown_mask`, and `unknown_mask` is built
from `unc_s`. Raising it globally made `unknown_mask` cover the frame, so
`line_mask` came out **completely empty**. Measured on the holdout:

```
00013_e_... sat=True frac=0.938 unknown_frac=1.0000 line_px=0
00107_e_... sat=True frac=0.937 unknown_frac=1.0000 line_px=0
```

The external eval then reported V2 `line=0.0139`, *worse* than the union it
replaced (0.0712) — the "fix" had made things worse, and only the re-run
showed it.

Fixed by separating the two uses of uncertainty: decoding keeps the original
`unc_s`, and only the **reported** `uncertainty_map` is raised. A saturated
frame is marked, not blanked. After the fix: `unknown_frac` 0.19 / 0.04,
`line_px` 642 / 3485.

**Bug 2: my own head-isolation numbers in §8.4 were measured on the wrong grid.**

§8.4 reported "V2 line head = 0.6484 vs Stage 8 = 0.4828" by comparing a
prediction made at 480×768 against GT left at 1208×1928. That is not a valid
comparison and the 0.6484 figure is **withdrawn**.

Re-measured properly — prediction upsampled to original size, GT at original
size, i.e. exactly what `eval_comma10k_suite` does (`predict_masks(rgb)` then
compare at `rgb.shape`), over all 200 holdout frames:

| arm | line_mask IoU @ original res | tp | fp | fn |
|---|---|---|---|---|
| CN-Road-V1 | 0.3566 | 659,553 | 689,035 | 500,926 |
| CN-Road-V2 | **0.2558** | 726,767 | 1,680,847 | 433,712 |
| Stage-8 | **0.4828** | 748,962 | 390,914 | 411,517 |

So under C5-Rev, V2's line channel is 0.2558, not 0.6484. Stage 8 still leads.
My §8.4 claim that "V2's line head beats Stage 8 by 0.166" does not survive
correct measurement and is retracted here rather than left standing.

Full five-gate result under the new deployment path, after the empty-line gate
was restored (D8-i). All three arms, same frames, same runner:

| arm | line (≥0.47) | night (≥0.47) | empty_line (≤0.05) | bdd_road (≥0.90) | offroad_fp (≤2e-4) | RLMD val (no gate) |
|---|---|---|---|---|---|---|
| CN-Road-V1 | 0.3566 FAIL | 0.4331 FAIL | 0.0169 PASS | 0.8861 FAIL | 9.7e-5 PASS | 0.4170 |
| CN-Road-V2 | 0.2558 FAIL | 0.3922 FAIL | 0.0337 PASS | 0.9123 PASS | 8.5e-5 PASS | 0.4714 |
| Stage-8 | 0.4828 PASS | 0.4905 PASS | 0.0225 PASS | 0.9229 PASS | 1.23e-4 PASS | 0.0176 |

**V2 does not pass all gates.** Three of five pass, and the two that fail are
the two that matter most for lane keeping (line and night-line IoU). Against
V1, V2 traded line IoU *down* 0.10 and night down 0.04 in exchange for BDD road
up 0.026 (0.8861 → 0.9123, which is what crosses that gate) and RLMD val up
0.054. So V2's one gate win is real but narrow: it is the only arm that got BDD
road over 0.90, and it did so at a line-IoU cost 4× larger than the road gain.
A gate that was already failing for V1 is now barely passing, while the gate
that matters for the product got much worse. RLMD is explicitly not a gate.

Stage 8 passes all five on its own checkpoint, so the harness is still
calibrated in the sense of D8-h.

### 9.5 The breaker fires on 197-198 of 200 frames, so it is not a fallback — it is the path

Measured per-frame `symbol_saturated` on the comma holdout:

| arm | frames saturated | frames fused |
|---|---|---|
| CN-Road-V1 | 198 / 200 | 2 |
| CN-Road-V2 | 197 / 200 | 3 |

So on comma-like scenes C5-Rev is, in practice, "use the line head only", with
a 1-2 frame exception. That is the expected consequence of ruling #4 (comma10k
symbol = `IGNORE_INDEX`): the symbol head was never taught what comma pavement
is *not*, so it is out of distribution on essentially every such frame. The
breaker is doing its job; the underlying defect from §8.6 (no comma negatives
for the symbol head) is unchanged and still the thing that would need fixing
for the symbol head to be usable on this domain.

Also observed while checking: the symbol head is unstable frame-to-frame on the
same scene — for `00013_e` / `00013_f` (adjacent stereo pair, same timestamp)
`symbol_frac` is 0.938 vs 0.266. A single global threshold happens to separate
them here, but that instability is itself evidence the head is guessing on this
domain, and it is why the merged path cannot be trusted even below the
threshold.

### 9.6 The three photos are not clean inputs — and what they still prove

Checked the files before drawing any conclusion from them:

* `media_1795250700196_*.jpg` is a **screenshot of the studio UI** (left sidebar:
  "点击或拖拽任意道路图片", model selector showing `Stage8-RoadV1`). The photo
  occupies `x 285..1000, y 110..1020`; the crop is saved as
  `data/training_viz/cn_road_v2_samples/photo01_cropped.png`.
* `media_1795250794270_*.jpg` and `media_1795250813723_*.jpg` have **green road
  fill and cyan lane lines baked into the pixels**. They are rendered overlays,
  not raw photographs.

So the literal numbers in `compare_summary.json` (`line_head = 0.0000` for
Stage 8 on all three) are measurements of "a model fed a pre-annotated image",
not "a model looking at a road". They cannot be quoted as real-photo results.

Injection experiment to size the contamination (40 holdout frames, overlay
synthesised to match what the screenshots contain):

| arm | clean | green fill only | green fill + cyan lines |
|---|---|---|---|
| Stage-8 | 0.4803 | 0.4766 | 0.4856 |
| CN-Road-V2 | 0.1116 | **0.4324** | 0.0932 |

Stage 8 is essentially immune (Δ ≤ 0.007). V2 swings wildly in **both**
directions — its 1.61M predicted line pixels collapse to 180k under a green
fill, then to 66k under cyan lines. That is not a stable detector being
perturbed; it is a detector whose output is dominated by low-level colour/texture
cues rather than by "this is paint on asphalt".

### 9.7 The real defect the night photo exposes: yellow markings at night

The one clean region in the night screenshot is the yellow dashed + solid line
on the left. Measured on that crop (`photo01_cropped.png`, infer 608×768):

| arm | line_prob max | p99 | mean | frac ≥ 0.54 |
|---|---|---|---|---|
| Stage-8 | 0.6046 | 0.0197 | 0.001091 | 0.000009 |
| CN-Road-V2 | 0.1720 | 0.0008 | 0.000105 | 0.000000 |

Both models fail to fire on markings that are plainly visible to a human. Stage 8
clears the 0.54 threshold on ~3 pixels out of 466k — below the 8-pixel minimum
instance size, so nothing reaches the output. V2 never reaches 0.54 at all
(max 0.1720).

This is a **shared** failure, not a V2 regression, and it is the most concrete
answer yet to "does this model work on Chinese urban roads at night": on yellow
markings, no.

Two independent causes are visible in the data:

1. **Yellow is under-represented.** Yellow lines exist in RLMD/BDD/comma10k, but
   Chinese-style wide yellow dashed separators at night, on wet asphalt, under
   sodium/LED street lighting, are a narrow slice. Both models were trained on
   `--colored-pavement-p 0.22`, which augments *pavement colour*, not *marking
   colour*.
2. **The 0.54 threshold is applied to a head that is calibrated for daytime
   white paint.** `line_prob_threshold` is a single global constant
   (`contracts.py:126`) with no per-lightness or per-hue correction, and the
   night-time `extreme_blind` gate only catches near-black (`gray <= 4`) and
   blown-out (`gray >= 253`) pixels, not dim-but-visible scenes.

### 9.8 Verdict on V3, per the ruling's own condition

The ruling was: look at the three photos, then decide whether to train V3.
The photos as supplied cannot support that decision — two are pre-annotated and
one is a UI screenshot. What they *do* show, on the only uncontaminated region,
is a failure mode that a V3 trained on the same data mix would **also** have,
because nothing in the current recipe teaches yellow-at-night.

So the answer is not "train V3 now". Three things need answering first, and each
is cheap relative to a 90-minute training run:

1. **Get one or two genuinely raw night photos with yellow markings.** The crop
   is evidence but it is 715×910 after cropping a screenshot, and it is one
   scene. A handful of raw frames would let this be measured rather than
   illustrated.
2. **Decide the yellow-marking question.** Options: (a) add a marking-colour
   augmentation (hue-shift white→yellow on markings only), which is a data
   change needing its own prereg; (b) lower/adapt `line_prob_threshold` at low
   luminance, which is a post-processing change; (c) accept the limitation and
   document it. (a) is the only one that addresses the cause, and it is much
   cheaper than a retrain-only.
3. **Fix the symbol head's comma negatives** (§8.6) if the merged path is ever to
   be usable again. Right now the breaker fires on 197-198/200 comma frames, so
   the symbol head is effectively disabled and contributes nothing.

None of the three is started. Not promoting V2; not starting V3; not changing the
thresholds or the data mix without a ruling.

## §10. Breaker re-tune, low-light diagnosis, and the V3 draft (2026-11-22, ruling #2)

Ruling: (1) treat `photo01_cropped.png` + RLMD val as the measured anchors until
raw photos arrive; (2) night yellow markings — try (b) low-light threshold first
at zero training cost, then (a) marking colour augmentation in V3, with
`--colored-pavement-p 0.0` and `--portrait-p 0.0`; (3) symbol head gets comma
negatives, and the breaker tightens 0.35 → 0.05.

Raw photos arrived during this run, which changes one conclusion from §9.7. That
correction comes first because everything else is read against it.

### 10.1 §9.7 is retracted: on genuine raw photos the yellow-at-night verdict reverses

§9.7 said "both models fail on yellow markings at night". That was measured on
`photo01_cropped.png`, a crop of a **Studio screenshot** whose green road fill
and cyan lane lines are baked into the pixels. It is not a raw photo and it was
never a valid basis for a claim about model behaviour. With six raw photos now
supplied (no overlays), the same measurement gives:

| photo | mean luma | Stage-8 `line_prob` max | Stage-8 px >=0.54 | V2 `line_prob` max | V2 px >=0.54 |
|---|---|---|---|---|---|
| A e-bike night, double yellow | 69.3 | 0.9446 | 54 | 0.9934 | **646** |
| B elevated intersection, white guides | 33.1 | **0.1261** | **0** | 0.9860 | **1015** |
| D under overpass, white solid | 47.9 | 0.9999 | 1146 | 0.9997 | 1434 line + 1012 symbol |

On photo A, V2 traces the left yellow dashed line correctly; Stage 8 emits 330
pixels of scattered noise over the whole frame. On photo B — a night
intersection with plainly visible white guide arrows and lane lines — **Stage 8
returns an all-zero line mask** (max probability 0.1261, i.e. it does not even
entertain the hypothesis), while V2 detects 1015 px.

So for these two scenes the §9.7 conclusion is **backwards**: V2 handles night
yellow markings better, and Stage 8 has a much worse night failure (total
silence on B) than anything observed in the sealed comma set.

Two caveats that must travel with this table:

1. **V2's raw-photo result is resolution-fragile.** At `infer_long_side` 768 /
   1024 / 1280, V2's photo-A count goes 646 -> 0 -> 0 and photo-B goes 1015 ->
   1684 -> 523, while Stage 8 stays 0 on B at all three. A single-resolution
   win is not a deployment property. Stage 8's photo-A count is also 54 -> 0 ->
   0. The operating point in `contracts.py` is 640, which was not swept here.
2. **Six photos are not a benchmark.** They are six scenes, chosen by hand and
   inspected after the fact. They overturn a claim that was measured on
   contaminated input; they do not establish a rate.

The honest summary: §9.7's "shared failure on yellow at night" is withdrawn;
what replaces it is "V2 detects night yellow and white markings that Stage 8
misses on these six scenes, but the V2 detection disappears at higher inference
resolution, and neither claim is a measured rate."

Also withdrawn with §9.7: the statement in §9.8 that "nothing in the current
recipe teaches yellow-at-night". That was inferred from the contaminated crop.
The raw photos show the line head does fire on yellow at night. Whether the
training recipe teaches it *well* is untested, so D10-b below is now a
hypothesis to test, not a repair for a demonstrated blindness.

### 10.2 Breaker threshold: 0.35 -> 0.05 is a large, monotone, verified gain

V2 across the whole sealed comma set, everything else held fixed:

| breaker | line IoU | night line IoU | empty_line | offroad FP | gates passed |
|---|---|---|---|---|---|
| off (1.0, never fires) | 0.0713 | 0.1503 | 0.1011 FAIL | 5.37e-3 FAIL | 1/5 |
| 0.35 (previous) | 0.2558 | 0.3922 | 0.0337 | 8.5e-5 | 3/5 |
| **0.05 (ruling)** | **0.4791** | **0.4868** | 0.0337 | 8.5e-5 | **5/5** |

Monotone in the threshold, and the magnitude is not a rounding artefact. The
mechanism is confirmed frame by frame. Exactly **3 of 200** frames have
`symbol_frac` in (0.05, 0.35], and those three carry almost all the damage:

| frame | night | `symbol_frac` | fused FP px | fused TP px | line-head-only FP px |
|---|---|---|---|---|---|
| `00013_f_...` | no | 0.2662 | **98,286** | 0 | 172 |
| `00107_f_...` | no | 0.2551 | **93,604** | 1,859 | 611 |
| `00142_f_...` | **yes** | 0.0798 | **29,506** | 4,292 | 516 |

About 221k false-positive pixels from three frames, against about 1.3k when the
symbol head is withheld. `00013_f` is the frame the ruling named; it contributes
98k FP pixels with zero true positives.

`symbol_frac` distribution, so the threshold is not chosen blind:

| domain | head supervised? | p50 | p95 | max | >0.05 | >0.35 |
|---|---|---|---|---|---|---|
| comma holdout (V2) | no (ruling #4) | 0.9406 | 0.9831 | 0.9873 | 200/200 | 197/200 |
| BDD val (V2) | yes | 0.0000 | 0.0022 | 0.0781 | 1/200 | 0/200 |
| RLMD val (V2) | yes | 0.0012 | 0.0451 | 0.0847 | 4/100 | 0/100 |
| BDD val (V1) | yes | 0.0037 | 0.0878 | 0.8339 | 20/200 | 1/200 |
| RLMD val (V1) | yes | 0.0013 | 0.0417 | 0.0921 | 4/100 | 0/100 |

Comma is saturated at a median of 94% of the frame — the breaker is not a
fallback there, it is the only reason the line channel survives at all. In-domain
cost is negligible: RLMD `crosswalk_or_stop` goes 0.4490 -> 0.4481 for V2 and
0.2621 -> 0.2618 for V1; `arrow_or_symbol` moves by 0.0001. **0.05 is safe on
this evidence.** Note V1 is the arm that pays: 20/200 BDD frames cross 0.05,
versus 1/200 for V2, so 0.05 would cost V1 real in-domain symbol recall — V1 is
not being promoted, but this is why 0.05 must be re-measured on any new arm
rather than inherited.

### 10.3 "V2 passes all five gates" does not mean "V2 is better"

At breaker 0.05, V2 clears every frozen gate. Head to head with Stage 8:

| metric | V2 | Stage-8 | winner |
|---|---|---|---|
| comma line IoU | 0.4791 | 0.4828 | Stage 8 |
| comma night line IoU | 0.4868 | 0.4905 | Stage 8 |
| empty_line rate | 0.0337 | 0.0225 | Stage 8 |
| BDD road IoU | 0.9123 | 0.9229 | Stage 8 |
| offroad line FP | **8.5e-5** | 1.23e-4 | **V2** |

V2 passes the gates by about 0.009 on line and 0.004 on night — inside the margin
by which Stage 8 leads. Passing a floor is not beating the baseline. Both numbers
belong in any status report, and the promotion decision is not mine to make.

### 10.4 Low-light threshold (option b): measured, and nearly worthless

Night frames from the sealed comma set, re-scored in memory at each threshold
with the breaker fixed at 0.05. No config default was changed.

V2, comma night (n=100), stratified by mean luma:

| subset | t=0.54 | t=0.45 | t=0.35 | t=0.25 | t=0.15 | t=0.10 |
|---|---|---|---|---|---|---|
| darkest 25 | 0.6148 | 0.6181 | 0.6209 | **0.6230** | 0.6238 | 0.6232 |
| brightest 25 | 0.6772 | 0.6784 | **0.6786** | 0.6767 | 0.6727 | 0.6677 |
| all 100 | 0.6407 | 0.6430 | **0.6447** | 0.6447 | 0.6423 | 0.6389 |

Stage-8, same frames:

| subset | t=0.54 | t=0.45 | t=0.35 | t=0.25 | t=0.15 | t=0.10 |
|---|---|---|---|---|---|---|
| darkest 25 | 0.6232 | 0.6238 | 0.6242 | **0.6244** | 0.6224 | 0.6207 |
| brightest 25 | 0.6754 | **0.6757** | 0.6755 | 0.6749 | 0.6722 | 0.6699 |
| all 100 | 0.6557 | 0.6561 | 0.6557 | 0.6547 | 0.6514 | 0.6485 |

Halving the threshold buys **+0.008 IoU at best** (V2 darkest-25, 0.6148 ->
0.6230) and costs precision elsewhere; past roughly 0.35 the curve turns over on
every subset. The reason is visible in the numbers: recall gain and precision
loss cancel. **Option (b) is not a fix.** It should not be adopted, and it is
recorded here as a measured negative so it is not re-proposed without new
evidence.

This also means the night gap is not a threshold-calibration problem. Whatever
fixes Chinese night markings has to change what the model can see, which is
option (a) and belongs in training.

### 10.5 V3 preregister draft — for approval, not started

Everything below is a proposal. No run has been launched; no cache has been
rebuilt; no augmentation code for it has been written.

**Baseline to beat.** Stage 8 on the five frozen gates *and* per-metric, not just
"5/5 PASS": line 0.4828, night 0.4905, empty 0.0225, BDD road 0.9229, FP 1.23e-4.
V2 at breaker 0.05 is the immediate predecessor (0.4791 / 0.4868 / 0.0337 /
0.9123 / 8.5e-5).

**D10-a. Turn off both colour shortcuts.**

`--colored-pavement-p 0.0 --portrait-p 0.0`. The ruling's diagnosis is that
`_apply_colored_pavement` (`augmentations.py:121`) recolours
`road==1 & line!=1 & ~rim` and leaves the `line==1` band — plus the grey asphalt
just outside its 3x3 dilation — untouched, teaching "untinted grey = marking".
This is consistent with §9.6's injection result (clean 0.1116 -> green fill only
0.4324) and with V2's low line precision (0.30 at breaker 0.35).

I have **not** independently verified that this is the only shortcut, and turning
both off removes a real domain-robustness augmentation. That is why V3 must be
run as an A/B on this specific change, not as a bundle: if V3 with both at 0.0
does not beat V2 on line precision, the diagnosis is incomplete and the
augmentation comes back with a fixed edge treatment instead.

**D10-b. Marking colour augmentation, white -> yellow.**

New augmentation, mirroring `_whiten_paint` (`augmentations.py:73`) in the
opposite direction and under the same rules:

- applies only where `line == 1` (never `> 0`: `IGNORE_INDEX=255` rot borders are
  not markings);
- uses the same 7x7 dilation band and a hue-conditioned mask so the 1-2 px
  anti-aliasing transition is recoloured too — **no un-recoloured rim**, which is
  exactly the edge shortcut that `_whiten_paint` was written to avoid;
- driven by a seed derived via `_seed_from_state`, so pairing with the baseline
  arm holds;
- updates `sub` (`SUB_SOLID_WHITE -> SUB_SOLID_YELLOW`, dashed likewise) so the
  subclass target agrees with the pixels;
- probability to be fixed in the prereg (proposal: `--marking-yellow-p 0.30`)
  and applied to both WHITE classes only, leaving existing yellow labels alone;
- must be a no-op when `line` has no white pixels, and must be tested for that.

The point is not to make yellow look like a filter; it is to stop yellow being
the one hue the line head has rarely been asked to segment under street lighting.

**D10-c. Symbol head gets comma negatives.**

This changes a qualification contract, so it is stated as such. Today comma10k's
symbol channel is `IGNORE_INDEX` (ruling #4), meaning `SampleQualification.symbol
= UNKNOWN` and the symbol head receives no gradient from comma. The proposal:

- for comma frames, set `symbol` to `MEASURED` with an **all-negative** target,
  derived only from labels where the negative is physically certain:
  `road == 0` (non-drivable background) and `line == 1` (longitudinal markings);
- pixels that are neither are left at `IGNORE_INDEX` inside the symbol target, so
  the head is never told "this is not a symbol" about pavement it has no
  evidence for;
- this is a **weakening of ruling #4**, and it is the reason it needs an explicit
  new ruling rather than being folded in silently. If approved it must be
  recorded as a ruling revision, not as an implementation detail.

I have not measured how much of each comma frame survives that intersection
(`road==0 | line==1`). If it is a small fraction, the negatives will not be
enough to fix the saturation and the whole-frame-negative variant should be
compared. That measurement is cheap and should be done before the run, not after.

**D10-d. Breaker default becomes 0.05.**

`symbol_saturation_frac: 0.35 -> 0.05` in `contracts.py`, with the tests updated
and the three leaked-frame numbers from §10.2 cited in the comment. Caveat
carried forward: V1 loses 20/200 BDD frames at 0.05, so this default is tuned for
the V2/V3 lineage, not universal.

**D10-e. One change per arm.**

The three changes above are independent hypotheses with different failure modes.
The prereg should enumerate the arms explicitly (e.g. V3a = D10-a only;
V3b = D10-a + D10-b; V3c = V3b + D10-c) and fix the selection metric *before*
any run, using the existing score `0.48*line_iou + 0.14*line_prec +
0.22*road_iou + 0.16*sub_macro` plus the collapse guard. Bundling all three into
one run would make it impossible to attribute a win or a loss, which is the
mistake §8 already made once.

**Gates for V3** (unchanged, not relaxed): line >=0.47, night >=0.47, empty
<=0.05, BDD road >=0.90, offroad FP <=2.0e-4, all on the same sealed sets.
Additional report-only targets, because "passes the floor" is not the goal: line
IoU and night IoU **above Stage 8** (0.4828 / 0.4905), and V2's line precision
must not regress.

### 10.6 What is still UNKNOWN

- Whether D10-a is the actual cause of V2's line-precision deficit. Plausible and
  consistent with the evidence; not proven.
- Whether comma's `road==0 | line==1` yields enough symbol-negative pixels to
  matter. Not measured.
- Whether V2's raw-photo night advantage survives at the deployment resolution
  (640). Not swept — only 768/1024/1280 were.
- Whether Stage 8's total night silence on photo B is a general Stage 8 defect or
  specific to that scene. One frame, no rate.
- `dashed_yellow` subclass IoU is 0.0 for every arm on RLMD. Never investigated.
- Whether the six raw photos are representative of anything. They are six scenes.

Nothing in this section is started. Awaiting approval before any V3 run.

### 10.7 Negative-sample coverage measured (ruling #2 item 1) — and why the mask cannot be `road==1`

Ruling asked for two numbers before choosing the V3c negative mask: the coverage
of `road==0 | line==1` in comma10k, and where the symbol head's false activation
actually lands. Both are measured; the second one changes the proposal.

**Coverage** (200 comma holdout frames, V2):

| quantity | mean | p50 |
|---|---|---|
| `road==0 | line==1` coverage of frame | 0.8064 | 0.8018 |
| symbol head `symbol_frac` | 0.9406 | 0.9406 |

So the safe-negative mask covers ~80.6% of the frame while the head lights up
~94%. Coverage is **not** the binding constraint — there is more than enough
safe-negative area. That was the question the ruling asked, and the answer is
"plenty".

**Where the activation lands** (share of all symbol-head-activated pixels):

| bucket | V2 share | V1 share | bucket size | activation density |
|---|---|---|---|---|
| `road==0` background | 0.8248 | 0.8250 | 0.8010 | **0.9607** |
| `line==1` longitudinal marking | 0.0016 | 0.0019 | 0.0055 | 0.2651 |
| `road==1 & line==0` bare pavement | 0.1736 | 0.1730 | 0.1934 | **0.8373** |
| IGNORE / unlabelled | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

83% of the false activation is on trees/buildings/sky/ego-hood — unambiguous
negatives. 0.16% is on longitudinal markings. The remaining **17.4% is on bare
pavement**.

**Why the bare-pavement bucket must not be in the negative mask.** comma10k has
no crosswalk/arrow annotation at all (ruling #4). So an activation on bare
pavement is *not* necessarily an error — it may be the head correctly finding a
crosswalk that the dataset simply does not label. Training it to zero there would
teach "crosswalk is not a crosswalk", which is the one thing the symbol head is
for.

The in-domain control makes this concrete. On RLMD, where crosswalks *are*
labelled, the same head scores:

| domain | symbol-head precision |
|---|---|
| RLMD val (in-domain, crosswalk labelled) | **0.7675** |
| comma holdout (out-of-domain, crosswalk unlabelled) | **0.0016** |

The head is not broken — it works at 0.77 precision where it was taught. The
comma collapse is domain shift plus the absence of negatives, not a defective
head. That also means a well-chosen negative mask should recover it.

**Revised V3c proposal** (supersedes the mask in D10-c):

- negative target = **`road==0` only** (80.1% of frame, density 0.96 — this is
  where the false activation actually is);
- `line==1` may be added as a second safe class (0.55% of frame); it is
  physically certain but contributes almost nothing, so it is optional and does
  not change the verdict;
- **exclude `road==1 & line==0` from the negative mask**, leaving those pixels at
  `IGNORE_INDEX` in the symbol target. This is the whole point of the measurement:
  it is 17% of the activation and it is *unsafe* supervision.
- keep the breaker at 0.05 regardless — the breaker and the negatives solve
  different problems (breaker = runtime containment, negatives = fixing the head).

Whether this is enough to stop the comma saturation is still unknown, because the
head has 200 frames of "everything off" supervision to learn from and 94% of the
frame is currently on. The V3c run will answer it; the measurement above only
establishes that the mask should be `road==0` and not `road!=1`.

Ruling #4 is therefore only *partially* relaxed: symbol supervision on comma
becomes `MEASURED` for `road==0` pixels only, `UNKNOWN` everywhere else. That is
a narrower change than "give the symbol head comma negatives" and should be
recorded as such.

### 10.8 Arm schedule approved: V3a only

Per ruling #2: run **V3a alone** — `--colored-pavement-p 0.0 --portrait-p 0.0`,
everything else identical to V2. D10-b (white→yellow) is deferred until V3a's
result is in; D10-c/V3c waits for the V3a result as well.

V3a success criteria, fixed before the run:

1. all five frozen gates PASS on the same sealed sets;
2. comma `line IoU > 0.4828` **and** night `line IoU > 0.4905` (beat Stage 8, not
   just clear the floor);
3. line precision improves on V2's 0.6726 (this is the metric the coloured-
   pavement shortcut is hypothesised to have damaged);
4. the six raw photos re-measured at `infer_long_side` 640 / 768 / 1024, reported
   as a table with all three columns — a single-resolution win will not be
   accepted as evidence, per §10.1's caveat.

Failure of (2) or (3) means the D10-a diagnosis (coloured pavement teaching
"untinted grey = marking") is incomplete, and D10-b must not be started on top of
it until the residual cause is found. That is the same one-change-per-arm
discipline the ruling set.

### 10.9 V3a result: D10-a is falsified, and V2 becomes the base

V3a = V2 with only `--colored-pavement-p 0.0 --portrait-p 0.0`. Everything else
identical (same cache, same quotas, same seed, same init, same schedule).
Trained 30/30 epochs, `status=done`, best internal score 0.4618 at epoch 30.

**V3a failed all four of the §10.8 criteria.**

Criterion 1 — gates: **2 of 5** (line and night both FAIL).

| metric | V3a | V2 | Stage-8 | gate |
|---|---|---|---|---|
| comma line IoU | **0.4552 FAIL** | 0.4791 PASS | 0.4828 PASS | >=0.47 |
| comma night line IoU | **0.4356 FAIL** | 0.4868 PASS | 0.4905 PASS | >=0.47 |
| empty_line rate | 0.0393 PASS | 0.0337 PASS | 0.0225 PASS | <=0.05 |
| BDD road IoU | 0.9161 PASS | 0.9123 PASS | 0.9229 PASS | >=0.90 |
| offroad line FP | 9.4e-5 PASS | 8.5e-5 PASS | 1.2e-4 PASS | <=2e-4 |

Criterion 2 — beat Stage 8: **no**. Line −0.0276, night −0.0549 versus Stage 8.
V3a is also worse than V2 on both (line −0.0239, night −0.0512).

Criterion 3 — line precision versus V2's 0.6726: **down to 0.6207** (−0.0519).
Recall rose slightly (0.6247 -> 0.6306) and did not compensate. Night is worse
still: precision 0.5861 versus V2's 0.6889.

Criterion 4 — six raw photos, 640/768/1024 (line mask px):

| photo | V3a | V2 | Stage-8 |
|---|---|---|---|
| A yellow night | 0 / 0 / 0 | **3501 / 3906 / 0** | 0 / 330 / 0 |
| B intersection | 1423 / 1839 / 0 | **17389 / 6494 / 5937** | 0 / 0 / 0 |
| C highway night | 16444 / 13505 / 7933 | 16890 / 13605 / 4051 | 12192 / 9333 / 7440 |
| D overpass | 12576 / 10977 / 11384 | **32470 / 14486 / 9578** | 6699 / 7129 / 8999 |
| E night arrows | **0 / 0 / 0** | **7074 / 2601 / 227** | 3574 / 4570 / 55 |
| F motion blur | 102 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

V3a is silent on photos A and E at every resolution, where V2 detects the
dominant target. So the change did not just fail to help on the sealed set, it
removed capability that V2 had.

**Conclusion: D10-a is falsified.** The hypothesis was that
`_apply_colored_pavement` teaches "untinted grey = marking" by leaving the
`line==1` band un-recoloured, and that removing it would raise line precision.
Removing it *lowered* precision by 0.052 and lost 0.024 IoU. The §9.6 injection
result (clean 0.1116 -> green fill only 0.4324) is real, but it does not license
the conclusion that the augmentation is harmful in training: the injection test
measures a *trained-on-V2-weights* model reacting to an out-of-distribution
tint, not the learning effect of the augmentation.

Therefore `--colored-pavement-p 0.22 --portrait-p 0.30` stay. They are, on this
evidence, effective generalisation augmentations, not shortcuts.

**V2 (`cn_road_v2_s43`) is frozen as the base for all further single-variable
work.** Nothing continues on V3a.

**A second, independent sighting of the internal/external gap.** Both arms'
internal validation ran at 0.5606 line IoU at their best epoch; external sealed
scores were 0.4791 (V2) and 0.4552 (V3a). The gap is −0.08 and −0.11
respectively. §8 recorded a 7x version of this for V2 already. Internal val has
now failed to predict external ranking twice, and the second time it ranked the
arms *backwards* (V3a 0.5606/0.7075 internal at epoch 30 versus V2 0.5606/0.7075
— near-identical internally — while externally V3a is 0.024 lower on IoU and
0.052 lower on precision). Any future selection that relies on internal val
alone should be treated as UNKNOWN, not as a result.

### 10.10 V3c-on-V2 preregistration (frozen before the run)

Base: V2 exactly. **One** variable changes.

**The change.** `--comma-symbol-negatives`, implemented in
`FastCacheDataset.__getitem__` (`road_perception/datasets.py`). For comma10k
samples only, after augmentation/resize, the symbol target is rebuilt as:

```
symbol = full(IGNORE_INDEX)
symbol[(road == 0) | (line == 1)] = 0
qual.symbol = MEASURED
```

`road==1 & line==0` (bare pavement) **stays `IGNORE_INDEX`**.

**Why that mask and not `road != 1`.** §10.7 measured where the symbol head's
comma false activation actually lands: 82.5% on `road==0`, 0.16% on `line==1`,
and **17.4% on bare pavement**. comma10k has no crosswalk/arrow annotation, so
activation on bare pavement may be a *correct* detection the dataset does not
label. Supervising it to zero would teach "crosswalk is not a crosswalk". The
mask is therefore the two physically-certain classes only.

**The trap this implementation must avoid.** `_split_marking_channels` with
`symbol_annotated=True` runs `symbol[line == 0] = 0`
(`datasets.py:314`). On BDD the unknown region of `line` is 255, so that line
means "negatives wherever annotation covers"; on comma10k bare pavement has
`line == 0`, so the same line silently flips bare pavement to `symbol = 0`.
V3c therefore builds the symbol target **directly**, and never routes comma
samples through that branch. This is pinned by
`tests/test_comma_symbol_negatives.py`, including a mutation check: replacing the
mask with an all-ones mask turns 2 tests red, one of them specifically
`test_bare_pavement_stays_ignore_not_negative`.

No cache rebuild: the mask is derived at load time from augmented `(road, line)`.

**Launch.** Identical to V2 (`--mode real_only --backbone segformer_b2
--fpn-channels 128 --epochs 30 --steps-per-epoch 200 --batch 8 --lr 3.5e-4
--train-h 448 --train-w 448 --seed 43 --init-imagenet-weight
I:/projects/tmp_stage3p/stage6_imagenet_source_3bb39e/pytorch_model.bin
--domain-quotas real_comma=0.45,real_bdd=0.35,real_rlmd=0.20 --group-split
--collapse-guard --num-workers 6 --no-ram-cache --colored-pavement-p 0.22
--portrait-p 0.30`) plus `--comma-symbol-negatives`, with the cache read from
`G:/fast_cache_768_v2`.

**Cache relocation, recorded.** The fast cache was moved from
`I:\...\data\fast_cache_768_v2` (WD6400AAKS SATA HDD, 12.9 MB/s measured
sequential read, 49.9 ms per npz) to `G:\fast_cache_768_v2` (Teclast NVMe,
519 MB/s measured, 5.0 ms per npz) — a 10x improvement. The copy was verified:
10,484 files, 26.16 GB, per-file size and mtime match 10,484/10,484, sampled
content SHA-256 9/9 match. Cache **contents are byte-identical**; only the path
changed, so comparability with V2 is unaffected.

**Acceptance criteria (fixed now, before the run).**

1. All five frozen gates PASS on the same sealed sets.
2. `symbol_frac` median on the 200-frame comma holdout falls materially from
   V2's **0.9406** (this is the direct test of whether the out-of-domain
   saturation is cured), and RLMD `crosswalk_or_stop` / `arrow_or_symbol` IoU do
   **not** regress from V2's 0.4490 / 0.1599.
3. Comma line IoU / night line IoU / precision reported against V2
   (0.4791 / 0.4868 / 0.6726) and Stage 8 (0.4828 / 0.4905).
4. Six raw photos at 640 / 768 / 1024, all three columns reported.

**Honest expectation.** The symbol head has 200 frames of "everything off" to
learn from, but 94% of each frame is currently on. A single mask change may not
be enough to cure saturation; a partial fall in `symbol_frac` with no IoU change
would mean the negatives bite but the head still needs more capacity or more
data. If criterion 2's `symbol_frac` does not fall at all, the mask is not
reaching the head and the wiring is wrong. Either outcome is a result; neither
licenses promoting V3c.

### 10.11 V3c result: criteria 1/3/4 met, criterion 2 half met, and it is locked

V3c = V2 + `--comma-symbol-negatives` only. Trained 30/30 epochs,
`status=done`, best internal selection score 0.4457 at epoch 29, total
3678.29 s (119.1 s/epoch after epoch 1). Provenance confirms the single-variable
claim: `arguments.comma_symbol_negatives = true`, `colored_pavement_p = 0.22`,
`portrait_p = 0.3`, `seed = 43`, `fast_cache = G:/fast_cache_768_v2`, everything
else byte-equal to V2's recorded arguments. The eval ran at the same
`eval_long_side = 768` as every previous arm; the two shared control arms
(V2, Stage-8) reproduce across runs to within 4e-4 on RLMD and exactly on comma,
so the comparison is not confounded by the eval itself.

**Criterion 1 — five sealed gates: 5 of 5 PASS.**

| metric | V3c | V2 | Stage-8 | gate |
|---|---|---|---|---|
| comma line IoU | **0.4868 PASS** | 0.4791 PASS | 0.4828 PASS | >=0.47 |
| comma night line IoU | **0.4926 PASS** | 0.4868 PASS | 0.4905 PASS | >=0.47 |
| empty_line rate | 0.0337 PASS | 0.0337 PASS | 0.0225 PASS | <=0.05 |
| BDD road IoU | 0.9107 PASS | 0.9123 PASS | 0.9229 PASS | >=0.90 |
| offroad line FP | 9.7e-5 PASS | 8.5e-5 PASS | 1.2e-4 PASS | <=2e-4 |

**Criterion 2 — `symbol_frac` cured; RLMD subclasses did NOT hold.** Split.

The out-of-domain saturation is completely gone. On the 200-frame comma holdout:

| arm | p50 | p75 | p95 | max | frames > 0.35 | > 0.20 | > 0.10 | > 0.05 | > 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.94061 | 0.96093 | 0.98312 | 0.98726 | 197 | 199 | 199 | 200 | 200 |
| **V3c** | **0.0** | **0.0** | **0.0** | **0.0** | **0** | **0** | **0** | **0** | **0** |

Not "reduced" — zero. Not one of the 200 frames puts a single pixel above 0.02,
so the breaker never fires on comma: the C5-Rev saturated path went from
covering 198/200 frames (§9.5) to covering none. That is the strongest possible
form of this criterion.

And the cure is specifically out-of-domain, not a general shutdown of the head.
Stratified by domain:

| domain | V3c p50 | V3c p95 | V3c max | V2 p50 | V2 p95 | V2 max |
|---|---|---|---|---|---|---|
| comma holdout (OOD) | 0.0 | 0.0 | 0.0 | 0.94061 | 0.98312 | 0.98726 |
| BDD100k val (ID) | 0.0 | 5e-5 | 0.03742 | 0.0 | 0.00219 | 0.07806 |
| RLMD val (ID) | 0.00103 | 0.04452 | 0.09429 | 0.00123 | 0.04509 | 0.08472 |

BDD and RLMD are unchanged (BDD's max is actually lower, 0.07806 -> 0.03742).
The head did not learn "never fire"; it learned "do not fire on comma asphalt".
Internal `symbol_iou` supports the same reading: V3c's best is **0.3965**
(epoch 26) with 8/30 epochs at or above 0.38 starting from epoch 12, versus V2's
best 0.3822 at epoch 17 and a trajectory that oscillates (0.003 at ep 4, 0.382 at
ep 17, 0.132 at ep 18). V3c's symbol head is both better and markedly more
stable in-domain while being silent out-of-domain — which is what the mask was
designed to produce, and is the opposite of the catastrophic forgetting that a
naive "turn the head off on comma" could have caused.

**The subclass half of criterion 2 fails.** RLMD val (100 frames, internal val —
not a sealed holdout):

| subclass | V3c | V2 | delta |
|---|---|---|---|
| solid_white | 0.2931 | 0.2398 | +0.0533 |
| dashed_white | 0.1978 | 0.1933 | +0.0045 |
| solid_yellow | 0.3096 | 0.2567 | +0.0529 |
| dashed_yellow | 0.0 | 0.0 | 0 |
| crosswalk_or_stop | 0.4343 | 0.4481 | **−0.0138** |
| arrow_or_symbol | 0.0803 | 0.1598 | **−0.0795** |
| macro | 0.2192 | 0.2163 | +0.0029 |
| line IoU (all pixels) | 0.4597 | 0.4710 | −0.0113 |

So: crosswalk and arrow both regress, arrow by half. The mask was
`(road == 0) | (line == 1)`, and it buys 0.0898 of `symbol_iou` internally while
costing 0.0795 of arrow IoU on RLMD. The most likely mechanism is precisely the
one §10.10 flagged as the risk it could not rule out: `line == 1` includes dashes
of *dashed lane markings*, and inside a symbol-bearing region the painted glyph
borders the lane paint; if a frame's arrow is adjacent to or overlapping a
`line == 1` region, that region is being taught as "not a symbol". A second
plausible contributor is that `road == 0` in comma includes regions that, in
RLMD, sit under a distant arrow (RLMD is a different annotation convention).
Neither explanation is measured; both are hypotheses.

**This is recorded as a known limitation, not as a passing criterion.** By the
§10.10 wording — "`crosswalk_or_stop` / `arrow_or_symbol` IoU do **not**
regress" — criterion 2 is **not met**, and the honest statement is: V3c cures
the saturation and loses arrow detection. There is no retraining project opened
for this. The remedy is a data question (the domestic-dataset expansion will
bring real arrow/crosswalk supervision, and at that point the mask can be
narrowed to exclude `line == 1` and re-measured), not a reason to keep tuning
against RLMD's 100 internal-val frames, which this programme has already
established cannot rank arms reliably (§8.1, §10.9). Note also that the gain in
solid/dashed white and yellow (+0.05 each) is larger than the macro loss, which
is why the macro is unchanged at 0.2192 — this is a redistribution, not a
uniform degradation. Do not read the macro as "no regression": subclasses that
matter for the navigation-adjacent task may not be the macro.

**Criterion 3 — line / night / precision against V2 and Stage 8.**

| metric | V3c | V2 | Stage-8 | vs V2 | vs S8 |
|---|---|---|---|---|---|
| comma line IoU | 0.4868 | 0.4791 | 0.4828 | **+0.0077** | **+0.0040** |
| comma night line IoU | 0.4926 | 0.4868 | 0.4905 | **+0.0058** | **+0.0021** |
| line precision | 0.6676 | 0.6726 | 0.6571 | −0.0050 | **+0.0105** |
| line recall | 0.6425 | 0.6247 | 0.6454 | +0.0178 | −0.0029 |
| night precision | 0.6807 | 0.6889 | 0.6686 | −0.0082 | **+0.0121** |
| night recall | 0.6406 | 0.6240 | 0.6481 | +0.0166 | −0.0075 |
| comma road IoU | 0.9017 | 0.9008 | 0.9183 | +0.0009 | −0.0166 |
| BDD road IoU | 0.9107 | 0.9123 | 0.9229 | −0.0016 | −0.0122 |

V3c beats Stage 8 on **both line IoU and night line IoU** — the first arm in this
programme to do so — and beats it on precision at both day and night. Against V2
it is +0.0077 line and +0.0058 night at a cost of 0.0050 precision, which is a
favourable trade on this task (the recall gain, +0.0178, exceeds the precision
loss by 3.5x). Note the asymmetry that matters for honesty: V3c is *better*
externally while its internal selection score is *lower* than V2's (0.4457 vs
0.4534 at their respective bests). This is the **third** independent sighting of
the internal/external gap (§8.1 −0.073, §10.9 −0.105 and an inverted ranking,
now §10.11 −0.062 and again an inverted ranking). Internal val has now ranked
arms backwards twice; it must not be used to reject an arm that wins externally.
Caveat carried forward: all of these comma deltas are +0.004 to +0.008 on 200
frames, which is at the edge of what this sample can resolve — treat "V3c beats
Stage 8" as true on the sealed set, and treat the *size* of the margin as UNKNOWN.

**Criterion 4 — six raw photos, 640 / 768 / 1024 (line-mask px / instance count).**

| photo | V3c | V2 | Stage-8 |
|---|---|---|---|
| A yellow night | **2781/2 · 3977/4 · 2454/3** | 3501/2 · 3906/1 · **0/0** | 0/0 · 330/1 · 0/0 |
| B intersection | **17676/5 · 18122/4 · 16962/3** | 17389/9 · 6494/5 · 5937/2 | 0/0 · 0/0 · 0/0 |
| C highway night | 15928/9 · 8567/6 · 5428/4 | 16890/8 · 13605/7 · 4051/4 | 12192/11 · 9333/10 · 7440/9 |
| D overpass | 8435/2 · 8347/2 · 8975/2 | 32470/8 · 14486/3 · 9578/3 | 6699/4 · 7129/4 · 8999/3 |
| E night arrows | **11226/2 · 10224/3 · 5123/3** | 7074/4 · 2601/2 · 227/1 | 3574/2 · 4570/2 · 55/0 |
| F motion blur | 0/0 · 0/0 · 0/0 | 0/0 · 0/0 · 0/0 | 0/0 · 0/0 · 0/0 |

The decisive change is at 1024, the resolution where V2 and Stage 8 collapse:
A goes 0 -> 2454 px, E goes 227 -> 5123 px, B holds 16962 (V2: 5937). V3c is the
only arm with non-zero detection on A at all three resolutions. On D (overpass)
V3c detects 3.7x *less* than V2 at 640 (8435 vs 32470) but is the most stable
across resolution (8435/8347/8975, a 7% spread versus V2's 3.4x spread) — and it
matches Stage 8 there at every resolution, where V2's 32470 px at 640 is 4.8x
Stage 8's 6699 and plausibly over-detection. F is 0 for every arm at every
resolution, so it remains true that this photo cannot discriminate arms.

The negative-photo claim therefore holds with a correction: the six photos
contain no frame where V3c produces a *new* false positive that V2 does not.
D's mass is lower in V3c, not higher. F is silent for all three arms. There is
no arm here whose off-target behaviour is worse in V3c than in V2.

**Environment note, so the wall-clock is not misread as an arm effect.** V2 was
trained reading the fast cache from `I:` (HDD), V3a from `I:`, V3c from `G:`
(NVMe). Cache contents are byte-identical (verified at migration: 10,484 files,
26.16 GB, sizes/mtimes 10,484/10,484, sampled SHA-256 9/9). Total times —
V2 5289 s, V3a 7167 s, V3c 3678 s — are 1.4–1.9x apart for *compute-identical*
runs, which is the I/O difference and nothing else. Do not compare training
cost across arms as if it were a property of the recipe.

**Decision: `cn_road_v3c_s43` is locked as this round's deliverable.** It is the
first arm to pass all five gates and beat Stage 8 on both line and night line
IoU; it eliminates the out-of-domain head saturation outright; it is materially
more stable across inference resolution on the raw photos. Its costs are stated
above and are not hidden: 0.0050 less day precision than V2, −0.0138 crosswalk
and −0.0795 arrow on RLMD's 100-frame internal val, and the arrow loss is
recorded as a known limitation to be addressed by data expansion rather than by
another recipe.

**What this does NOT license.** It does not promote V3c to a deployment or
production role, does not redefine the sealed sets, does not retroactively pass
V3c's criterion 2, and does not make the -0.0795 arrow regression go away. It
also does not establish that V3c generalises to Chinese road scenes — every
external number here comes from comma10k / BDD100k / RLMD, none of which is a
domestic dataset. §10.6's UNKNOWN list stands unchanged, and the rights
position is unchanged: RLMD has no rights-holder instrument, so internal
research only, no deployment, no redistribution, no commercial use.

**Final status of the arm ladder.**

| arm | five gates | line IoU | night IoU | comma `symbol_frac` p50 | status |
|---|---|---|---|---|---|
| Stage 8 (`stage8_realfull_s43`) | 5/5 | 0.4828 | 0.4905 | — (no symbol head) | compliance flagship, unchanged |
| V1 (`cn_road_v1_s43`) | 4/5 | — | — | 0.9827 | superseded |
| V2 (`cn_road_v2_s43`) | 5/5 | 0.4791 | 0.4868 | 0.94061 | base, superseded as deliverable |
| V3a (`cn_road_v3a_s43`) | 2/5 | 0.4552 | 0.4356 | — | falsified, closed |
| **V3c (`cn_road_v3c_s43`)** | **5/5** | **0.4868** | **0.4926** | **0.0** | **locked deliverable** |


## §11. CN-Road-V4 preparation (2026-11-22, ruling #6) — no training, no download

V3c is locked as this round's deliverable (§10.11). The three photos the user
then looked at through the workbench show that the *symbol* half of the task is
still largely unsolved in Chinese road scenes:

| photo | what is visibly there | what V3c produces |
|---|---|---|
| 1 夜街黄框 | 双向车道黄虚线 + 路口横向黄色方格线 | 纵向黄线部分检出；横向粗黄线几乎全漏 |
| 2 高架桥下 | 大白直行箭头 + 前方斑马线 + 停止线 | 纵向车道线好；箭头/斑马线/停止线全漏 |
| 3 乡道夜间 | 斑马线 + 左转箭头 + 右侧黄实线（部分被标成白色） | 斑马线与箭头全漏；黄线颜色判错 |

This section freezes the V4 preparation only. **Nothing here downloads data or
starts training.** §11.1 records what was measured about the data sources so the
download decision is made on numbers, not on vendor prose.

### 11.1 Data source probe — measured, and mostly bad news

All figures below are from `curl` against the real endpoints on 2026-11-22,
not from documentation.

**CeyMo — reachable, exact size measured.**

| item | value |
|---|---|
| repo | `oshadajay/CeyMo` (the canonical one; `Skyy93/CeyMo` is 404) |
| train | `train.zip`, **1,253,197,908 bytes = 1.167 GiB** |
| test | `test.zip`, **463,513,460 bytes = 442 MiB** |
| images | 2,887 total (2,099 train / 788 test), 1920×1080 |
| classes | 11: bus lane, cycle lane, diamond, junction box, left/right/straight/straight-left/straight-right arrow, pedestrian crossing, slow |
| scenarios | test set split into normal / crowded / dazzle light / night / rain / shadow |
| anno formats | polygons (JSON, GT), bboxes (XML), **pixel segmentation masks (PNG)** |
| licence | released for research with the WACV 2022 paper; **no separate rights-holder instrument** — same standing as RLMD |
| auth | none; Google Drive direct link with a `confirm=t` token |
| measured throughput | **0.39–0.59 MB/s** (3 probes, 20–30 MB each, 40 s windows) |

At the measured rate, 1.167 GiB takes **≈35 minutes to ≈52 minutes**, and the
test set a further ≈13–20 minutes. CeyMo's segmentation masks cover **only road
markings** (no road surface), exactly like ApolloScape, and its 11 classes are a
**detection** benchmark (arrows, crossings, junction boxes) — this is the
closest published match to what photos 1–3 are missing, and it explicitly
contains night, rain, dazzle and shadow scenarios.

**ApolloScape — official CDN is dead; do not plan around it.**

| probe | result |
|---|---|
| `apolloscape.auto` | HTTP 200 with **3 bytes** of body; DNS now resolves to an unrelated host. The original site is gone |
| `apolloscape.auto/lane_segmentation.html` | 404 (served by `www.recetasdechina.com`) |
| `dataset.apolloscape.net` HTTPS | TLS handshake failure (`schannel` 35) |
| `dataset.apolloscape.net` HTTP | 503 |
| `ad-apolloscape.cdn.bcebos.com/{ColorImage,Labels}_road02.tar.gz` | **403 AccessDenied** for HEAD, and for ranged GET with a GitHub referer |
| `ad-apolloscape.bj.bcebos.com` | 403 AccessDenied |
| HuggingFace mirrors (`apolloscape`) | `[]` — none |
| Kaggle (`apolloscape`) | `[]` — none |
| OpenDataLab | every path returns the same 2,643-byte SPA shell, so its HTTP 200 is **not** evidence the dataset is served |

So the precise answer to "what is the exact size of one ApolloScape road
package" is: **not measurable from here**, because the origin refuses to serve
the bytes. The Wayback snapshot of the original page (2025-07-19) lists
`ColorImage_road02.tar.gz` / `Labels_road02.tar.gz` as CDN links and tells users
to *email* `apolloscape.auto@gmail.com` for full data — i.e. even at its peak
the full set was gated behind an email request, and the CDN links are now 403.
Any third-party mirror would need separate verification of both integrity and
licence; I did not find one that survives a probe.

**What this means for the plan.** The requested ApolloScape-anchored V4 cannot
start on a download. Two honest options, for the user to pick:

- **(A) CeyMo only.** Start now: 1.167 GiB, ≈35–52 min, no auth, and its class
  list maps almost one-to-one onto what photos 1–3 are missing. It does not
  give Chinese road geometry, but it does give arrows / crossings / junction
  boxes across night / rain / dazzle / shadow.
- **(B) CeyMo now + ApolloScape only after the user obtains it by email.**
  The decoder, `--apollo-stride` splitting and cache writer are already
  implemented and tested (§11.3), so the moment an authenticated copy exists
  the pipeline accepts it with zero new code.

The label table below is recorded now because it is the part that cannot be
re-derived without the data, and getting it wrong is silent: **ApolloScape
label PNGs store `Label.id` (discrete values 200–250), not `trainId` (1–35).**
Reading a PNG as `trainId` shifts every subclass without raising anything.

| `Label.id` | name | V4 subclass |
|---|---|---|
| 200 | `s_w_d` | `SUB_SOLID_WHITE` |
| 204 | `s_y_d` | `SUB_SOLID_YELLOW` |
| 213 | `ds_w_dn` | `SUB_DASHED_WHITE` |
| 209 | `ds_y_dn` | `SUB_DASHED_YELLOW` |
| 217 / 214 | `s_w_s` / `c_wy_z` | `SUB_CROSSWALK_STOP` |
| 202, 220–222, 231, 224–226, 230, 228, 229, 233 | all `a_*` arrows | `SUB_ARROW_SYMBOL` |
| 0, 201, 203, 205, 208, 210–212, 215, 216, 218, 219, 223, 227, 232, 250 | void / guiding / chevron / parking / reduction / attention / others | definite negative (`line=0, symbol=0, sub=0`) |
| 249, 255 | `noise`, `ignored` | `IGNORE_INDEX` |

ApolloScape is fully annotated per pixel (every pixel is either a marking class
or `void`), so unlike comma10k its non-marking pixels are **certain** negatives.
That is precisely the supervision V3c could not get from comma10k.

### 11.2 Change 1 — the symbol-negative mask narrows to `road == 0`

V3c trained with `(road == 0) | (line == 1)` as the symbol negative. §10.11
recorded the cost: RLMD `arrow_or_symbol` 0.1598 → **0.0803**, crosswalk
0.4481 → 0.4343. The most plausible mechanism is that an arrow's or crossing's
own edge pixels are labelled `line == 1`, so "markings are not symbols" was
taught to exactly the pixels adjacent to symbols.

V4 therefore uses **`road == 0` only** (`road_perception/datasets.py`). Every
`road == 1` pixel — bare pavement *and* longitudinal markings — returns to
`IGNORE_INDEX = 255`. The physical argument survives unchanged: trees,
buildings, sky, poles, vehicles and the ego bonnet cannot carry a ground symbol
regardless of annotation convention.

Tests: `tests/test_comma_symbol_negatives.py` was rewritten around the new
contract (`road == 0` is 0; `road == 1` is 255 in full), and a mutation check
reverting to the V3c mask turns **3** tests red, including the new
`test_marking_is_no_longer_a_symbol_negative`.

### 11.3 Change 2 — `_yellow_paint`, the night-yellow remedy

`road_perception/augmentations.py:_yellow_paint`, wired as
`--yellow-paint-p` (default `0.0`, V4 planned value **0.25**). Built as the
inverse of the existing `_whiten_paint`, deliberately reusing its three
disciplines:

1. **Independent RNG.** The seed is derived read-only from the caller's PCG64
   state (`_seed_from_state`, salt `0x51F3A7B9`); the main `rng` is never
   advanced. `yellow_paint_p = 0` and `0.25` arms therefore see identical
   geometric/photometric draws — the pairing requirement §10.10 relied on.
2. **7×7 dilation, 3 px transition band.** Paint edges have 1–2 px of
   anti-aliased asphalt; repainting only the core leaves a white rim, which
   would hand the model a "yellow always has a white edge" shortcut.
3. **Colour gate before repainting the band.**

One extra guard was **required by a failing test, not by design**. The first
implementation screened the band by chroma alone (`R − B < 14`), which is true
of grey asphalt (`rgb≈70`, `R−B≈0`) — so the whole dilation ring was painted,
i.e. it *fabricated* markings. `test_bare_asphalt_is_not_painted` caught it.
The fix adds a luma floor: a band pixel must also be at least `0.62 ×` the
core's mean luma. Anti-aliased paint stays well above asphalt, so the real
transition band is kept and the asphalt is excluded.

Colour is `(232, 178, 56)` scaled by a gain of `clip(mean_core_luma / 150,
0.35, 1.30)`, so dark-scene paint is not lifted into a glowing strip. Subclass
is updated in lockstep: `SUB_SOLID_WHITE → SUB_SOLID_YELLOW` and
`SUB_DASHED_WHITE → SUB_DASHED_YELLOW`. `SUB_CROSSWALK_STOP`,
`SUB_ARROW_SYMBOL`, `SUB_NONE` and `IGNORE_INDEX` are untouched — asserted
individually.

Tests: `tests/test_yellow_paint.py`, **10** cases, including
`test_ignore_index_is_never_painted` and `test_does_not_advance_the_main_rng`.
Two mutation checks were run: `core = line > 0` (the repo's known 255 trap)
turns the IGNORE test red; removing the luma floor turns the asphalt test red.

### 11.4 Change 3 — ApolloScape decoder, cache writer, and `--stride`

Implemented and tested **before** any data exists, so the download decision is
the only remaining step.

- `road_perception/datasets.py:decode_apolloscape_lane` — the `Label.id` table
  above, as code. Unknown IDs are conservatively `IGNORE_INDEX` (never guessed).
  A test asserts the mapped set equals the documented set, so the table cannot
  drift away from its documentation.
- `scripts/prepare_fast_cache.py` — `decode_apolloscape_sample`,
  `collect_apolloscape_tasks`, and `--apollo-stride` (default 10, i.e. 10 Hz
  video sampled at 1 Hz). Pairs `Labels_roadNN/` to `ColorImage_roadNN/` **by
  relative path**, never by global stem search (multi-road timestamp collisions
  would silently mis-pair). Writes the same contract-1 npz as the other three
  domains, verified by round-tripping through `FastCacheDataset`.
- The domain is registered in `DECODERS` and `DATASET_ROOTS` but **deliberately
  not added to `DATASET_NAMES`**, so every existing command's default behaviour
  is unchanged; it only activates with an explicit `--datasets apolloscape`.

Tests: `tests/test_apolloscape_decoder.py`, **18** cases, including
`test_label_ids_are_not_train_ids` (the silent-shift guard),
`test_stride_picks_evenly_not_first_n`, `test_missing_image_counterpart_is_counted`
(failures are visible, not silent) and `test_cache_contract_roundtrip`.

### 11.5 V4 acceptance thresholds (frozen now, before any run)

These are **stricter than V3c was held to** where the user asked for it, and
are not to be relaxed after seeing results.

| # | criterion | threshold | V3c achieved |
|---|---|---|---|
| 1 | comma line IoU, sealed | **≥ 0.48** | 0.4868 |
| 2 | comma night line IoU, sealed | **≥ 0.49** | 0.4926 |
| 3 | empty_line rate | **≤ 0.05** | 0.0337 |
| 4 | BDD road IoU | **≥ 0.90** | 0.9107 |
| 5 | offroad line FP | **≤ 2e-4** | 9.7e-5 |
| 6 | comma `symbol_frac` | **≤ 0.01** (no saturation relapse) | 0.0 |
| 7 | RLMD `arrow_or_symbol` | **≥ 0.25** | 0.0803 |
| 8 | RLMD `crosswalk_or_stop` | **≥ 0.50** | 0.4343 |

Criterion 7 is the hardest and is stated as such: it asks for a 3.1× recovery
over V3c, i.e. above even V2's 0.1598 — the narrow mask alone cannot plausibly
deliver that, so it is **contingent on the CeyMo/ApolloScape arrow supervision
actually being in the pool**. If the data does not arrive, criterion 7 is
UNKNOWN by construction and V4 cannot be accepted, regardless of the other
seven. Saying this now prevents a "5/8 is good enough" reading later.

Criterion 8 similarly asks for 0.50 versus V3c's 0.4343 and V2's 0.4481 —
above anything measured so far.

**Visual re-test list, fixed now.** The three scenes the user just photographed
join the six-photo sweep, and each is scored on its own named target rather
than on "looks better":

| scene | must-detect (named) | must-not |
|---|---|---|
| 图 1 夜街 | 路口横向黄方格线；双侧黄虚线 | 把横向黄线报成纵向线 |
| 图 2 高架桥下 | 大白直行箭头；前方斑马线；停止线 | 把桥墩/眩光报成标线 |
| 图 3 乡道夜间 | 斑马线；左转箭头 | 把黄实线判成白色 |

### 11.6 What is still UNKNOWN

- **Whether ApolloScape can be obtained at all.** The CDN is 403 and the site
  is gone. Only an email request (or a verified mirror) resolves this.
- **ApolloScape's real package size.** Cannot be measured while the origin
  refuses to serve bytes. Do not quote a number before it is measured.
- **Whether `--yellow-paint-p 0.25` helps rather than hurts.** §10.4 already
  showed that a *post-hoc* low-light threshold could not recover night yellow;
  this augmentation is a *training-time* intervention and is untested. It could
  equally teach "yellow is a recolour of white" and damage real yellow recall.
- **Whether narrowing the symbol mask recovers arrows.** §11.2 is a
  mechanism-based hypothesis. V3c's arrow loss may also come from the
  `road == 0` half (a distant arrow can sit over a region comma calls
  background), in which case this change does nothing.
- **CeyMo's licence standing.** It is a research benchmark, not an instrument
  from a rights holder; the same internal-research-only rule as RLMD applies.
- **Whether CeyMo's 11 classes map cleanly onto our 7 subclasses.** `junction
  box`, `bus lane`, `cycle lane`, `slow` and `diamond` have no exact target in
  `SUBCLASS_NAMES`; the mapping must be decided before training, not during.

### 11.7 Data arrival, and the CeyMo→subclass mapping, decided before training

This subsection exists to close the last line of §11.6 *before* the V4 run
starts, so the mapping cannot be re-narrated afterwards as "it worked out".

**What arrived, measured.** CeyMo from `oshadajay/CeyMo`, downloaded
2026-11-22, internal-research use only (same standing as RLMD — a benchmark,
not a rights-holder instrument; no deployment, no redistribution, no commercial
use, no derived-checkpoint release).

| archive | bytes | zip entries | CRC |
|---|---|---|---|
| `train.zip` | 1,253,197,908 | 8401 (2100 each of `bbox_annotations`, `images`, `mask_annotations`, `polygon_annotations`) | all OK |
| `test.zip` | 463,513,460 | 3157 (789 each) | all OK |

Pairing after extraction to `data/real_datasets/ceymo/`:

```
train: imgs=2099 masks=2099 paired=2099 only_img=0 only_mask=0
test:  imgs=788  masks=788  paired=788  only_img=0 only_mask=0
train: img=(1080, 1920, 3) mask=(1080, 1920, 3) same=True
test:  img=(1080, 1920, 3) mask=(1080, 1920, 3) same=True
```

**Colour table verified against the data, not the README.** All 788 `test`
masks were enumerated: 12 distinct colours occur, 11 are documented and mapped,
and the only unmapped colour is `(0, 0, 0)` — background, 1,592,867,937 px.
Every documented class is present in the data. The mapping below is trusted
because it was checked against every real mask we hold.

**Mapping, frozen now** (`road_perception/datasets.py`,
`CEYMO_COLOR_TO_SUBCLASS`):

| CeyMo | colour (RGB) | → our subclass | rationale |
|---|---|---|---|
| PC pedestrian crossing | (255, 255, 0) | `SUB_CROSSWALK_STOP` (5) | direct |
| JB junction box | (255, 255, 51) | `SUB_CROSSWALK_STOP` (5) | both are transverse crossing markings; the head under test is `crosswalk_or_stop` |
| SA / LA / RA straight, left, right arrow | (255,0,255) / (255,102,178) / (255,0,127) | `SUB_ARROW_SYMBOL` (6) | direct |
| SLA / SRA straight-left, straight-right | (255,128,0) / (255,0,0) | `SUB_ARROW_SYMBOL` (6) | composite arrows |
| DM diamond | (178, 102, 255) | `SUB_ARROW_SYMBOL` (6) | road symbol |
| SL / BL cycle, bus lane | (0,255,0) / (0,255,255) | `SUB_ARROW_SYMBOL` (6) | painted lane glyphs; the only defensible target in our taxonomy |
| CL slow | (0,128,255) | `SUB_ARROW_SYMBOL` (6) | painted glyph |
| background | (0, 0, 0) | `IGNORE_INDEX` (255) | **not** `SUB_NONE` — see below |

The collapse is deliberate and is a **known lossy step**: our taxonomy has no
slot for `diamond`/`slow`/`bus`/`cycle`, so six classes are folded into
`arrow_or_symbol`. That inflates the denominator of criterion 7 with things that
are not arrows. It is recorded as a limitation of criterion 7, not as a property
of the data.

**Why background `sub` is `IGNORE_INDEX` and not `SUB_NONE`.** CeyMo annotates
symbols only. The black background of its masks contains unannotated
longitudinal white and yellow lines. Writing `SUB_NONE` there would assert "no
paint at this pixel", which is false, and would teach the subclass head to
suppress real lane paint. For the same reason `road` and `lane` are all-255: the
dataset says nothing about them, and `lane = 0` would manufacture hard negatives
against `line_head` — the one head still improving. The contract is enforced by
`tests/test_ceymo_decoder.py` (`test_lane_is_all_ignore_not_zero`,
`test_sub_background_stays_ignore_not_none`,
`test_qual_mask_is_false_false_true_true`).

**Pool and cache, as actually built.** `G:\fast_cache_768_v4` holds `ceymo`
(train 2099 / test 788 — 2887 files, 0 failures, 71.8 s), plus NTFS junctions
into `G:\fast_cache_768_v2` for `comma10k`, `bdd100k_seg` and `rlmd`, so one
cache root serves all four domains without a 25 GB copy. **`ceymo/test` is
cached but excluded from the training pool** by construction: the loader only
reads the `train` split, and `test` exists solely as an extra symbol evaluation
set.

**Status changes to §11.6.** "Whether the 11 classes map cleanly" is answered:
they map, lossily, as tabled above. "CeyMo's licence standing" is recorded as
internal-research-only. "Whether narrowing the symbol mask recovers arrows"
remains a hypothesis, still UNKNOWN until measured. Both ApolloScape lines are
unchanged: unobtainable, and no measured size may be quoted.

### 11.8 V4 result: 6/8, and it is **not accepted**

Run: `cn_road_v4_s43`, 35 epochs × 200 steps, 5329 s, best at ep 34
(`selection_score` 0.4716). Pool = comma10k + bdd100k_seg + rlmd + ceymo at the
frozen quotas `0.40/0.25/0.17/0.18`, recipe exactly as pre-registered
(448², `--colored-pavement-p 0.22 --portrait-p 0.30 --yellow-paint-p 0.25
--comma-symbol-negatives --group-split --collapse-guard --num-workers 6
--no-ram-cache`, ImageNet init). Cache = `G:\fast_cache_768_v4` (ceymo built
there; the other three domains exposed via NTFS junctions into
`fast_cache_768_v2`). `ceymo/test` was never in the pool.

| # | criterion | threshold | V4 | V3c | verdict |
|---|---|---|---|---|---|
| 1 | comma line IoU, sealed | ≥ 0.48 | 0.4851 | 0.4868 | **PASS** |
| 2 | comma night line IoU | ≥ 0.49 | 0.5007 | 0.4926 | **PASS** |
| 3 | empty_line rate | ≤ 0.05 | 0.02809 | 0.0337 | **PASS** |
| 4 | BDD road IoU | ≥ 0.90 | 0.9086 | 0.9107 | **PASS** |
| 5 | offroad line FP | ≤ 2e-4 | 1.03e-4 | 9.7e-5 | **PASS** |
| 6 | comma `symbol_frac` p50 | ≤ 0.01 | 0.0 | 0.0 | **PASS** |
| 7 | RLMD `arrow_or_symbol` | ≥ 0.25 | **0.2062** | 0.0803 | **FAIL** |
| 8 | RLMD `crosswalk_or_stop` | ≥ 0.50 | **0.4885** | 0.4343 | **FAIL** |

Note on thresholds: `eval_cn_road_v1v2.py` carries §2's 0.47/0.47 constants and
printed 5/5 PASS. That is **not** the V4 criterion. Re-judged here against the
frozen §11.5 values (0.48/0.49), criteria 1–2 still pass, so the difference does
not change any verdict — but the script's own PASS must not be cited as the V4
result.

**Criterion 7 is the one that fails the arm, and §11.5 said so in advance.**
V4 cannot be accepted regardless of the other seven. V3c remains the locked
deliverable; Stage 8 remains the compliance flagship.

**Both changes worked, in the direction predicted.** Neither reached its bar.

| metric | Stage 8 | V3c | V4 |
|---|---|---|---|
| `arrow_or_symbol` | 0.0 | 0.0803 | **0.2062** (2.6× V3c) |
| `crosswalk_or_stop` | 0.0 | 0.4343 | **0.4885** |
| subclass macro | 0.0151 | 0.2192 | **0.2616** |

The narrowing in §11.2 and the CeyMo supervision both moved the needle. The
remaining gap is **quantity of symbol supervision**, not mechanism.

**A defect found while reading the numbers: `dashed_yellow` = 0.0232.**
`solid_yellow` is 0.3487, so yellow dashes are essentially not recovered. RLMD
val contains only **4 frames / 1332 px** of yellow dashes, so this figure has
almost no information content in either direction — it must be reported as
UNKNOWN, not as "yellow dashes are bad". §11.3's `--yellow-paint-p 0.25`
augmentation is therefore **unvalidated**: it may or may not have caused this,
and the data cannot tell us.

**Visual re-test (the §11.5 list).** Three arms × three photos, at long-side 768
/ threshold 0.54, overlays in `data/road_perception_eval/v4_real_photos/`.

| scene | Stage 8 | V3c | V4 | §11.5 must-detect met? |
|---|---|---|---|---|
| 图 1 夜间大箭头 | 2 × `solid_yellow`, both wrong | 3 × white, **no arrow** | **2 × `arrow_or_symbol`** + 3 white | **partial** — arrows found, transverse yellow box **not** reported |
| 图 2 高架桥下 | **0 instances** | 4 × white, **no symbol** | **2 × `crosswalk_or_stop` + 2 × `arrow_or_symbol`** | **yes** — arrow, crosswalk, stop line all found |
| 图 3 夜间绿漆乡道 | 4 × `solid_white` (yellow read as white) | 2 × `solid_white` (still white) | **5 × `solid_yellow` + 5 × `crosswalk_or_stop`** | **yes** — crosswalk + arrow found; yellow no longer called white |

`must-not` violations: none of the three listed traps fired. One defect **not**
on the pre-registered list was observed anyway and is recorded: in 图 3 the
right-hand yellow line follows the grass/kerb edge (`#1 solid_yellow 0.92`),
i.e. a roadside highlight is being read as a yellow line.

**A finding that cuts against the metric.** On the three real photos V4 recovers
symbols far more convincingly than its 0.2062 suggests. RLMD val symbols are
mostly small and distant; CeyMo's strength is the large near-field arrow and
crosswalk, which is exactly what the user photographed. The 0.25 bar may
understate real-scene capability — but the bar was frozen before the run, so
this observation does **not** license re-reading 6/8 as a pass, and criterion 7
stays FAIL.

**What this does not license**

- Not a pass. 6/8 is a failure under §11.5 by construction.
- Not a promotion. V4 is wired into the studio dropdown for side-by-side
  inspection only, labelled `未过验收 6/8`; Stage 8 is still first and default.
- Not a claim that `--yellow-paint-p` helps. §11.3's augmentation is untested
  and its target metric (`dashed_yellow`) is statistically empty.
- Not a reason to relax 0.25/0.50.

**Open options, for the user to pick — not decided here**

1. Fix the §11.7 collapse: move `diamond`/`slow`/`bus`/`cycle` out of
   `arrow_or_symbol` (or down-weight them). Those six classes have no target in
   RLMD's ground truth yet consume capacity in the class RLMD does score.
2. Raise symbol supervision quantity — this needs ApolloScape, still 403.
3. Accept that 8/8 is out of reach on the data currently obtainable, and treat
   V3c as the deliverable with V4's symbol capability noted as prototype.

Any of these requires its own pre-registration before a run.

### 11.9 V4-post: A1 rejected, road-fragment filter accepted, and no retrain

Ruling #7 (2026-11-23) accepted the §11.8 finding and closed the V4b plan:
**no retraining**, because criterion 7 asks for the IoU of a class that is
87.7% non-arrow material in RLMD's own ground truth. Two zero-training
follow-ups were authorised: a post-processing experiment (A1) and an
independent road-fragment filter.

#### 11.9.1 A1 is rejected — both rules fail, neither is merged

Diagnosis first (`scripts/diag_rlmd_class6_decomp.py`, 100 RLMD val frames):

```
class 6  TP=84,074  FP=136,852  FN=186,783   IoU=0.2062
         precision=0.3806  recall=0.3104   FP share of errors = 42.3%
FP:  51.2% bare road (70,104 px)   41.8% crosswalk/stop misread as arrow (57,191 px)
FN:  74.4% waiting zone + parking lot + channelizing (not arrows at all)
```

**A1a — a separate confidence floor for class 6.** Rejected. Precision rose
(0.39 → 0.55) but recall fell in lockstep, so IoU fell monotonically
(0.2129 → 0.1929 as the floor went 0 → 0.80). Worse, it violated the hard red
line the ruling set: on the real photos it cut the under-overpass arrows by
**26.2%** and erased the rural night arrow **entirely** (100%). Bare-road false
positives and genuine small arrows occupy the same low-confidence band, so they
cannot be separated by a threshold.

**A1b — 5↔6 probability-margin arbitration.** Rejected. Re-validated under the
**full production decoding path** (`scripts/diag_v4post_a1b_formal.py`), which
reproduces the official baseline to within 0.001 (c6 0.2061 vs 0.2062,
c5 0.4896 vs 0.4885 — the first attempt differed by 0.0126 purely because it
scored at inference resolution instead of upsampling the subclass map back to
the original size, as `recognize()` does):

| config | c6 IoU | c5 IoU | c5 ≥ 0.50? |
|---|---|---|---|
| baseline V4 | 0.2061 | 0.4896 | no |
| A1b = 0.20 | 0.2027 | 0.4930 | no |
| A1b = 0.30 | 0.2010 | **0.4966** | **no** |

Even at margin 0.30, `crosswalk_or_stop` stops at 0.4966 — still 0.0034 short.
And the real-photo red line fails too: arrow pixels retained after A1b = 0.30 are
97.2% (night big arrow), **86.4%** (under overpass) and **60.5%** (rural night).

Both rules failed both conditions of the ruling, so **neither is merged.**
`recognizer.py` carries no A1 code.

**What this establishes.** Criterion 7 (≥0.25) is not reachable by inference-side
post-processing on the current weights. The reason is structural, not a tuning
failure: the same low-confidence pixels simultaneously constitute bare-road FP
and genuine small arrows. §11.8's "quantity of symbol supervision" reading is
confirmed by the opposite route.

#### 11.9.2 The road-fragment filter is accepted

`road_fragment_min_rel_area` (default **0.05**, `contracts.py`) adds a
*relative* constraint on top of the existing absolute one
(`0.4% × H × W`): a road connected component smaller than
`0.05 × (largest component)` is dropped.

**Why 0.05 and not 0.12.** `scripts/diag_road_fragments.py` measured real
near-field road broken by lane lines down to **9.83%** of the main component.
A 0.12 floor would have deleted that genuine road. The default is pinned below
the measured value, and `test_default_threshold_is_below_measured_real_band`
fails if anyone raises it without re-measuring.

**What it actually removes.** On the three original photos, only
`night_big_arrow` changes: an isolated 100×138 block at 80–90% height /
92–100% width (9,005 px, 2.45% of the main component) is dropped. The other two
photos are unchanged. That block is a genuine dangling island, not road.

**A correction to the record.** The "top-left sky fragment / bottom-right
dashboard fragment" reported in §11.8 was read off a *diagnostic quad render*
(`render_diagnostic_quad` stacks four renderings of the same frame), not off an
original photograph. Those panels' green regions are the renderer's own output
for the panels below the first, not false positives in the source image. The
four-panel image is therefore not valid evidence for this filter, and is not
used as such. This is stated here because the earlier §11.8 wording implied
otherwise.

**No regression.** Full five-gate re-run with the filter active
(`data/road_perception_eval/v4post_fivegates.json`):

| metric | V4 | V4-post | delta |
|---|---|---|---|
| comma line IoU | 0.48510 | 0.48510 | 0 |
| comma night line IoU | 0.50070 | 0.50070 | 0 |
| empty_line rate | 0.02809 | 0.02809 | 0 |
| BDD road IoU | 0.90860 | **0.90870** | +0.00010 |
| offroad line FP | 1.03e-4 | 1.03e-4 | 0 |
| RLMD val IoU | 0.48550 | 0.48550 | 0 |
| all six subclass IoUs | — | — | unchanged |

The five external gates remain 5/5, BDD road IoU improves marginally, and every
subclass IoU is bit-identical. The filter is a no-op on the evaluation suites
and only affects dangling islands.

**V4-post final standing: still 6/8.** The fragment filter is an appearance fix,
not a criterion. `arrow_or_symbol` stays 0.2062 and `crosswalk_or_stop` stays
0.4885. V4/V4-post remain **not accepted**; V3c stays the locked deliverable and
Stage 8 the compliance flagship.

#### 11.9.3 Recorded for Phase 2, not acted on

**87.7% of RLMD's class-6 ground truth is not a directional arrow** (waiting
zone 30.2%, parking lot 19.2%, motor prohibited 15.5%, channelizing line 13.7%;
the five arrow classes together are 12.3%). The ruling explicitly forbids
changing the RLMD evaluation mapping to chase a number — that would be moving
the ruler after seeing the result. This finding is recorded here as the primary
input for a Phase 2 taxonomy rebuild.

Also recorded: RLMD val contains only 4 frames / 1332 px of dashed yellow, and
V4 recovers **0.00%** of it. That figure has no statistical meaning in either
direction and must be reported as UNKNOWN, not as "dashed yellow is bad".

---

## §12. CN-Road-V5-HD: 640×640 fine-tune + a low-confidence-appearance augmentation (2026-11-24)

### 12.0 Why this section exists, and what it is not

Phase 4 Batch 1 (modules 1+2) is committed (d8dadc5 / 94fb02d / 8ea92f5) and
is a **geometry/instance-level** improvement. While accepting it the user
supplied the source clip behind the studio output, which allowed the first
honest measurement of V4 on real night highway footage. That measurement
found the dominant remaining defect is **not** geometry: it is that V4 goes
blind in the bridge-underside stretch (the *location* is descriptive; §12.1
shows the *cause* is not darkness).

This section preregisters the remedy. Nothing here is written after seeing a
V5 result — no V5 run exists yet.

### 12.1 The measured defect (evidence, before any change)

Source clip `抖音20261123-773987.mp4` (1280×720, 792 frames), mapped 1:1 to
the 600-frame studio output. Mapping was rebuilt strictly
(`data/_tmp_repro/verify_06f95/mapping.json`); an earlier whole-frame
thumbnail match that claimed "1:1 over all 600 frames" was **wrong** and is
withdrawn — the output covers source frames 0..550 only.

V4 (768 long side, line_prob_threshold 0.54, EMA alpha 0.55, motion_align on),
60 samples, ground truth restricted to an eroded `road_mask`:

| metric | p10 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|
| recall (proxy GT) | 7.0% | 17.9% | 45.2% | 60.5% | 65.2% |
| over-detection (proxy GT) | 5.9% | 12.0% | 19.5% | 26.7% | 43.8% |

The proxy GT counts the ego-hood specular highlight as paint, so true recall
is **higher** and over-detection **lower** than these numbers. These are
directional, not precise, and must be quoted that way.

The six worst frames are all inside source 295–415 (bridge underside):

| source frame | recall | predicted px |
|---|---|---|
| 355 | **0.0%** | 0 |
| 345 | 0.1% | 20 |
| 415 | 0.7% | 1589 |
| 305 | 0.8% | 149 |
| 295 | 1.3% | 533 |
| 335 | 3.2% | 844 |

Frame 355 was inspected directly: a wide crosswalk, a stop line and dashed
lanes are **plainly visible** in the source. This is model blindness, not
absence of targets.

### 12.2 Why the obvious remedy (LAB-L lifting) is already ruled out

The first hypothesis was that local highlight had pulled camera AE down and
pushed the road into a normalisation dead zone, so lifting L in LAB (leaving
A/B untouched to protect yellow/white hue) should recover the region.

Probe: `data/_tmp_repro/verify_06f95/probe_lift.py`, read-only, evaluated with
the **same** `eval_comma10k_suite` and the same sealed holdout as
`v4post_fivegates.json`. Baseline reproduced exactly (night IoU 0.5007,
P 0.6835, R 0.6517), so the ruler is identical.

| config | night IoU | night P | night R | dark-stretch median px |
|---|---|---|---|---|
| baseline (no lift) | **0.5007** | **0.6835** | 0.6517 | 3924 |
| gain 0.15 γ 1.0 | 0.4975 (−0.0032) | 0.6826 | 0.6473 | 4164 (+6%) |
| gain 0.15 γ 0.8 | 0.4983 (−0.0024) | 0.6815 | 0.6495 | 4396 (+12%) |
| gain 0.30 γ 1.0 | — | — | — | 3306 (−16%) |
| gain 0.50 γ 1.0 | — | — | — | 2897 (−26%), empty frames 4→14 |

The extra dark-stretch pixels were then decomposed against the proxy GT over
sources 295..415:

- true-paint hits: **−1538 px (worse)**
- false positives: **−14812 px (also lower)**

So lifting does **not** let the model see more paint; it merely suppresses
some false positives, while costing night IoU and precision on the sealed
set. **Verdict: negative result, rejected as a remedy.** It is recorded here
rather than deleted, per the standing rule that negative evidence is kept.

Decisive statistic that reframes the problem — sharpness is *higher* in the
dark stretch than in the bright stretch:

| source frame | road mean | road std | avg abs Laplacian |
|---|---|---|---|
| 30 | 30.5 | 29.6 | 5.10 |
| 200 | 25.1 | 22.0 | 4.12 |
| 245 | 34.9 | 30.6 | 4.70 |
| 335 | 29.0 | 28.8 | 5.93 |
| 355 | 29.9 | 28.8 | 5.37 |
| 415 | 34.4 | 32.4 | 6.13 |

Edge contrast survives, so the signal is not lost — which is why a runtime
transfer function cannot help (§12.2 confirms this empirically).

**Correction (2026-11-24, after further probing). The "low light" causal
reading above is NOT supported and must not be carried forward.** Two
follow-up measurements overturn it:

1. *Brightness does not separate blind from working frames.* Comparing per-frame
   road-band means across the clip:

   | source frame | road mean | road p99 | line px | status |
   |---|---|---|---|---|
   | 100 | **22.4** | 129 | 9270 | works (and is the **darkest** of the set) |
   | 150 | 47.5 | 159 | 23743 | works |
   | 300 | 34.3 | 213 | 12 | blind |
   | 330 | 30.2 | 224 | 0 | blind |
   | 356 | 30.2 | 215 | 0 | blind |
   | 400 | 39.9 | 218 | 15457 | works |

   Frame 100 is darker than every blind frame and detects 9270 px. Frame 330 is
   brighter and detects nothing. "Too dark" is therefore **falsified as the
   cause**. Within the dark stretch itself the road mean (p50 31.0) is
   *higher* than the whole-clip median (29.4).

2. *The failure is an internal confidence collapse, and it is input-dependent,
   not temporal.* Reading the network's own `line_logits` probability map for
   those frames (768 long side, config unchanged):

   | source frame | line P p99 | line P p99.9 | max |
   |---|---|---|---|
   | 100 (works) | 0.651 | 0.998 | 1.000 |
   | 240 (works) | 0.962 | 0.999 | 1.000 |
   | 320 (blind) | **0.0014** | 0.0089 | **0.093** |
   | 340 (blind) | 0.0061 | 0.3214 | 0.943 |
   | 350 (blind) | 0.0027 | 0.1213 | 0.709 |
   | 400 (works) | 0.951 | 0.983 | 0.991 |

   At frame 320 the **maximum** probability anywhere in the image is 0.093.
   No threshold change can recover that: lowering the cut to 0.01 still leaves
   almost nothing, because the distribution has collapsed rather than shifted.
   Re-running the same frames **single-frame with EMA disabled** reproduces the
   collapse (frame 320 max 0.093; frame 360 max 0.996), so this is a property
   of the network's response to those inputs, **not** temporal state pollution
   from module 2's tracker.

   `road_logits` stays healthy throughout (~110k–128k px above 0.5 in every
   frame, blind or not), so the backbone has not failed globally — it is the
   line/symbol branch that collapses on this appearance.

3. *Marking geometry does not separate them either.* Over the clip the source
   contains 33k–48k px of high-contrast bright structure per frame, with
   connected-component median heights of 9–13 px in **both** blind and working
   frames, and near-field component counts of 6–47 in both. So "the blind
   frames simply have smaller/fewer far markings" is also not supported.

**What this leaves as the operative hypothesis:** a specific appearance
combination in these frames drives the line/symbol decoder out of
distribution, and the only instrument that can change it is **training**
exposure to that appearance. The exact covariate is still UNKNOWN — measured
candidates that differ between the two groups are saturation (SAT p50 98 vs
74) and road p99 (215–224 vs 129–159), but this section does **not** claim
either is causal, and §12.6 criterion 12 is written to be satisfiable by any
mechanism that actually raises true-paint hits.

The numbers in §12.1 (0–3% recall over 295–415) remain correct; only the
"because it is dark" explanation is withdrawn.

### 12.3 Why the existing dark augmentation does not cover this case

`road_perception/augmentations.py` step (3) darkens with `gamma ∈ [1.4, 2.7]`,
`scale_dark ∈ [0.28, 0.68]` **and adds Gaussian noise** `σ ∈ [4, 15]`.

That simulation does not match the measured target: the blind frames keep high
local contrast (Laplacian 5.4–6.1, *above* the working frames) and carry no
injected sensor noise, and §12.1 shows they are not the darkest frames at all.
The existing transform is therefore training on a covariate that does not
separate the classes. The new transform (§12.4.1) is complementary and is
added under its own flag; the existing transform is left untouched.

### 12.4 Change to make (three parts, all behind explicit flags)

**12.4.1 `lowconfidence_appearance` augmentation (new, independent RNG seed)**

**Design revision, same day as §12.1's correction.** The original draft of
this subsection targeted "post-augmentation road mean 20–35" on the
assumption that darkness was causal. §12.1 falsifies that (frame 100 is darker
than every blind frame and works). Retargeting the augmentation at "make it
dark" would therefore be optimising a covariate that does not separate the
classes, which is the classic way to get an augmentation that costs accuracy
and buys nothing.

What the augmentation targets instead is the **measured appearance gap between
blind and working frames**, deliberately without asserting which covariate is
causal:

1. **Level reduction without contrast loss.** Multiply the road region by
   `s ∈ [0.55, 0.85]` in linear space, **no gamma compression**. This is
   milder than the original draft (0.30–0.55) precisely because the target
   population is *not* the darkest frames — the blind frames sit at road mean
   30–35 while a working frame sits at 22.
2. **Add local specular contrast so road `p99` rises into the blind range.**
   This direction was **corrected before freezing**: the first draft said
   "compress the top of the range", which was backwards. Measured, the blind
   frames have road `p99` **213–224**, i.e. *higher* than the working frames'
   **129–159**. Compressing highlights would move augmented samples *away*
   from the blind appearance and *toward* the working one — the exact opposite
   of the goal. The transform must instead **raise** `p99`: add several small,
   high-contrast local reflections inside the road region (specular pool
   edges / wet-asphalt glints), scaled so the post-augmentation road `p99`
   lands in **200–230** while the road **mean** stays in 25–40. That "mid-low
   mean + high p99 + elevated saturation" combination is what the blind frames
   actually exhibit; a uniform brightening would raise mean and p99 together
   and would not reproduce it.
3. **Saturation perturbation toward the blind group.** Measured SAT p50 is 98
   (blind) vs 74 (working). Apply a mild saturation gain
   `k ∈ [1.05, 1.30]` on the road region; do **not** shift hue (yellow/white
   discriminations depend on hue, and module 1's subclass work already showed
   how sensitive that is).
4. **Do not add Gaussian noise.** The existing transform does
   (`σ ∈ [4, 15]`); the measured blind frames show no such degradation
   (Laplacian 5.4–6.1, *higher* than working frames). Adding noise would train
   on a covariate the target group does not have.
5. **Explicitly no darkening-only mode.** A config that only multiplies by
   `s` is rejected by construction, because §12.1 shows darkness is not
   discriminative.

Because the causal covariate is UNKNOWN (§12.1), this augmentation is a
**hypothesis under test**, not an established fix. If V5-HD fails criterion 12
the honest reading is "this appearance model was wrong", and it is recorded as
a negative result rather than retried with the parameters nudged until it
passes.

Driven by its own `np.random.Generator` seeded from
`--lowconf-appearance-seed` so arms are paired at identical augmentation
streams; a test asserts the stream is reproducible and independent of the main
RNG.

**12.4.2 `--init-full-ckpt PATH`**

Load a full checkpoint's **model** weights (not just an encoder), with strict
key/shape validation against the freshly constructed model, and record the
load report (matched / missing / unexpected / shape-mismatch) into the run
manifest. Any mismatch is a hard error, never a silent partial load.

**12.4.3 `--grad-accum N` and `--per-domain-val-guard`**

- `--grad-accum N`: accumulate N micro-batches before one optimizer step;
  the effective batch is logged. Must be bit-exact-equal to a real batch of
  `N×B` for a fixed seed on a tiny fixture (test asserts max |Δloss| < 1e-6).
- `--per-domain-val-guard`: per-domain validation subsets (`sim`, `comma`,
  `bdd`, `rlmd` as available) each get their own best-checkpoint tracker;
  a checkpoint is only promoted if **no** domain regresses beyond a frozen
  tolerance relative to the previous best. The tolerance is frozen here at
  **0.005 IoU** and applies symmetrically. This exists to stop a 640×640 run
  from trading comma night for sim, which is exactly the failure mode §12.1
  documents in the other direction.

### 12.5 Run recipe (frozen)

| item | value |
|---|---|
| base | `data/road_perception_models/cn_road_v4_s43/best.pt` via `--init-full-ckpt` |
| resolution | **640×640** |
| batch / accumulation | `--batch 4 --grad-accum 2` (effective 8) |
| cache | `G:\fast_cache_768_v4` (reused; no re-export) |
| seed | 43 |
| symbol supervision | unchanged from V4 (same pool, same masks) |
| new augmentation | `lowconfidence_appearance`, seed 43, probability 0.35 |
| other augmentations | unchanged |
| selection | `--per-domain-val-guard`, tolerance 0.005 |
| holdout | sealed; **must not** be used for tuning |

### 12.6 Acceptance thresholds (frozen now, before any run)

All eight V4 criteria carry over unchanged (§11.5). V5-HD must additionally:

| # | criterion | threshold |
|---|---|---|
| 9 | `arrow_or_symbol` vs V4's 0.2062 | **≥ 0.2062** (no regression) |
| 10 | `crosswalk_or_stop` vs V4's 0.4885 | **≥ 0.4885** (no regression) |
| 11 | comma night line IoU vs V4's 0.5007 | **≥ 0.5007** |
| 12 | dark-stretch true-paint hits (src 295–415, proxy GT) | **> V4's 61623 px**, and false positives must not rise more than 10% |

Criterion 12 is the one that matters and is deliberately expressed on the
**decomposition** from §12.2, not on raw predicted pixels — §12.2 shows raw
pixel count can rise while hits fall, so it is not an admissible metric.

**V5-HD is not accepted unless criteria 1–12 all pass.** Partial passage is
reported as a partial pass with the failing rows named; it does not become a
new flagship, and V4/V4-post remain unaccepted regardless.

### 12.7 What is UNKNOWN going in

- Whether 640×640 helps at all on a 1280×720 source that is already downscaled;
  the extra resolution could be neutral or negative for distant symbols.
- Whether the low-confidence-appearance augmentation generalises to the **other** night
  scenes in the clip (early frames are lit intersections, not bridge
  undersides). If it overfits to one lighting condition, criterion 11 will
  catch it and the run fails.
- ~~Whether `G:\fast_cache_768_v4` can be reused at 640 without a re-export.~~
  **RESOLVED (2026-11-24, before any training run).** The cache is reusable;
  no re-export is needed. Verified two ways:
  1. Cache contents are **variable-size original-aspect** arrays, not fixed
     768 tensors — a sampled `comma10k/train` entry is `rgb (481, 768, 3)`,
     `road/lane/symbol/sub (481, 768)`. The long side is 768, but the short
     side varies per sample.
  2. A 2-sample smoke load through `FastCacheDataset(..., out_h=640,
     out_w=640, augmentor=None)` returns exactly the expected shapes:
     `image (3, 640, 640)`, `road/line/subclass/lane/symbol (640, 640)`,
     `qual_mask (4,)`. The same dataset at `out_h=out_w=768` returns
     `(768, 768)`, so the resize path is driven by the constructor argument
     and not by any baked-in cache size.

  The `n=2400` train count is unchanged at both resolutions. This removes the
  "640 cache export" prerequisite from the run plan in §12.5.
- The studio output's stride-1 mapping is verified only up to source frame 550;
  any `max_frames` truncation beyond that is not covered by this analysis.

### 12.8 Implementation findings (recorded 2026-11-24, before the run finished)

These were discovered while implementing §12.4.1–§12.4.3 and are recorded here
so they are not re-learned later. None of them changes a frozen threshold.

**12.8.1 The `lowconfidence_appearance` target is achievable but not for
saturated inputs.** Frozen target: road `p99` ∈ [200, 230], road mean ∈
[25, 40], with `s ∈ [0.55, 0.85]` (§12.4.1 item 1). Measured on the real
training cache, 3 samples per domain × 20 seeds (400 non-saturated cases):

| quantity | result |
|---|---|
| `p99` in band | **400/400 = 100%** (p05 206, p50 220, p95 229) |
| mean in band, dark-段 samples (base mean 30–50) | 397/400 = 99.3% (worst 40.7) |
| mean in band, bright samples (base mean 80–124) | 0% — **correctly skipped** |

Two implementation facts worth keeping:

1. **The glare pools must cover strictly more than 1% of the road pixels.**
   At exactly 1%, `p99` sits on the boundary between the dark bulk and the
   core and `np.percentile` interpolates it back down (measured p99 147–165
   on inputs whose base p99 was 185). The implementation targets 1.6–2.4%.
2. **The transform only ever raises `p99`; it never compresses highlights.**
   For inputs whose base `p99` is already 254 (`ceymo/train/1.npz`), the
   frozen `s` range cannot bring it into [200, 230] and the sample stays at
   253. Pushing it down would be the direction §12.4.1 explicitly rejects, so
   this is recorded as a known boundary, not a defect. Those bright samples
   are also outside the target population (real blind frames sit at road mean
   30–35), and `p = 0.35` means they are skipped most of the time anyway.

**12.8.2 `RLMD` and `CEYMO` carry no road annotation.** Their `road` channel
is `255` (IGNORE) across the whole image. A naive `road == 1` gate therefore
turns the augmentation into a no-op on 2 of the 4 domains. The implementation
falls back to the lower 55% of the frame, using the same rule as
`scripts/mine_hard_frames._road_roi`, and additionally falls back when the
`road == 1` area is too small to support a `p99` estimate
(`< max(2000, 0.5% of pixels)`; one BDD sample has only **71 px** of
`road == 1`).

**12.8.3 `--per-domain-val-guard` cannot cover BDD or CEYMO — they have no
line GT.** This is the finding with the most consequence for how §12.6 must
be read:

| domain | val frames | frames with `line == 1` GT |
|---|---|---|
| `comma10k` | 276 | 253 |
| `rlmd` | 78 | 78 |
| `bdd100k_seg` | 964 | **0** |
| `ceymo` | 252 | **0** |

So the guard's `ok` verdict covers **comma and rlmd only**. BDD and CEYMO
appear in the log as `(UNKNOWN)` and are excluded from the ok/veto decision.
Two successive implementations were wrong here and both were caught during
this work:

- Comparing `line_iou` directly treats `0.0` as a baseline, so any later
  non-zero value reads as an improvement — the domains were never guarded,
  while the log showed `guard=ok`.
- Using `line_union_px == 0` as the "no GT" test misses BDD, whose
  `line_union_px` is **9271** because `line_union = |pred ∪ gt|` degenerates
  to the prediction count when GT is empty.

The correct gate is `frames_with_gt_line == 0`, which depends only on GT.
Regression tests cover both failure modes
(`test_domain_without_line_gt_is_unknown_not_pass`,
`test_bdd_shape_no_gt_but_nonzero_pred_union_is_unknown`).

**Consequence for §12.6:** criteria 1–12 are measured on the sealed holdout
and on the `src 295–415` clip, **not** on these internal validation splits,
so this does not change any acceptance number. It does mean the internal
per-domain guard provides no protection for BDD/CEYMO, and no claim that
"all domains were guarded" may be made.

**12.8.4 §12.4.3's `|Δloss| < 1e-6` is not satisfiable by this loss
function.** `ChannelQualifiedRoadLoss` contains OHEM (`topk` over the hardest
20% of valid pixels) and a Tversky term normalised over the whole batch, so
its value depends on *which* pixels are in the batch. Slicing the **same 8
samples** into 8 single-sample micro-batches changes the loss by `1.4e-2`,
far above the frozen `1e-6`. This is a property of the loss, not of gradient
accumulation: a plain additive cross-entropy reference loss reproduces to
`7.5e-9` under the identical slicing. The equivalence test therefore uses the
additive reference loss, and a separate test
(`test_batch_dependent_loss_cannot_satisfy_the_criterion`) pins the fact so
the threshold is not silently relaxed later. The gradient-scaling semantics
(`loss / N` per micro-batch, step only at the window end, counter reset) are
pinned by `_accum_decision` unit tests.

**12.8.5 The equivalence check must freeze more than BatchNorm.** The
review comment predicted a `BatchNorm2d` false failure; the actual model has
15 `BatchNorm2d` **and 32 `Dropout`** layers, and in `train()` the dropout
masks differ per micro-batch, which is the larger effect. `model.eval()`
freezes both. Measured: in `eval()` the forward is batch-size invariant to
`7.3e-8`; in `train()` the sliced-vs-full loss differs by more than `1e-6`.

### 12.9 V5-HD result: **not accepted**, and the run was invalidated by four implementation defects (2026-11-24)

`cn_road_v5_hd_s43` completed all 35/35 epochs (`total_elapsed_s` 8547.71,
`status: done`) and is **not accepted**. Five of the eight carried-over V4
criteria and two of the four V5-specific criteria fail. More importantly, the
training run itself was **invalid** — the checkpoint it produced is not a valid
test of §12.4.1's augmentation hypothesis, because four implementation defects
in the fine-tune harness (three reported by the reviewer, one found while
archiving) corrupted the optimisation. Both facts are recorded here.

**Nothing is deleted.** The failure artifacts are preserved at
`data/road_perception_eval/v5hd_archive_20261124/`:

| file | bytes | sha256 (first 32) |
|---|---|---|
| `train_history.json` | 93190 | `36c75ac9fefb3cc44bd9641d8341b26f` |
| `train.log` | 3835 | `308074cc74d162b15d49507d1aa32942` |
| `gates.json` | 4352 | `5f11c91f0ccb7f62e2a32e2c478facc8` |
| `symbol_frac.json` | 3714 | (criterion 6, see 12.9.1) |
| `sweep_v4_full.json` | 83007 | `1e91003337f5aecf3b184ae24b907477` |
| `sweep_v5hd_full.json` | 83013 | `a98359fd1bb96b8c5feb45e315e0ad88` |

Checkpoints are left in place, not moved or pruned:

| file | sha256 |
|---|---|
| `cn_road_v4_s43/best.pt` (baseline) | `7900885d8a4b7cce…dabd75dd` |
| `cn_road_v5_hd_s43/best.pt` (ep 1) | `3507464c4294dfd1…ebfd07` |
| `cn_road_v5_hd_s43/last.pt` (ep 35) | `5e711fbfc27f5093…764e22` |

`best.pt` is the **epoch-1** checkpoint: the per-domain guard vetoed every
later epoch, so no epoch after 1 was ever promoted. `last.pt` is epoch 35.

#### 12.9.1 Criterion-by-criterion result

Gates were evaluated with `eval_cross_domain`'s suite functions directly
(`data/_tmp_repro/verify_06f95/eval_gates_v5hd.py`), at `infer_long_side=768`,
`line_prob_threshold=0.54`, on the same frozen holdouts as V4. The Sim foldC
suite is **not** evaluated (its groups json
`I:\projects\tmp_stage3p\out_final71_groups.json` no longer exists on disk), so
the sim arm is UNKNOWN and is not counted either way.

**Ruler check — V4 reproduces its frozen record exactly**, so the comparison is
valid:

| # | criterion | threshold | V4 frozen | V4 this pass | V5-HD | verdict |
|---|---|---|---|---|---|---|
| 1 | comma line IoU | ≥ 0.48 | 0.4851 | **0.4851** | **0.4487** | **FAIL** |
| 2 | comma night line IoU | ≥ 0.49 | 0.5007 | **0.5007** | **0.4687** | **FAIL** |
| 3 | empty_line_rate | ≤ 0.05 | 0.0281 | **0.02809** | **0.05618** | **FAIL** |
| 4 | BDD road IoU | ≥ 0.90 | 0.9087 | **0.9087** | **0.8714** | **FAIL** |
| 5 | offroad line FP | ≤ 2e-4 | 0.0001 | **0.000103** | 0.000082 | PASS |
| 6 | comma `symbol_frac` p50 | ≤ 0.01 | 0.0 | **0.0** | **0.0** | PASS |
| 7 | RLMD `arrow_or_symbol` | ≥ 0.25 | 0.2062 | 0.2072 | **0.1577** | **FAIL** |
| 8 | RLMD `crosswalk_or_stop` | ≥ 0.50 | 0.4885 | 0.4893 | 0.5161 | PASS |
| 9 | `arrow_or_symbol` vs V4 | ≥ 0.2062 | 0.2062 | 0.2072 | **0.1577** | **FAIL** |
| 10 | `crosswalk_or_stop` vs V4 | ≥ 0.4885 | 0.4885 | 0.4893 | 0.5161 | PASS |
| 11 | comma night line IoU vs V4 | ≥ 0.5007 | 0.5007 | 0.5007 | **0.4687** | **FAIL** |
| 12 | dark-stretch true-paint hits | > V4, FP +≤10% | 61623 px | 193839 px | 226830 px | PASS with caveat (12.9.6) |

**Summary: 5 PASS, 7 FAIL. V5-HD is not accepted.**

Three things must be said plainly:

- **Criterion 7 was never achievable by V5-HD as framed.** §11.5 froze
  `arrow_or_symbol ≥ 0.25` for V4, and V4 itself scored **0.2072** — it failed
  its own criterion 7 (§11.8 records V4 as 6/8). §12.6 then restated #9 as
  "≥ V4's 0.2062, no regression". V5-HD's 0.1577 fails **both** the absolute
  criterion and the no-regression restatement. The absolute criterion remains
  unmet by every arm to date.
- **Criteria 1–4 reproduce bit-for-bit for V4 and fail for V5-HD.** The
  V5-HD losses are not marginal except #3 (`0.0562` vs `0.05`) and #4
  (`0.8714` vs `0.90`); #1/#2/#11 are 0.03–0.03 below.
- **Gate values for the RLMD subclass block moved by ~0.001** against the
  frozen record (`0.4893` vs `0.4885`, `0.2072` vs `0.2062`), because the
  runner now passes `subclass_map` instead of `None` (see 12.9.6). The four
  five-gate numbers reproduce exactly, so this is a subclass-path difference,
  not ruler drift.

#### 12.9.2 Root cause 1 — `total_steps` does not divide by `grad_accum`

`scripts/train_road_perception.py:1275` computed

```python
total_steps = args.epochs * args.steps_per_epoch   # 35 * 200 = 7000
```

but `--grad-accum 2` advances `scheduler.step()` once per **optimizer** step,
i.e. `ceil(200/2) = 100` times per epoch. Over 35 epochs the scheduler advanced
**3500** times against a `CosineAnnealingLR` with `T_max = 7000 - 120 = 6880`.
The cosine therefore traversed only **half** its period, and the final learning
rate never reached `eta_min`.

Measured in `train_history.json`, and predicted by the formula to 6 digits:

| quantity | value |
|---|---|
| `lr_head` at epoch 1 | 0.000300 |
| `lr_head` at epoch 2 (peak, after warmup) | 0.000350 |
| `lr_head` at epoch 35 (observed) | **0.000183** |
| `lr_head` at epoch 35 (predicted by the buggy formula) | **0.00018320** |
| `eta_min = lr * 0.02` | 0.000007 |
| `lr_head` at epoch 35 under the corrected formula | **0.000007** (reaches `eta_min`) |

The clean control is V4's own run, which used the **same code** with
`grad_accum = 1`: its last three `lr_head` values are `1e-5, 8e-6, 7e-6`, i.e.
fully annealed. The only difference is the accumulation flag, and it leaves the
fine-tune stranded at **26× `eta_min`** at the end of training.

#### 12.9.3 Root cause 2 — the learning rate is a from-scratch rate applied to a converged model

`--lr 3.5e-4` is the rate V4 was trained at **from scratch**. V5-HD used the
same rate while initialising from the fully converged V4 (`--init-full-ckpt`,
472/472 keys matched, sha256 `7900885d…`). The damage is visible in the first
four epochs on the internal validation split — the split this run was allowed
to select on:

| epoch | `train_loss.total` | `line_ce` | val `road_iou` | val `line_iou` | guard `real_comma` Δ |
|---|---|---|---|---|---|
| 1 | 0.9286 | 0.0768 | 0.8562 | 0.5505 | 0.0 (baseline) |
| 2 | 0.7646 | 0.0501 | 0.8816 | **0.4836** | **−0.0403** |
| 3 | 0.8123 | 0.0579 | 0.8766 | **0.4421** | **−0.1062** |
| 4 | 0.7074 | 0.0479 | 0.8596 | **0.3902** | **−0.1236** |
| 35 | 0.3275 | 0.0225 | 0.7462 | 0.4021 | −0.1195 |

`train_loss` falls monotonically (0.929 → 0.328) while validation `line_iou`
collapses from 0.5505 to 0.3902 in three epochs and never recovers. That is the
signature of a rate large enough to leave the basin: the training objective is
optimised, the held-out objective is destroyed.

For reference, **V4's own epoch-1 internal `line_iou` was 0.1682**, and V4's
converged value was 0.5605. V5-HD's epoch 1 (0.5505) is already close to V4's
converged score and every later epoch is worse, so there is **no epoch at which
V5-HD improves on the weights it was initialised from**.

#### 12.9.4 Root cause 3 — `batch=4` micro-batches drift the `BatchNorm2d` running statistics

Gradient accumulation accumulates gradients; it does **not** accumulate BN
statistics. With `--batch 4 --grad-accum 2`, every forward pass updates
`running_mean`/`running_var` from a 4-sample micro-batch drawn from four
heterogeneous domains plus the new `lowconfidence_appearance` transform. Those
statistics are what `eval()` uses, so the model evaluated on validation is not
the model that was trained.

Measured on the archived checkpoints, over all 15 `BatchNorm2d` layers:

| checkpoint | median max\|Δrunning_mean\| | layers with max\|Δmean\| > 1.0 | median max\|Δrunning_var\| | max \|Δrunning_var\| |
|---|---|---|---|---|
| `best.pt` (ep 1) | 0.2366 | 2 / 15 | — | — |
| `last.pt` (ep 35) | **1.3437** | **9 / 15** | **7.7460** | **181.24** |

The drift is not a rounding artifact. V4's `running_var` spans
`0.0136 .. 80.71`; V5's spans `0.0067 .. 248.09` — one layer's variance
estimate nearly tripled. The worst offenders sit directly on the line/symbol
path:

| layer | V4 \|mean\| | max\|Δmean\| ep35 |
|---|---|---|
| `fuse_pyramid.0.block.1` | 2.4108 | **5.6515** |
| `smooth4.block.1` | 1.0375 | **3.9272** |
| `refine_half.0.block.1` | 1.9059 | **3.8194** |
| `subclass_head.0.block.1` | 1.2060 | **3.5828** |
| `road_head.0.block.1` | 1.3977 | **2.8585** |

This is exactly the `train_loss`-down / `eval()`-`road_iou`-down split the
reviewer described, and it explains why `road_iou` swings between 0.3271 and
0.8816 across epochs while the training loss falls smoothly. It is
**independent of root cause 1** — fixing the schedule alone would not have
prevented it.

The remedy is a `--freeze-bn` flag: put every `nn.BatchNorm2d` into `eval()`
mode during training so V4's running statistics are locked, while the affine
weights still receive gradients normally. §12.8.5 records the complementary
finding that `model.eval()` also freezes 32 `Dropout` layers, which is the
larger of the two effects and is desirable for the same reason.

#### 12.9.5 Root cause 4 (found while archiving) — the guard's baseline is the *first post-update* epoch, not the initial weights

`--per-domain-val-guard` is supposed to veto a checkpoint that regresses any
domain. It reads:

```python
if per_domain_baseline is None:
    per_domain_baseline = per_domain      # first epoch becomes the baseline
```

That baseline is measured **after** epoch 1's optimiser steps have already been
applied. With `--lr 3.5e-4` epoch 1 is precisely the epoch that does the damage
(root cause 2: `real_comma` Δ −0.0403 first appears at epoch 2, i.e. relative
to the already-damaged epoch 1). The guard's reference point is therefore a
**corrupted state**, and the run logs `guard=ok` for a model that has already
lost line IoU on comma and RLMD before selection begins.

Consequence, stated plainly: **the guard did not protect anything in this
run.** It reported `real_comma: regressed` from epoch 2 onwards, which is true,
but the baseline it compared against was not V4.

The fix is to evaluate the per-domain baseline **before training**, from the
`--init-full-ckpt` weights, and use that as the reference. The epoch-1
`baseline` rows in the archived history are recorded as-is and are **not**
rewritten; they document the defect.

Two smaller defects in the same block, both of which made the run harder to
read:

- **`real_ceymo`'s `road_iou` is 0.0 in every epoch** because CEYMO has no
  `road` annotation (§12.8.2). It is correctly marked `unknown(no_line_gt)`
  for the line criterion, but its `road_iou` contribution to
  `selection_score` is a structural zero, not a measurement.
- **`real_bdd`/`real_ceymo` report `line_union_px` of 9569/0 at epoch 1 and
  48981/0 at epoch 35** despite `frames_with_gt_line == 0`, i.e. the union
  tracks **prediction volume** — exactly the trap §12.8.3 documents. No
  decision used it, but it is another reason `frames_with_gt_line` is the only
  admissible gate.

#### 12.9.6 Criterion 12: passes, but the frozen baseline does not reproduce

The dark stretch is `src 295–415`, 121 sampled frames of a 551-frame stride-1
sweep with sequential EMA replay:

| arm | frames | GT paint px | hit px | pred px | recall | FP px | FP share |
|---|---|---|---|---|---|---|---|
| V4 | 121 | 964409 | **193839** | 664113 | 20.10% | 242079 | 36.5% |
| V5-HD | 121 | 984960 | **226830** | 676335 | 23.03% | 229973 | 34.0% |

- **Hits: +32991 px (+17.0%) over V4 → PASS.**
- **False positives: 229973 vs 242079 = −5.0%, inside the +10% allowance → PASS.**

**The discrepancy that must be reported, not explained away:** §12.6 froze
V4's baseline at **61623 px**, but the same sweep re-measures it at
**193839 px**, a factor of 3.1. The original 61623 came from a different
measurement pass whose exact window and ROI erosion are not recorded in this
document. What **is** established is that the comparison is apples-to-apples:
both arms ran the same script, same checkpoint-loading path, same proxy-GT
function, same frame window, same EMA. The **direction** (+17% hits, −5% FP) is
therefore admissible evidence; the **absolute** figure relative to 61623 is
not, and criterion 12 is recorded as **PASS with baseline caveat**, not as a
clean pass.

This is also a **proxy** GT (bright neutral local-contrast pixels inside an
eroded road mask), not human annotation. It is admissible for A/B comparison
between two arms and **not** admissible as a quality claim about either arm
alone.

One more honest limitation: this is the criterion that most directly tests
§12.4.1, and it passes on a model whose other capabilities collapsed. Since
V5-HD fails criteria 1–4, 9 and 11, the augmentation is **not** validated by
this run. The correct reading is "the augmentation did not prevent the
collapse, and this run cannot say whether it helped."

#### 12.9.7 What this run does **not** establish

- **It is not evidence that `lowconfidence_appearance` is wrong.** The run was
  invalidated by root causes 1–4 before the augmentation could be tested
  fairly. Its unit tests and the 400/400 `p99` measurement (§12.8.1) stand; its
  *training* effect is UNKNOWN.
- **It is not evidence that 640×640 is wrong.** Resolution was not varied.
- **It is not a new baseline and it is not promoted.** V4/V4-post remain
  unaccepted per §11.8/§11.9; V5-HD does not replace them.
- **The dark-stretch criterion's frozen baseline is now in question.** The
  61623 figure should be re-frozen from a recorded sweep before it is used
  again; this document does not do that retroactively.

#### 12.9.8 Corrective plan (preregistered separately as §12.10)

1. Fix `total_steps` to use `opt_steps_per_epoch = ceil(steps_per_epoch /
   grad_accum)`, with a unit test asserting the final epoch's `lr` anneals to
   near `eta_min`.
2. Drop the fine-tune rate to `--lr 8e-5`. The from-scratch rate does not
   apply to a converged initialisation.
3. Add `--freeze-bn`, with a unit test asserting every `BatchNorm2d`'s
   `running_mean`/`running_var` is byte-identical before and after a training
   step **and** that conv/BN affine weights still receive gradients.
4. Evaluate the per-domain guard baseline **before** training, from the
   `--init-full-ckpt` weights (root cause 4).
5. Re-run as `cn_road_v5_hd_r2_s43`: `--lr 8e-5 --freeze-bn --epochs 18
   --steps-per-epoch 200`, same seed 43, same cache, same augmentation; report
   all 12 criteria.

### 12.10 V5-HD-r2 preregistration — the corrected fine-tune (frozen before the run)

Written **before** the r2 run starts. It supersedes nothing in §12.5/§12.6: the
same 12 criteria and the same thresholds apply unchanged. What changes is the
optimisation harness, which §12.9 showed was broken in four places.

#### 12.10.1 What is different from the V5-HD run

| item | V5-HD (§12.5) | V5-HD-r2 | why |
|---|---|---|---|
| `--lr` | 3.5e-4 | **8e-5** | §12.9.3: the from-scratch rate scatters a converged init |
| `--freeze-bn` | absent | **on** | §12.9.4: 4-sample micro-batches drift BN running stats |
| `total_steps` | `epochs*steps_per_epoch` | **`epochs*ceil(steps_per_epoch/grad_accum)`** | §12.9.2: cosine only half-traversed |
| guard baseline | first epoch, post-update | **pre-train, from `--init-full-ckpt`** | §12.9.5: the reference was a corrupted state |
| `--epochs` | 35 | **18** | shorter schedule; with the anneal fixed, 18 epochs reach `eta_min` |
| `--steps-per-epoch` | 200 | 200 | unchanged |
| `--batch` / `--grad-accum` | 4 / 2 | 4 / 2 | unchanged (effective 8) |
| base checkpoint | V4 `best.pt` | V4 `best.pt`, same sha256 `7900885d…` | unchanged |
| seed | 43 | 43 | unchanged |
| resolution | §12.5 froze 640×640; **not recorded in the run's artifacts** (see 12.10.4) | **640×640, recorded in `train_history.json` and the ckpt** | reproducibility gap closed |
| augmentation | `lowconfidence_appearance` p=0.35, seed 43 | unchanged | the hypothesis under test |
| guard tolerance | 0.005 | 0.005 | unchanged |

Effective total optimizer steps in r2: `18 × ceil(200/2) = 18 × 100 = 1800`.
With the fix, the cosine anneals over `1800 - 120 = 1680` steps and the final
`lr_head` lands on `eta_min = 8e-5 × 0.02 = 1.6e-6`.

#### 12.10.2 Acceptance is unchanged

All 12 criteria of §12.6 (which carries over §11.5's eight) apply **exactly as
frozen**, including:

- #7 `arrow_or_symbol ≥ 0.25`, which **every arm including V4 has failed**;
- #9 `arrow_or_symbol ≥ 0.2062` (no regression vs V4);
- #11 `comma night line IoU ≥ 0.5007`;
- #12 dark-stretch true-paint hits `> V4`, false positives `+≤10%`.

**No threshold is relaxed for r2.** If r2 fails, it is recorded as a failure and
the augmentation hypothesis is reported as unsupported. There is no third
attempt with nudged parameters (§12.4.1 already says this; it is repeated here
because a failed r1 creates exactly the pressure that produces silent retries).

Two criteria carry the measurement caveats recorded in §12.9.1 and §12.9.6 and
they remain in force:

- #12's frozen V4 baseline is **61623 px**, but the recorded sweep re-measures
  it at **193839 px**. r2 will be scored against the **recomputed** V4 number
  (same ruler, both arms swept in one pass), and the discrepancy is reported
  alongside the result rather than resolved by picking the more flattering
  number.
- The RLMD subclass criteria (#7–#10) are measured through the runner's
  `subclass_map` output. That path is now correct; the frozen V4 numbers
  (0.2062 / 0.4885) differ from the re-measured V4 (0.2072 / 0.4893) by ~0.001.
  r2's verdict will be reported against **both** the frozen threshold and the
  re-measured baseline, and a criterion is only marked PASS if it clears the
  stricter of the two.

#### 12.10.3 The four harness fixes, and how each is pinned

| fix | unit test | mutation that must be caught |
|---|---|---|
| `total_steps` divides by `grad_accum` | `test_opt_steps_divides_by_grad_accum`, `test_final_lr_anneals_to_eta_min_with_grad_accum` (driven by an **independently computed** step count) | M1: drop the division → 2 tests fail |
| `--freeze-bn` locks running stats | `test_running_stats_are_byte_identical_after_training`, `test_affine_weights_still_receive_gradients` | M2: `track_running_stats=False` → 4 tests fail |
| freeze runs every epoch, after `train()` | `TestFreezeBnCallSite` (AST) | M3: `if freeze_bn and epoch == 1` → 1 test fails |
| guard baseline is pre-train | `test_guard_baseline_is_computed_before_the_epoch_loop` (AST, positive **and** negative assertion) | M4: delete the pre-train block → 1 test fails |

Measured and recorded because the first drafts of two of these tests were
vacuous:

- The first `test_final_lr_anneals_to_eta_min` drove the scheduler for
  `total` steps **taken from the implementation under test**. Under M1 the
  implementation reported 7000, the test fed 7000, and the cosine completed —
  the test passed on the buggy code. It now computes `35 * ceil(200/ga)`
  itself.
- The first version of the AST baseline test only asserted that no assignment
  happened *inside* the loop, so deleting the pre-train block entirely (M4)
  passed. It now also asserts that an assignment with
  `_evaluate_per_domain` on the right-hand side exists *outside* the loop.

#### 12.10.4 Reproducibility gap found while archiving (recorded, not hidden)

The V5-HD launch command was never written to disk, and neither
`train_history.json` (V5-HD schema) nor `train.log` records `--train-h/--train-w`.
§12.5 froze 640×640 and per-epoch wall time (median 242 s over 200 steps at
effective batch 8) is consistent with it, but **the run's own artifacts do not
prove the resolution**. That is a reproducibility failure independent of the
four optimisation defects.

Closed for r2 and onward: `train_history.json` and every checkpoint now carry
`train_hw`, `grad_accum`, `effective_batch`, `opt_steps_per_epoch`,
`total_opt_steps`, `freeze_bn`, `lowconf_appearance_p/seed`,
`init_full_ckpt`, `fast_cache`, and the full `argv`. The V5-HD archive is **not**
retroactively edited to add a resolution it cannot prove; §12.9 states it as
unknown.

#### 12.10.5 Frozen run command

```
.venv/Scripts/python.exe scripts/train_road_perception.py \
  --mode real_only --backbone segformer_b2 \
  --init-full-ckpt data/road_perception_models/cn_road_v4_s43/best.pt \
  --lr 8e-5 --freeze-bn \
  --epochs 18 --steps-per-epoch 200 --batch 4 --grad-accum 2 \
  --train-h 640 --train-w 640 \
  --seed 43 \
  --fast-cache G:/fast_cache_768_v4 \
  --lowconf-appearance-p 0.35 --lowconf-appearance-seed 43 \
  --per-domain-val-guard --per-domain-val-tolerance 0.005 \
  --out data/road_perception_models/cn_road_v5_hd_r2_s43
```

The command is written here **before** execution and will also be captured in
the run's `argv` field, so the archive is self-describing this time.

#### 12.10.6 What is UNKNOWN going in

- Whether `--freeze-bn` is the right call versus raising `--batch` to 8. The
  frozen stats prevent drift but also prevent the model from adapting its
  normalisation to the 640×640 distribution, which is a real (if smaller)
  change of input statistics. If r2 shows `road_iou` collapsing while
  `line_iou` holds, this is the first thing to examine.
- Whether `--lr 8e-5` is low enough. It is 4.4× below the from-scratch rate and
  2× below V4's own peak, but nothing measured pins it. If validation
  `line_iou` still drops in the first two epochs, the rate is still too high.
- Whether 18 epochs is enough to express any benefit from the augmentation. A
  shorter schedule was chosen because the anneal now completes; if r2 ends
  still improving, the schedule was cut short and that is a **negative**
  result for this recipe, not a reason to extend it after seeing the curve.
- Whether the augmentation helps at all. This is the actual hypothesis and it
  remains UNKNOWN until r2's criteria 1–4, 9, 11, 12 are all reported.

### 12.11 V5-HD-r2 result: not accepted, and the run is **invalid** — five frozen V4 flags were never passed (2026-11-25)

`cn_road_v5_hd_r2_s43` was stopped at epoch 4/18 (1370 s) because of a
scheduling constraint, and the four epochs it produced are **not an admissible
test of anything**. §12.10's own acceptance apparatus worked correctly: the
guard vetoed all four epochs, `best_selection_score` stayed at `-1.0`, and
**`best.pt` was never written**. That is the guard doing its job, not a
failure of it.

The reason the run is invalid was found by the reviewer after the fact and is
verified here: the r2 launch command **omitted five flags that V4 was trained
with**, so r2 was not a fine-tune of a comparable recipe. §12.5 said "other
augmentations: unchanged from V4"; the command did not honour that.

**Nothing is deleted.** Artifacts are preserved at
`data/_tmp_repro/v5hd_r2_archive_20261125/`:

| file | bytes | sha256 (first 32) |
|---|---|---|
| `train_history.json` | 18356 | `79200243c9a9bf384409b440a578d912` |
| `train.log` | 1349 | `a7ae337edb0f0cb2f9ec18879763276e` |

| checkpoint | bytes | sha256 |
|---|---|---|
| `cn_road_v5_hd_r2_s43/last.pt` (ep 4) | 103042997 | `c50ddff1…bbcd3af3` |

`last.pt` is kept in place and reads back cleanly (472 tensors). There is no
`best.pt`: the guard vetoed every epoch.

#### 12.11.1 The five omitted flags, verified against r2's own `argv`

r2's `argv` field (added in 1bce91a, and V5-HD lacks it) lists every flag it
ran with. Compared against V4's recorded recipe in §11.8:

| flag | V4 (§11.8) | r2 `argv` |
|---|---|---|
| `--comma-symbol-negatives` | present | **MISSING** |
| `--colored-pavement-p` | `0.22` | **MISSING** |
| `--portrait-p` | `0.30` | **MISSING** |
| `--yellow-paint-p` | `0.25` | **MISSING** |
| `--collapse-guard` | present | **MISSING** |

All five are live on the `--fast-cache` path, not dead flags
(`scripts/train_road_perception.py`): `colored_pavement_p`/`portrait_p`/
`yellow_paint_p`/`comma_symbol_negatives` are forwarded into
`FastCacheDataset`/the augmentor at lines 1153–1157, and
`comma_symbol_negatives` additionally gates the symbol-negative mask at line
698. `collapse_guard` switches the selection score at line 1527. So omitting
them changes the actual training and selection, not just the log.

Two consequences worth separating:

- **The augmentation comparison is broken.** `--colored-pavement-p 0.22`,
  `--portrait-p 0.30` and `--yellow-paint-p 0.25` are three of the four
  augmentations V4 used. Dropping them changes the training distribution in
  ways unrelated to §12.4.1's hypothesis, so no r2 result can be attributed to
  `lowconfidence_appearance`.
- **The selection instrument was disarmed.** Without `--collapse-guard` the
  score is the raw `0.48*line_iou + 0.14*prec + 0.22*road_iou + 0.16*sub`,
  which is exactly the score §11.8 showed is maximised by predicting almost
  nothing. The r2 scores in the table below (`0.61`-`0.62`) are therefore
  **not comparable** to V5-HD's `0.4734` or V4's `0.4716` — different formula.
  This also means the `selection_score` column of r2 must not be quoted
  alongside earlier runs.

#### 12.11.2 The measured consequence: symbol false positives into `line_union`

The reviewer's quantified evidence reproduces exactly. `real_bdd` has
`frames_with_gt_line == 0` (§12.8.3), so its `line_union_px` degenerates to the
prediction count — a direct read-out of how much the model is inventing:

| epoch | `real_bdd.line_union_px` | vs pre-train baseline | `real_comma.line_iou` | `real_rlmd.line_iou` |
|---|---|---|---|---|
| **pre-train (V4)** | **3974** | 1.00× | **0.6681** | **0.5293** |
| 1 | 29903 | **7.52×** | 0.6404 | 0.5100 |
| 2 | 35712 | **8.99×** | 0.6276 | 0.4875 |
| 3 | 21294 | 5.36× | 0.6327 | 0.4764 |
| 4 | 27653 | 6.96× | 0.6316 | 0.4873 |

The 3974 / 29903 / 35712 figures are the reviewer's and they check out
digit-for-digit. Comma10k holds 40% of the quota; without
`--comma-symbol-negatives` its `road == 0` symbol negatives disappear, the
symbol head stops being told "no marking here", and symbol false positives get
fused into the foreground before `line_union` is computed. That is a
mechanism consistent with the measured 7-9× rise, and it is the best available
explanation — but note it is **one step removed from proof**: the run did not
ablate the flag in isolation, so "symbol negatives alone caused this" is an
inference from mechanism plus timing, not a controlled result.

#### 12.11.3 What §12.10 got right, and what it did not cover

Worked as intended:

- **The pre-train guard baseline is what caught this.** Because the baseline
  came from V4's own weights (comma `0.6681`, rlmd `0.5293`) instead of from a
  post-update epoch, every one of r2's four epochs was vetoed on both guarded
  domains. The deltas were `comma −0.0277/−0.0405/−0.0354/−0.0365` and
  `rlmd −0.0193/−0.0418/−0.0529/−0.0420`. Under the old (V5-HD) baseline rule
  epoch 1 would have been recorded as `baseline` and `best.pt` written.
- **`--freeze-bn` held.** §12.11.4.
- **The anneal fix held.** r2's `lr_head` came off warmup at `8.00e-5` and was
  already descending (`6.90e-5 → 8.00e-5 → 7.80e-5 → 7.50e-5`), with
  `opt_steps_per_epoch=100` and `total_opt_steps=1800` recorded.

Not covered by §12.10, and this is the real lesson:

- **§12.10 froze the harness but not the recipe.** It itemised `--lr`,
  `--freeze-bn`, epochs and the guard, and said "augmentation unchanged",
  without enumerating the five flags that "unchanged" implied. A recipe
  expressed as a delta from a previous run is only reproducible if the base
  is restated in full. §12.12 fixes this by listing every flag explicitly.
- **`argv` recording was not enough on its own.** It made this diagnosis
  possible after the run — but nothing compared the recorded `argv` against
  the frozen recipe before the run started. §12.12 adds that check as a
  pre-flight step.

#### 12.11.4 `--freeze-bn` is verified on real training, not just in unit tests

Checked against V4's `best.pt` over all 15 `BatchNorm2d` layers in the ep-4
`last.pt`:

| quantity | result |
|---|---|
| `running_mean` byte-identical (`torch.equal`) | **15 / 15** |
| `running_var` byte-identical | **15 / 15** |
| `num_batches_tracked` identical | **15 / 15** |

For contrast, V5-HD after 35 epochs had **9 / 15** layers with
`max|Δrunning_mean| > 1.0` and a `running_var` max delta of 181. §12.9.4's
defect is closed.

Also consistent with the fix: r2's `road_iou` held at
`0.8954 / 0.8898 / 0.8924 / 0.8892` across four epochs — flat, not the
`0.3271–0.8816` oscillation V5-HD showed. The reviewer's reading of this as
evidence that `--freeze-bn` works is correct, **but it is confounded**: r2 also
used `--lr 8e-5` instead of `3.5e-4`, so "flat road_iou" cannot be attributed
to `--freeze-bn` alone. Both changes were made at once.

#### 12.11.5 The 12 criteria are UNKNOWN for r2

No `best.pt` exists, so there is nothing to evaluate under §12.6. The 12
criteria are **UNKNOWN — NOT RUN**, not "failed" and certainly not "passed".
`last.pt` at epoch 4 is an intermediate state of an invalid recipe; scoring it
against the frozen gates would produce numbers that look like a result and
mean nothing.

### 12.12 V5-HD-r3 preregistration — the last run on this line (frozen before the run, 2026-11-25)

This is the **final run** on the V5-HD line. Whatever it measures is the
conclusion. No fourth attempt, no parameter nudging after seeing the curve.

#### 12.12.1 What is different from r2

r2 was invalid because five frozen V4 flags were absent from its command
(§12.11.1). r3 restores them and drops the learning rate.

| item | V5-HD | r2 | **r3** |
|---|---|---|---|
| `--lr` | 3.5e-4 | 8e-5 | **2.5e-5** (encoder 7.5e-6) |
| `--epochs` | 35 | 18 | **15** |
| `--comma-symbol-negatives` | absent | **absent (invalidating)** | **present** |
| `--colored-pavement-p` | absent | **absent (invalidating)** | **0.22** |
| `--portrait-p` | absent | **absent (invalidating)** | **0.30** |
| `--yellow-paint-p` | absent | **absent (invalidating)** | **0.25** |
| `--collapse-guard` | absent | **absent (invalidating)** | **present** |
| `--freeze-bn` | absent | on | on |
| `--grad-accum` / `--batch` | 2 / 4 | 2 / 4 | **2 / 4** (unchanged) |
| `--group-split` | present | present | present |
| `--domain-quotas` | .17/.40/.25/.18 | same | same |
| augmentation | `lowconfidence_appearance` p=0.35 seed 43 | same | same |
| guard | n/a (baseline was broken) | pre-train | pre-train |

**Note on V5-HD itself:** it too ran without all five flags. So V5-HD was
never a clean test of §12.4.1 either — §12.9 recorded its failure as invalid
for four *different* reasons, and this adds a fifth. The two runs were invalid
in overlapping but not identical ways, which means **no comparison between
V5-HD and r3 isolates the augmentation**. That is stated here, before the run,
so it cannot be discovered conveniently later.

#### 12.12.2 Why `--lr 2.5e-5`

V4 finished at `lr_head = 7e-6` (`eta_min`, §12.9.2). r3 starts its backbone
at `7.5e-6`, which is the same order as where V4 stopped, so the fine-tune
begins at approximately the rate the base model converged at rather than 50×
above it. The head starts at `2.5e-5`. With 1500 optimizer steps the schedule
is `warmup 120 → cosine 1380`, ending at `eta_min = 5e-7`.

This is a judgement, not a measurement: nothing pins 2.5e-5 as optimal. It is
chosen to satisfy the constraint "start near V4's converged rate" and nothing
more. If r3 also fails to reach V4's baseline, the conclusion is that this
fine-tune formulation does not work at any of the three rates tried, **not**
that a fourth rate should be tried.

#### 12.12.3 Why batch stays at 4

r2 measured `batch=4 @ 640` at **11.3 / 12.2 GB** VRAM, so `batch=8` would OOM
on this card. `--grad-accum 2 --freeze-bn` is therefore the only available way
to get an effective batch of 8 at 640. `road_iou` held at
`0.889–0.895` across r2's four epochs, consistent with BN being stable —
**confounded** with the lower lr, and recorded as such (§12.11.4).

#### 12.12.4 Acceptance: all 12 criteria, unchanged, reported as N/12

Every threshold in §12.6 (which carries over §11.5's eight) applies **exactly
as frozen** and will be reported as `N/12` with each row named. Nothing is
relaxed, nothing is re-expressed.

Two rows already have a known outcome and are stated now so the report cannot
look like a surprise later:

- **#7 `arrow_or_symbol ≥ 0.25` will almost certainly FAIL.** §11.9.3 measured
  that **87.7% of RLMD's class-6 ground truth is not a directional arrow**
  (waiting-area and stop-line material is folded into the same class), so the
  ceiling for an arrow detector on this metric is low by construction. V4 —
  the arm everything is compared to — scored **0.2072**. This criterion has
  never been met by any arm. If r3 clears it that is a genuine surprise and
  will be reported as one.
- **The measurement caveats of §12.9.1 / §12.9.6 stay in force.** #12's frozen
  V4 baseline (61623 px) does not reproduce (recomputed 193839 px); r3 will be
  scored against the recomputed number in the same sweep as V4, with the
  discrepancy reported alongside. RLMD subclass criteria will be reported
  against both the frozen threshold and the re-measured baseline, and a row
  only counts as PASS if it clears the stricter of the two.

**The Sim foldC arm remains UNKNOWN** — its groups json is not on disk. It is
not counted as a pass or a fail.

#### 12.12.5 Frozen run command

```
.venv/Scripts/python.exe scripts/train_road_perception.py \
  --mode real_only --backbone segformer_b2 \
  --init-full-ckpt data/road_perception_models/cn_road_v4_s43/best.pt \
  --lr 2.5e-5 --freeze-bn \
  --epochs 15 --steps-per-epoch 200 --batch 4 --grad-accum 2 \
  --train-h 640 --train-w 640 \
  --seed 43 \
  --fast-cache G:/fast_cache_768_v4 \
  --group-split \
  --domain-quotas real_rlmd=0.17,real_comma=0.40,real_bdd=0.25,real_ceymo=0.18 \
  --comma-symbol-negatives \
  --colored-pavement-p 0.22 --portrait-p 0.30 --yellow-paint-p 0.25 \
  --collapse-guard \
  --lowconf-appearance-p 0.35 --lowconf-appearance-seed 43 \
  --per-domain-val-guard --per-domain-val-tolerance 0.005 \
  --num-workers 6 --no-ram-cache \
  --out data/road_perception_models/cn_road_v5_hd_r3_s43
```

#### 12.12.6 Pre-flight check, run **before** training starts

Because the r2 failure was a *missing flag* and not a code defect, no unit test
could have caught it. Reading the `argv` back after the first history write
does not fix this either — at that point the run is already going, which is
exactly r2's situation. The check therefore runs on the **command line itself,
before launch**, and refuses to start if any flag is absent or has the wrong
value.

Required (name → required value; "flag" means bare presence):

| flag | required |
|---|---|
| `--comma-symbol-negatives` | flag |
| `--colored-pavement-p` | `0.22` |
| `--portrait-p` | `0.30` |
| `--yellow-paint-p` | `0.25` |
| `--collapse-guard` | flag |
| `--group-split` | flag |
| `--domain-quotas` | `real_rlmd=0.17,real_comma=0.40,real_bdd=0.25,real_ceymo=0.18` |
| `--freeze-bn` | flag |
| `--grad-accum` | `2` |
| `--train-h` | `640` |
| `--train-w` | `640` |
| `--lr` | `2.5e-5` |
| `--epochs` | `15` |

The comparison is against V4's recorded recipe (§11.8) joined with the r3
deltas of §12.12.1, so "unchanged from V4" is checked as a literal flag
comparison rather than as an intention. The passing result is recorded in the
run log; a failing result is a hard stop with no training performed.

This remains a manual step (a shell assertion, not a change to the training
script) — recorded as such so the gap stays visible instead of being assumed
handled. Automating it inside `train_road_perception.py` would make it a
better gate, and is not done here because it would change a frozen module for
a defect that belongs to how the command is assembled.

#### 12.12.7 What closes when r3 finishes

- §12.6's 12 criteria get a final `N/12` for the V5-HD line.
- `lowconfidence_appearance` gets a verdict of **supported / not supported /
  UNKNOWN**, where UNKNOWN is the outcome if r3 is invalid for a new reason.
  Given that no run in this line has yet controlled for the augmentation in
  isolation, **UNKNOWN is a likely and acceptable answer**.
- If r3 does not beat V4 on the internal split, the honest statement is that
  this fine-tune formulation failed at 3.5e-4, 8e-5 and 2.5e-5, and V4
  remains the best available arm — still unaccepted per §11.8.

### 12.13 V5-HD-r3 result — all 15 epochs guard-VETOed, the line is closed (2026-11-25)

r3 finished 15/15 epochs in 4081.8 s (mode `real_only`, seed 43, init from
`cn_road_v4_s43/best.pt`, sha256 `7900885d8a4b…`). The §12.12.6 pre-flight
assertion passed 13/13 before launch, so this run is **not** invalid for the
reason r2 was. It is a clean, correctly-assembled experiment that failed.

#### 12.13.1 The run

`--lr` annealed `2.1e-5 → 1.0e-6` as frozen. `best_selection_score = -1.0`:
**every one of the 15 epochs was VETOed** by `--per-domain-val-guard`. No
`best.pt` was written. The directory contains only `last.pt` (epoch 15) and
`train_history.json`.

Internal global metrics, first and last epoch:

| | ep1 | ep15 |
|---|---|---|
| `road_iou` | 0.8966 | 0.8901 |
| `line_iou` | 0.5883 | 0.5689 |
| `line_precision` | 0.7447 | 0.7379 |
| `subclass_macro_iou` | 0.3302 | 0.3448 |
| `symbol_iou` | 0.6396 | 0.6486 |
| `selection_score` | 0.5033 | 0.4864 |

`road_iou` across all 15 epochs spans **0.8901–0.8967**, with the maximum at
ep3 and the minimum at ep15. The shape is a monotone-ish decline after ep3,
not a flat line: ep1–ep3 sit at 0.8966/0.8966/0.8967, and ep13–ep15 are the
three lowest epochs in the run. Any summary that quotes only the back half
(e.g. "stable at 0.8901–0.8918") misrepresents the trajectory and is not used
here.

`line_iou` never exceeded its ep1 value. `selection_score` peaked at ep1
(0.5033) and never recovered. V4's recorded internal `selection_score` is
0.4716 (§11.8); r3's ep1 exceeds it, but no epoch was ever eligible for
selection, so this comparison is descriptive only and is **not** a win.

#### 12.13.2 Why the veto fired — and what the veto cannot see

The guard compares `line_iou` per domain against a **pre-train snapshot** taken
from the init checkpoint before epoch 1, identical in all 15 records:

| domain | `line_iou` baseline | `frames_with_gt_line` | `n_frames` | guard status |
|---|---|---|---|---|
| `real_bdd` | 0.0000 | **0** | 964 | `unknown(no_line_gt)` |
| `real_ceymo` | 0.0000 | **0** | 252 | `unknown(no_line_gt)` |
| `real_comma` | 0.6681 | 253 | 276 | compared |
| `real_rlmd` | 0.5293 | 78 | 78 | compared |

So the veto was driven by **exactly two domains**. At ep15:

- `real_comma` `line_iou` 0.6681 → 0.6376, **Δ = −0.0305**
- `real_rlmd` `line_iou` 0.5293 → 0.4915, **Δ = −0.0378**

Both exceed the frozen `tolerance = 0.005` by roughly 6× and 8×. The veto
verdict is correct and is not an artifact.

**The guard's blind spot, stated explicitly.** `_per_domain_guard`
(`scripts/train_road_perception.py:515–576`) compares **only** `line_iou`, and
excludes any domain whose `frames_with_gt_line == 0`. Two consequences:

1. `real_bdd` `road_iou` degraded **0.8971 → 0.8870 (Δ = −0.0101)** over the run
   and the guard could not see it, because `real_bdd` has no lane GT and the
   guard does not read `road_iou`. This regression is **not** covered by the
   VETO and would have gone unrecorded if only the guard verdict were reported.
2. `real_ceymo` and `real_rlmd` report `road_iou = 0.0`. This is **not** model
   collapse. `_ValAccumulator.metrics` returns `0.0` when `road_union == 0`
   (`scripts/train_road_perception.py:412`), i.e. those domains carry no road
   GT. Reading those zeros as "road IoU collapsed" is a units error and must be
   avoided in every downstream report.

#### 12.13.3 The 12 criteria are UNKNOWN — NOT RUN

`last.pt` at epoch 15 is an intermediate state of a run that never produced a
selectable checkpoint, and it is the **lowest-`road_iou` epoch of the run**
(0.8901). §12.11.5 already set the precedent for r2, which also had a
`last.pt` (epoch 4): with no `best.pt` there is nothing to evaluate under
§12.6, and scoring `last.pt` "would produce numbers that look like a result and
mean nothing."

The same holds for r3. The 12 criteria are **UNKNOWN — NOT RUN**, not failed
and not passed. Scoring ep15 would additionally be biased pessimistic by
construction, since ep15 is the worst epoch by the only metric that is valid
across all four domains.

#### 12.13.4 `lowconfidence_appearance` verdict

**UNKNOWN.** r3 controlled the augmentation recipe but never produced a
selectable checkpoint, so the augmentation's effect cannot be isolated from the
run's overall failure. This matches what §12.12.7 anticipated as a likely and
acceptable outcome.

#### 12.13.5 What closes

The V5-HD line is **closed**. This fine-tune formulation failed at `3.5e-4`
(V5-HD), `8e-5` (r2, additionally invalid) and `2.5e-5` (r3, valid). There is
no fourth attempt.

- **No `r4` will be launched.** Per §12.10.2 the three-run cap was the
  commitment and it is spent.
- **V4** (`cn_road_v4_s43/best.pt`) remains the best available arm and remains
  **unaccepted** per §11.8.
- **V3c** remains the locked deliverable; **Stage-8** remains the compliant
  flagship.

Artifacts are archived at
`data/road_perception_eval/v5hd_r3_archive_20261125/` (`train_history.json`,
`train.log`, `preflight.txt`, `sha256_manifest.json`). `last.pt` is retained in
place at `data/road_perception_models/cn_road_v5_hd_r3_s43/last.pt`
(sha256 `073cf2f34b13e9df…`) and is **not** an evaluation artifact. No artifact
from any run on this line was deleted.
