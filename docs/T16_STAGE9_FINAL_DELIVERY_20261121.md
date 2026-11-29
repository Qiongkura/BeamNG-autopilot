# Stage 9 Final Delivery — compliance workbench, paper sync, west pairing root cause, gates and commits

Date: 2026-11-21
Branch: `fix/round3-hardening-20260921`
Predecessors: `docs/T16_STAGE9_PAIRING_FIX_PREREG_20261121.md` (prereg + stop-loss
verdict), `docs/T16_STAGE8_M5_CLOSED_LOOP_20261121.md` §8 (erratum),
`docs/T16_CROSS_DOMAIN_LANE_DEVELOPMENT_PLAN.md` (governing plan).

This document is the close-out for one request: Part A (workbench + paper),
Part B (BeamNG `west_coast_usa` pairing root cause and a real closed loop,
zero retraining), Part C (global gates + single-module commits). It reports
what was measured, what was refused, and what is still UNKNOWN.

**Headline: Part A and Part C delivered. Part B did not achieve a driven
closed loop.** The car was never placed (`placed=False`, `rc=3`,
`telemetry_frames=0`). The cause is now identified with a controlled
two-frame-set experiment rather than inferred, and it is not something a
minimal pairing patch can fix without breaking a safety gate. Per the
stop-loss boundary in the request, that is reported and left alone.

---

## Part A — compliance flagship workbench and paper sync

### A1. `scripts/road_perception_studio.py`

Three changes, all in one module:

1. **Default checkpoint.** `DEFAULT_STAGE8_CKPT` points at
   `data/road_perception_models/stage8_realfull_s43/best.pt`. A new
   `default_flagship_ckpt()` returns it when the file exists and falls back to
   the old `cq_joint/best.pt` otherwise, so a fresh clone with only the legacy
   weights still starts instead of crashing at import.
2. **Three labelled arms.** `_ckpt_for(variant)` resolves each dropdown value
   to its own file:

   | Dropdown label | Value | Checkpoint |
   |---|---|---|
   | `Stage8-RealFull (合规旗舰 s43)` | `stage8` | `stage8_realfull_s43/best.pt` |
   | `CQ-Joint (旧参考)` | `joint` | `cq_joint/best.pt` |
   | `CQ-Fast (64 FPS 实时)` | `fast` | `cq_fast_s42/best.pt` |

   `/api/samples` now reports which arm actually loaded (`arm` = the weights
   directory name, `no-checkpoint` when absent), so the UI cannot silently
   show one arm while labelling another.
3. **Verification.** FastAPI `TestClient` smoke, real weights, 25 checks:
   overlay PNG decodes, the diagnostic quad decodes, the instance table is
   non-empty, and switching all three arms loads three *different* files.

Smoke result (`I:/projects/tmp_stage3p/stage9_studio_smoke_20261121/smoke.json`):

```
ok        : true
checks    : 25   failed: 0
checkpoint: data/road_perception_models/stage8_realfull_s43/best.pt
bytes     : stage8 103,398,813 | joint 102,889,245 | fast 48,218,781
```

The three distinct byte counts are the proof that the arms are not aliases of
one file. This is a load-and-render check: it does not measure segmentation
quality, and none is claimed here.

### A2. `docs/paper/paper_cq_roadnet.md`

Rewritten from 150 to 463 lines against the Stage 6/7/8 source documents and
their freeze manifests, not against the plan's summary of them. Every number
below is traced to a doc or a JSON hash.

**Stage 8 flagship (the headline claims).** Two seeds, s42 `0.5001` and s43
`0.4828`, mean line IoU **`0.4914`** against a gate of `0.45`; that is
**51.2%** of the `0.960` comma ceiling against a gate of `47%`; night
**`0.5014`** (gate `0.35`); empty-frame rate **`2.25%`** (gate `0.50`); BDD
official road **`0.9220`** (gate `0.60`); off-road false positives down from
`4.1–4.5e-4` to **`1.2e-4`**. The paper states explicitly that this is a
two-seed point estimate with no confidence interval and no significance claim,
and why: the pre-registered §9c rule sends a run to three seeds only when
`T_ep ≤ 95 s`, and the measured cost was 114–124 s/epoch (192.5 ms/GPU step =
38.5 s, the remainder Windows `spawn` worker restarts plus 1928×1208 PNG
decode).

**Denominators that must never be mixed.** comma ceiling `0.960` (median
stroke 10.0 px) and RLMD ceiling `0.816` (2.96 px), both measured by
`area`-down plus `bilinear`-up at 448×448, threshold 0.5. The paper gives them
in separate rows with a "not interchangeable" note. RLMD is labelled
**local non-commercial zero-shot evaluation only** — the dataset has no
rights-holder instrument, which is also why the flagship had to be the
Stage 8 model rather than any RLMD-derived arm.

**Stage 6.** 12 cells, 7 UP / 5 INCONCLUSIVE / 0 DOWN. ImageNet−Scratch is UP
in all four cells; Cityscapes−ImageNet is INCONCLUSIVE in all four
(`−0.0026`, `−0.0018`, `−0.0220`, `+0.0946`) — reported as inconclusive, not
as a null result, because the pre-registered rule requires mean > δ **and** a
seed-interval lower bound > 0.

**Diagnostic close-out.** Gate-stripping falsification A0 `0.0508` / A1
`0.0500` / A2 `0.0509` / A3 `0.0501` with the empty rate moving `18.7% →
11.6%`: the gates were never the cause of the low score. Triple
structural-gap decomposition: colour **201×**, scale **4.11×**, semantic
**49.3%**.

**Stage 7.** Verdict **`FALSIFIED_OR_ZERO_SUM`** on 68 frames, Fold C. White
`+0.0150` (5/5 seeds same direction) but yellow `−0.0780`, net longitudinal
`−0.0087`: the single-variable whitening did not produce a net gain, it moved
capacity from yellow to white.

**Two retractions kept in the paper rather than quietly deleted**, because
both were my own published errors:

* the `0.571` ceiling came from a wrong decode path (`4.54%` GT loss) at
  `960×540` when the data is `1920×1080`; corrected to `0.816`;
* the `276×` colour gap was not an IoU at all — the bucket metric
  (`pred & bmask`) forces FP ≡ 0, so the "IoU" column was micro-recall.
  Corrected to `201×` (IoU) / `283×` (recall) / `17.3×` (PR-AUC).

**One ledger error corrected in place (§IV-C.1).** An earlier entry paired the
Stage 8 two-seed mean (`0.4914`) with a gain computed from the single best
seed (`s42`, `0.5001 − 0.4223 = +0.078`). Those are different estimands. On a
like-for-like two-seed mean the gain is **`+0.0691` line IoU (`+16.4%`)** and
**`+0.0918` at night (`+22.4%`)**, not `+0.078 / +0.103`.

**Pre-registration hashes.** Stage 6 `f6ed7b7300dea3a1`, Stage 7
`5f14717f1312c91c` + manifest `2969f503e6ce5ba9`, Stage 8 `09615309aa54dcd7` +
manifest `5693c3ae6f01b0f`. The paper also discloses that the ledger's cited
prereg SHA `d4f91ba7…` no longer matches the file, because the file was
appended to after the freeze; the paper says so instead of recomputing the
hash to hide it.

**Added sections** beyond the original skeleton: §IV-A prereg table, §IV-B
statistical posture, §IV-C non-mixable denominators, §IV-C.1 the correction
above, §V-C the real 1,685-frame pairing table, §V-D sealed holdout, §V-D.1
BDD road/curb (758/760 scored, the two transposed stems disclosed by name),
§V-D.2 RLMD zero-shot, §V-E the same-protocol 6-row comparison, §V-F Stage 6,
§V-G gate stripping, §V-H Stage 7, §V-I Real→Sim. Nine limitations, including
the two-seed confession, the burned Stage 6 comma holdout, and BDD having no
marking class at all.

---

## Part B — west_coast_usa pairing root cause and real closed loop

Hard constraints honoured throughout: **no retraining** (fixed
`stage8_realfull_s43/best.pt`), no nav/map-centreline-plus-offset lateral
positioning, no widening of the rolled-back `_mirror_right_ok` 8 m far-field
window, no coordinate nudging.

### B1. The premise in the request was wrong, and that mattered

The request asked why `lane/pairing.py::_find_best_pair` failed to pair the
`−2.62 / +1.21` m ego pair. **`_find_best_pair` does not exist.** The real
entry point is `pair_lane_markings`, and it was not failing on the spawn
frames: replaying the 119 default-spawn frames gives `paired=True` on **18**
of them, all `two_sided_measured`, width 3.57–4.65 m. So the original framing
("pairing is broken") sent the investigation at the wrong layer for two
rounds. Recorded as error #1 in prereg §6.4.

Two further corrections, both recorded in the prereg rather than folded away:

* **`straddle_unrefused` is not a pairing decision.** It is emitted from
  `vision/lanes.py:939` *before* pairing, by
  `painted_line_lane_center`. It was never on the brake-release path.
* **`lane_drivable` was not the blocker either.** I inferred it was and added
  the `drivable=` diagnostic to prove it. The log then printed
  `drivable=None` — the gate *abstains* when `_drv_n < 3` and can only
  withdraw, so it had never been evaluated. My inference was wrong and the
  diagnostic I added is what disproved it (error #4).

### B2. The fix was written, then withdrawn — a real safety regression

The prereg froze a bracketing branch
(`_BRACKET_MIN_SEP_M=1.8`, `_BRACKET_MAX_SEP_M=5.5`,
`_BRACKET_MAX_CLUSTER_SPAN_M=1.5`) targeting the measured 4.04 m gap. Two
**pre-existing** tests rejected it:

| Test | Expected | Got with the bracket fix |
|---|---|---|
| `test_straddle_solid_paint_right_of_car_still_refused` | `None` | `(10.0, 19.73)` — would cross a solid line |
| `test_ambiguous_edges_on_both_sides_returns_none` | `None` (edges at ±2.0) | `(10.0, 20.0)` |

Root cause of the regression: the existing code computes
`shift = lane_half_m - line_lat`, i.e. "1.5 m to the right of a **boundary**".
A bracket midpoint is already the lane **centre**, so reusing that formula was
a semantic category error — and even the semantically corrected version would
still legalise crossing a solid line.

Action: the entire change was reverted (`git checkout --`), net diff empty,
`beamng_autopilot/lane/` has no commit in this round, and
`tests/test_stage9_straddle_bracket.py` (14 tests over the withdrawn
implementation) was deleted rather than kept as dead coverage. Prereg §6.1.3
records the two regressions verbatim.

### B3. Real closed loop on `west_coast_usa` — and the actual root cause

Command as specified: fixed checkpoint, strict sensor lane mode, `--speed 7
--seconds 60`. Result:

| Field | Value |
|---|---|
| `placed` | **False** |
| `placement_rc` / `exit_code` | **3** |
| `termination` | `placement_failure` |
| `drive_started` | False |
| `drive_elapsed_s` | 0.0 |
| `telemetry_frames` | **0** |
| `source_unchanged` | True |
| actual pose | `(−3.659, 5.155, 119.660)`, heading `0.0324` |
| wall elapsed | 300.03 s |

So of the three questions asked: `paired=True` did **not** unlock placement
(nothing was placed); driving distance was **0 m** against a 50 m target;
line-crossing, off-pavement, collision counts and `lane_dev_m` are all
**not applicable** — `telemetry_frames=0` means no measurement was made, which
is UNKNOWN, not zero.

**The decisive experiment.** Same checkpoint, same code path, two frame sets:

| | live (173 frames) | spawn (119 frames) |
|---|---|---|
| distinct poses | 1 | 1 |
| pose | `(−3.658, 5.155)` | `(−0.026, −0.008)` |
| markings per frame | **1** (173/173) | 2–5 (median 3) |
| line pixels | 109–307 | 531–1103 |
| `painted_line_lane_center` non-None | 173 | **0** |
| `paired=True` | **0/173** | **18/119** |
| `usable` | 0 | 18 |

The live run's own log states the transition:

```
[fsd-drive] snapped onto nav route (-3.7, 5.2, 119.9) (was 6.3 m off route)
```

**Root cause: nav-route snapping moves the car 6.3 m from the spawn pose
before the first diagnostic tick, and from the pose it lands on the camera
sees exactly one painted line. Single-sided paint cannot pair, so the
`sensor_paired` requirement is never satisfied and the brake never releases.**
This is not a pairing-logic defect, not a model defect (the same weights find
2–5 markings three metres away), and not the `lane_drivable` gate (it
abstained). It is a pose-admission problem.

`marks=0` next to `mk_meta=1` in the log is not a contradiction: `marks=` is
the count of world polylines surviving back-projection in
`painted_line_markings`, `mk_meta` is the raw `sem.meta["markings"]` entry
count. The production pairing path in `fsd_stack._sensor_lane_from_semantic`
consumes the latter, which is why `pair_mode=mirror_right` appears while
`marks=0`.

### B3 stop-loss

Per the boundary in the request: this is a physical/geometric limitation of
the pose the session adopts, and admitting it would require either relaxing a
safety gate or nudging coordinates — both forbidden. It is therefore
**reported as not achieved and left alone**. Stage 9 adds no lane-pairing code.

The prereg's §6.3 orders the three next-round starting points by cost, none of
which are safe to do under this request's constraints:

1. Place the car where the spawn pose is, without nav snapping overriding it
   (a placement-layer change, needs its own prereg).
2. Feed `painted_line_markings` world polylines into pairing instead of raw
   meta entries (changes what the pairing layer sees; needs re-baselining of
   the 1,685-frame table).
3. Allow a single-boundary lane frame in the sensor lane mode (a deliberate
   relaxation of a currently-latched safety property — must not be done
   quietly).

### BeamNG cleanup

After both B3 runs, `0` `BeamNG*` processes and port `64256` free were
verified. The session JSON's own `cleanup` block lists nine PIDs as
`still_running` with `reason: "仍在运行…"`. That block was written while the
engine was still shutting down; checking the same nine PIDs afterwards, eight
are gone and the ninth had exited. This discrepancy is recorded here because
the artifact says something different from the final machine state, and the
artifact must not be edited to hide it.

---

## Part C — global gates and commits

### C1. Gates

| Gate | Command | Result |
|---|---|---|
| Technical debt ratchet | `m5_debt_meter.py --check` | **RESULT: OK** — 173 files, no new debt |
| Required suites | `pytest test_road_perception test_road_perception_tools test_whiten_augmentation test_stage6_initialization test_semantic_line_pipeline test_stage8_io_equivalence test_stage8_splits` | **100 passed** in 41.01 s |
| Protected files untouched | mtime check on the three files | all `2026-11-16 23:05:48`, unchanged |
| BeamNG | process + port check | 0 processes, port 64256 free |

The debt meter's own counter (331 `except_exception`, 58 `silent_except`, 169
`prints`, longest function 2534 lines) is unchanged from before this round —
the ratchet compares against the recorded baseline, and nothing here moved it.

The three protected files are `beamng_autopilot/vision/seg_losses.py`,
`scripts/m5_train_seg.py`, `tests/test_seg_loss_band_weight.py`. Their `M`
status in `git status` is pre-existing work from 2026-11-16 that is **not
mine to commit**; their mtimes are the proof they were not touched.

### C2. Single-module commits (no push)

Seven commits, ordered so each one leaves the tree importable and its own
tests green. `check_commit_scope.py --last 7` → **RESULT: OK**, 7/7 single
module.

| # | Commit | Module | Files | Lines |
|---|---|---|---|---|
| 1 | `4d01d4a` feat(road_perception): add the licence-complete CQ-RoadNet package | `road_perception` | 12 | +3,756 |
| 2 | `9b93153` feat(vision): keep diagonal far-field paint in the unsupported-candidate gate | `beamng_autopilot/vision` | 2 | +165 −12 |
| 3 | `28b2049` feat(fsd): print the drivable gate in the placement diagnostic | `beamng_autopilot` (fsd_drive) | 1 | +39 −1 |
| 4 | `de79c94` feat(scripts): add the CQ-RoadNet tooling that produced Stages 3-8 | `scripts` | 9 | +2,909 |
| 5 | `d67ea87` feat(launcher): add a double-click entry for the road-marking workbench | root (`*.vbs`) | 1 | +31 |
| 6 | `1690a82` test(road_perception): cover the package's contracts and the Stage 8 IO path | `tests` | 6 | +1,177 |
| 7 | `0041dd9` docs(t16): record the cross-domain lane programme, Stages 2-9 | `docs` | 84 | +13,592 |

Deviations from the requested five-bucket order, and why:

* **`beamng_autopilot/lane/` has no commit.** B2's change was reverted; the
  net diff is empty. Committing nothing is the correct outcome.
* **`beamng_autopilot/fsd_drive.py` got its own commit (#3).** It is not one of
  the five buckets, but it is a module, and the single-module rule forbids
  folding it into `scripts` or `vision`.
* **Commit #2 carries `tests/test_semantic_line_pipeline.py`.** The repo's own
  convention (e.g. `c595946`) bundles a module's test with the module; the
  scope checker explicitly allows `tests/` to follow the module it verifies.
  The test is for `vision/segmentation.py`, and the two are a matched pair
  from the 2026-11-19 real-road round.
* **`tests/test_seg_loss_material_weight.py` was excluded from commit #6.**
  It imports `material_weight_map` and `white_line_mask`, which exist **only**
  in the uncommitted `seg_losses.py` diff. Committing it would have produced a
  commit where `pytest` fails at collection. It stays untracked until that
  protected change is committed by its author.
* **The four pre-existing modified `docs/T16_*.md` files were explicitly
  unstaged** after `git add docs/` swept them in, and remain modified.

Verified: no `logs/`, `weights/`, `data/`, `.yolo/`, `HKLM/`, `probe_out.txt`
or `probe_route.json` in any of the seven commits.

Working tree after the commits contains only the user's pre-existing changes:
`M beamng_autopilot/vision/seg_losses.py`, `M scripts/m5_train_seg.py`,
`M tests/test_seg_loss_band_weight.py`, the four `M docs/T16_*.md`, plus the
untracked `HKLM/` and `tests/test_seg_loss_material_weight.py`.

### C3. This document

`docs/T16_STAGE9_FINAL_DELIVERY_20261121.md` — the file you are reading.

---

## What is not done, stated plainly

1. **The west closed loop was not achieved.** `placed=False`, 0 m driven,
   0 telemetry frames. No line-crossing, off-pavement, collision or lateral
   statistics exist for this run; they are UNKNOWN, not zero.
2. **No lane-pairing fix ships.** The attempt was written, caught by two
   pre-existing safety tests, and reverted. The three viable routes are listed
   in §B3 and each needs its own prereg.
3. **No visual model was retrained.** `stage8_realfull_s43/best.pt` was used
   unchanged, as required.
4. **The Stage 6 comma holdout is burned** and cannot be reused for a headline
   number; the paper says so.
5. **Two numbers remain two-seed point estimates** with no significance
   claim, per the frozen statistical posture.
6. **The paper's earlier ledger gain (`+0.078 / +0.103`) is superseded** by
   `+0.0691 / +0.0918`; the superseded figures stay visible in §IV-C.1 rather
   than being deleted.
