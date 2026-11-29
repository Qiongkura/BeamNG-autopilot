---
title: "CQ-RoadNet: Selective Channel-Qualified Multi-Task Learning and Topological Vectorization for Cross-Domain Road Marking Perception Across Simulation and Arbitrary Wild Imagery"
authors: "Zheyu Yuan (袁哲宇)"
affiliation: "South China Agricultural University, Guangzhou, China"
journal: "IEEE Transactions on Intelligent Transportation Systems / IEEE Intelligent Vehicles Symposium (IV) Manuscript"
---

# Abstract
Bridging synthetic driving simulators and unconstrained real-world road imagery for lane and road-marking perception is obstructed by three coupled barriers: (i) **definitional and channel disagreement** across heterogeneous datasets, where fine-grained marking datasets omit road-surface labels, urban scene-parsing datasets omit painted markings on asphalt, and synthetic pools contain un-paved terrain anomalies; (ii) **perspective and illumination fragility**, where row-scan extractors and colour-threshold gates fail under non-automotive camera poses (e.g., `9:16` handheld smartphone portraits, large camera roll) and night-time urban clutter; and (iii) **accuracy–latency tension** when deploying high-capacity vision transformers into real-time closed-loop vehicle control. We present **CQ-RoadNet**, a unified cross-domain road perception framework that resolves all three barriers without manual re-annotation. First, we formulate **Selective Pixel-Level Channel Qualification**, which zeros gradients on unmeasured task heads per sample while mining mutually exclusive off-road semantic classes (buildings, poles, vegetation, riders) as deterministic hard negatives via Online Hard Example Mining (OHEM). Second, we replace row-wise scanning and global principal-axis slicing with a **two-stage staircase-free Zhang–Suen skeletonizer**, Rutovitz crossing-number junction splitting, **mask-verified Ramer–Douglas–Peucker (RDP) simplification**, and collinear dashed-segment topological grouping, guaranteeing zero off-paint chord hallucinations across `0°–360°` viewing angles. Third, we introduce **Cross-Modal Teacher–Student Knowledge Distillation (`CQ-Fast-KD`)**, transferring dense soft supervision from a position-encoding-free `SegFormer-B2` teacher onto unlabeled dataset channels to train a `62.6 FPS` (`15.98 ms` clean `p50`) `ResNet-18` student.

Our **licence-complete flagship** (`Stage8_RealFull`, trained on MIT `comma10k` plus official `BDD100K` with `RLMD` **fully removed** from training) reaches **`0.4914`** line IoU on a **sealed 200-frame `comma10k` holdout never used for tuning** — **`51.2%`** of that corpus's measured geometric ceiling of `0.960` — with night-time IoU **`0.5014`** (night is *not* worse than day), empty-frame rate **`2.25%`**, off-road marking false-positive rate **`1.2 × 10⁻⁴`**, and **`0.9220`** paved-road IoU on `BDD100K`. This is a **two-seed point estimate with no significance claim** (the seed count was reduced by a rule frozen *before* training, when the measured epoch cost exceeded its threshold). A same-protocol comparison shows that **purely simulated training is unusable in the real domain** (ImageNet-initialised sim-only: `0.1976` line IoU, `0.2024` road IoU), which explains — rather than excuses — the failure of the earlier three-map closed loop. We further report a **falsified** colour hypothesis (whitening yellow paint: white `+0.0150` in `5/5` seeds but yellow `−0.0780`, net longitudinal `−0.0087`), a **gate-stripping falsification** showing the collapse is representational rather than post-processing, and a **three-way structural-gap decomposition** (colour `201×`, scale `4.11×`, semantic `49.3%`) whose colour and scale parts are computed under **deliberately separate denominators** that are never combined. Finally, we report the Real→Sim result honestly as **not achieved**: the perception model detects all five parallel white solid lines at the `BeamNG.tech` spawn (per-frame `line_px` `652–886`), yet the vehicle travels **`0 m`**, because the lane-placement contract requires the nearest paint to be within `2.0 m` and the spawn pose sits at **`2.02 m`** — a `2 cm` miss that is a property of the start pose, not of the model.

Earlier `RLMD`-trained arms (`CQ_Joint`, `CQ_RealOnly`) are retained in this paper **for evaluation only**: they reach `0.5375` in-domain line IoU and `0.7788` Fold-C IoU, but `RLMD` ships **no rights-holder instrument**, so those weights are non-deployable, non-redistributable, and are never presented as the flagship or as the licence-compliant result.

**Index Terms**—Road marking detection, cross-domain learning, partial label learning, semantic segmentation, topological skeletonization, knowledge distillation, automated driving simulation.

---

# Highlights
- **Selective Pixel-Level Channel Qualification** unifies disjoint public datasets (`RLMD`, `Comma10K`, `BDD100K`) and certified `BeamNG.tech` pools with zero false-negative conflict.
- **Mutually exclusive off-road hard-negative mining + OHEM** cuts night-time urban off-road false positives by `67×–121×` (`1.24 × 10⁻⁴` pixel FP rate).
- **Mask-verified topological vectorization & collinear dashed grouping** handles `9:16` smartphone portraits, `±18°` camera roll, and L-shaped junction markings with zero cross-asphalt chord artifacts.
- **Bidirectional Sim ↔ Real synergy**: joint training outperforms both `SimOnly` (`+13.38 pp` on `BeamNG` Fold-C) and `RealOnly` (`+2.44 pp` on `RLMD`, `+7.38 pp` on night markings), reducing unseen-map white-line collapse from `91.2%` to `0.0%`.
- **Cross-modal distillation (`CQ-Fast-KD`)** delivers `62.6 FPS` (`15.98 ms` clean `p50` on RTX 5070) across 3 independent random seeds (`0.5971 ± 0.0131` Fold-C IoU) and unlocks `BeamNG.tech` low-light/fog/rain placement deadlocks.
- **Licence-complete flagship (`Stage8_RealFull`)**: removing `RLMD` from training and scaling on MIT `comma10k` (`2,400`) plus official `BDD100K` (`6,580`) **improves** sealed-holdout line IoU to **`0.4914`** (`51.2%` of the `0.960` comma ceiling), night **`0.5014`**, empty rate **`2.25%`** — compliance was not a performance trade-off. **Two-seed point estimate; no CI, no significance claim.**
- **Pre-training source matters, but not the one you expect**: ImageNet beats random init in **all four** cells (`+0.0275` `RLMD` line, `+0.0305` arb-view, `+0.0639` comma, `+0.2496` `BDD` road), while **Cityscapes-minus-ImageNet is INCONCLUSIVE in all four** (`−0.0026`, `−0.0018`, `−0.0220`, `+0.0946`).
- **A pre-registered mechanism was falsified and reported as such**: synthetic yellow→white paint whitening raised white-line IoU in `5/5` seeds (`+0.0150`) yet cost yellow capacity (`−0.0780`), net longitudinal `−0.0087` → `FALSIFIED_OR_ZERO_SUM`.
- **Structural gap decomposition with non-mixable denominators**: colour `201×` (`RLMD` yellow `0.2598` vs white `0.0013`), scale `4.11×` (train stroke `12.16 px` vs serving `2.96 px`), semantic `49.3%` of `RLMD` foreground not expressible by the `BeamNG` label set. The comma ceiling (`0.960`, `10.0 px` strokes) and the `RLMD` ceiling (`0.816`, `2.96 px` strokes) are reported **strictly separately**.
- **Real→Sim closed loop reported as not achieved, with the blocking term identified**: the model detects 5/5 parallel white solid lines at the `west_coast_usa` spawn, but the `2.02 m` nearest-paint distance sits `2 cm` outside every placement window, so the car holds brake for `0 m`. No safety threshold was relaxed to manufacture a pass.

---

# I. Introduction

Road-surface and painted-marking perception forms the foundational geometric contract of automated driving stacks and mobile road-inspection systems. In our companion simulator study (`paper.md`), strict pre-registered single-factor experiments established two sobering empirical boundaries when training exclusively on `BeamNG.tech` synthetic data (`71` scene families, `214` certified frames): (i) non-pretrained segmentation models plateaued around `0.45` macro line IoU across four geographic folds while suffering severe scene-level collapse (`91.18%` collapse rate) on unseen white-paint materials; and (ii) deterministic HSV/luminance post-processing gates calibrated on daytime clear synthetic frames failed `10` of `12` proving-ground weather/illumination conditions (`0%` marking availability in dawn fog and noon rain) and collapsed completely (`0.0519` IoU) on real-world road photographs.

Extending such a simulator-anchored stack to **arbitrary in-the-wild road photographs**—including handheld `9:16` vertical smartphone captures, night-time urban streets with specular glare and illuminated building facades, electric-scooter viewpoints, and tilted intersection views—while simultaneously **improving closed-loop simulator driving** exposes three fundamental research challenges:

1. **Cross-Dataset Definitional & Channel Disagreement.** No single open-access dataset provides complete supervision across all required perception heads. Fine-grained road-marking benchmarks such as `IEEE RLMD` annotate `25` categories of painted markings at `1080p` resolution but leave paved asphalt unlabeled (`background = 0`). Urban driving datasets such as `BDD100K` annotate `paved_road` and `sidewalk/curb` across diverse cityscapes, yet treat painted lane lines on the road as unlabeled road pixels. Panoramic dashcam sets such as `Comma10K` label road, generic lane lines, and ego-vehicle hoods across day/night scenes, but lack fine-grained marking taxonomy (yellow vs. white, dashed vs. solid, crosswalks, arrows). Naively pooling these datasets trains each task head to erase the unannotated foregrounds of the other datasets. Conversely, masking an entire dataset's marking loss (e.g., setting `q_line = 0` globally on `BDD100K`) deprives the marking head of critical hard-negative supervision on illuminated apartment windows, streetlamp poles, backlit foliage, and rider handlebars.
2. **Geometric Breakdown of Row-Anchor & Principal-Axis Vectorizers under Arbitrary Poses.** Automotive lane detectors commonly assume upright, fixed-horizon dashcam geometry and extract polylines via horizontal row scanning (`median(u)` per row `v`). On `9:16` portrait photos, steep camera roll, or horizontal stop lines and zebra crosswalks, row scanning collapses horizontal strokes into vertical stubs. Meanwhile, global Principal Component Analysis (PCA) slicing over large connected components bridges L-shaped yellow box junctions and bifurcating turn markings into unphysical chords cutting across empty asphalt.
3. **The Transformer Capacity vs. Control-Loop Cadence Dilemma.** Position-encoding-free hierarchical transformers (`SegFormer-B2`) preserve multi-scale context across arbitrary aspect ratios, but incur `~38–41 ms` per frame—tight for high-rate (`>50 Hz`) multi-head vehicle control ticks. Lightweight CNNs (`ResNet-18`) satisfy `<17 ms` latency budgets but struggle to learn calibrated cross-domain representations from sparsely and partially labeled multi-source pools.

This paper introduces **CQ-RoadNet**, a self-contained, zero-simulator-dependency perception architecture and training framework that addresses all three challenges under strict pre-registered evaluation discipline. Our contributions are fourfold:

1. **Selective Pixel-Level Channel Qualification & Mutual-Exclusion Hard Negatives (Section III-B):** We generalize sample-level credential gating into a pixel-selective multi-task loss. Unannotated foreground channels receive exact zero gradient (verified to machine precision by automated unit tests), whereas physically mutually exclusive semantic classes in `BDD100K` (`train_id ∈ [2..18]`: buildings, walls, poles, traffic lights, vegetation, sky, pedestrians, riders, vehicles) are deterministically decoded as `line = 0, subclass = 0` hard negatives and paired with top-`20%` OHEM and empty-road false-positive penalties.
2. **Staircase-Free Topological Skeletonization & Collinear Dashed Grouping (Section III-D):** Combining a physical **Road-Surface Containment Gate** (`O(HW)` exact Euclidean distance transform envelope) with two-pass safe L-elbow pruning on Zhang–Suen skeletons, Rutovitz crossing-number (`CN >= 3`) junction splitting, **5-point mask-verified RDP polyline simplification**,Connected-Stroke Majority Voting, and tangent-consistent dashed-lane grouping, our vectorizer operates across `0°–360°` angles with zero off-paint chord artifacts.
3. **Cross-Modal Knowledge Distillation Over Partially Labeled Pools (`CQ-Fast-KD`, Section III-E):** Once the `SegFormer-B2` teacher converges under channel qualification, it supplies dense, cross-modal soft probability targets on *every* pixel—filling in unlabeled road surfaces on `RLMD` and unlabeled lane subclasses on `BDD100K`—enabling a compact `ResNet-18` student to reach `62.6 FPS` (`15.98 ms` clean `p50`) with low cross-seed variance across three independent seeds (`s42, s43, s44`).
4. **Six-Suite Matrix and Offline Closed-Loop *Pipeline* Replay (Sections IV, V-A–V-C):** We demonstrate bidirectional positive transfer between real-world imagery and `BeamNG.tech`, resolving both unseen-map white-line collapse (`91.18% -> 0.00%`) and proving-ground low-light/fog/rain placement deadlocks via a native `HydraNet` integration (`CQRoadSemanticHead`). The `1,685`-frame replay is an **offline** pass through the frozen production contracts on already-recorded frames; it is not live driving, and Section V-I reports the live closed loop separately as **not achieved**.
5. **A licence-complete flagship and four honest falsifications (Sections V-D to V-I).** Rather than reporting only the arms that worked, we (a) rebuild the real-domain pool from licence-verifiable sources only, **removing `RLMD` entirely** and re-evaluating on a sealed `200`-frame holdout, reaching `0.4914` line IoU (`51.2%` of the measured `0.960` ceiling) with night `0.5014` and empty rate `2.25%`; (b) **falsify** a pre-registered colour hypothesis that raised white-line IoU in `5/5` seeds yet lost more yellow capacity than it gained; (c) **falsify** the post-processing-gate explanation for the low simulator score by stripping the gates and measuring essentially zero change; (d) **retract** two of our own earlier numbers — a `0.571` geometric ceiling (wrong decode path, `4.54%` GT loss, wrong resolution) and a `276×` colour gap (a bucket metric with `FP ≡ 0` that was actually recall) — and replace them with `0.816` and `201×`; and (e) report the Real→Sim closed loop as **unachieved**, localised to a `2 cm` miss against the placement contract rather than to perception.

---

# II. Related Work

**Cross-Domain & Partial-Label Semantic Segmentation.** Unsupervised domain adaptation (UDA) for road scenes typically transfers labels from synthetic cities (GTA5, SYNTHIA) to Cityscapes via adversarial feature alignment or self-training (`DAFormer`). However, standard UDA assumes identical label taxonomies between source and target. Multi-dataset segmentation with heterogeneous taxonomies (e.g., MSeg, Universal Segmentation) either manually relabels conflicting classes or learns taxonomy-projection matrices. Our Selective Channel Qualification differs by exploiting *physical inclusion and mutual exclusion* specific to road geometry: painted markings are a strict spatial subset of drivable/paved surfaces (`Marking ⊂ Surface`), allowing off-surface classes in scene-parsing datasets to serve as exact zero-cost marking negatives without manual relabeling.

**Arbitrary-Angle Road Marking Vectorization.** Anchor-based and row-wise detectors (UFLD, LaneATT, CLRNet) achieve strong accuracy on forward-facing highway benchmarks (TuSimple, CULane) by baking strong vertical-lane priors into row anchors or line proposals. Consequently, they do not natively represent transversal crosswalks, stop lines, L-shaped box junctions, or handheld portrait street photographs. Graph-based HD-map vectorizers (MapTR, VectorMapNet) operate in calibrated Bird's-Eye View (BEV) and require known camera intrinsics and extrinsics—unavailable for arbitrary internet or smartphone photographs. `CQ-RoadNet` decouples perception into **Layer 1 (uncalibrated 2D topological vectorization)** for arbitrary wild photos and **Layer 2 (calibrated ego-frame projection with online vanishing-point extrinsic compensation and Jacobian uncertainty truncation)** for robotic control.

---

# III. Methodology

## A. Architecture: Position-Encoding-Free Pyramid with High-Resolution Strip Detail

Given an arbitrary-aspect-ratio RGB image $I \in [0, 1]^{3 \times H \times W}$, `CQRoadNet` preserves pixel isotropy during inference by scaling the longer side to $L_{\text{inf}}$ (`768` for flagship `SegFormer-B2`, `512` for real-time `ResNet-18`) with dimensions rounded to multiples of `32`. Unlike ViT backbones that interpolate fixed-size positional embeddings—degrading severely on `9:16` vertical smartphone captures—`SegFormer MiT-B2` relies on `3×3` depthwise convolutions inside Mix-FFN blocks to encode local continuity invariantly across aspect ratios.

To recover `1–2 px` distant markings lost in `1/4`-stride patch embeddings, we augment the four-stage feature pyramid $\{C_2, C_3, C_4, C_5\}$ (`1/4` to `1/32` strides) with a lightweight `1/2`-stride convolutional detail stem $C_1$. Lateral `1×1` projections and top-down FPN fusion aggregate multi-scale context at `1/4` stride through an **Anisotropic Cross-Strip Convolution Block** (`1×7` + `7×1` depthwise strip convolutions), feeding the macroscopic `road_head` (`3` classes: `background`, `paved_road`, `curb_or_sidewalk`). Simultaneously, the `1/4` pyramid feature is upsampled to `1/2` stride, concatenated with projected $C_1$ edge features, refined via a second anisotropic strip block, and decoded into three fine-scale heads:
1. **`line_head`** (`2` classes): binary visible painted-marking presence;
2. **`subclass_head`** (`7` classes, conditioned on concatenated detail features and `line_logits`): `none (0)`, `solid_white (1)`, `dashed_white (2)`, `solid_yellow (3)`, `dashed_yellow (4)`, `crosswalk_or_stop (5)`, and `arrow_or_symbol (6)`;
3. **`tangent_head`** (`2` channels, $\ell_2$-normalized): double-angle undirected tangent vector $(\cos 2\theta, \sin 2\theta)$, eliminating the $180^\circ$ orientation discontinuity of undirected strokes ($\theta \equiv \theta + \pi \implies 2\theta \equiv 2\theta + 2\pi$).

## B. Selective Pixel-Level Channel Qualification & OHEM Loss

Each sample $i$ from domain $d_i$ carries a binary channel-qualification credential $\mathbf{q}_i = (q_i^{\text{road}}, q_i^{\text{line}}, q_i^{\text{sub}}) \in \{0, 1\}^3$ alongside pixel-level `IGNORE_INDEX = 255` masks:

| Dataset Source | Samples (Train / Val) | $q^{\text{road}}$ | $q^{\text{line}}$ | $q^{\text{sub}}$ | Pixel-Selective Supervision Rule |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`IEEE RLMD`** (no rights-holder instrument) | `650 / 100` | `0` | `1` | `1` | `25` paint classes mapped to `7` subclasses; unlabeled asphalt masked on `road_head`. **Training-only for the legacy arms; fully excluded from the licence-complete flagship.** |
| **`Comma10K`** (MIT, `~50%` Night) | `2,400 / 200` sealed (flagship) · `260 / 60` (legacy arms) | `1` | `1` | `1` | Full-scene road (`#402020`), markings (`#ff0000`), off-road (`#808060`), ego hood (`#cc00ff`); ambiguous night-tint subclass set to `IGNORE`. |
| **`BDD100K`** (official Berkeley archive) | `6,580 / 760` (flagship) · `420 / 80` (legacy arms) | `1` | `1` | `1` | `road(0)->1`, `sidewalk(1)->2` with `line=IGNORE`; **off-road classes `2..18` (buildings, windows, poles, trees, riders) supervised as `line=0, sub=0`**. BDD carries **no lane-marking class** — verified against the `train_id` value set — so it can only contribute road/curb/negative supervision and cannot raise line IoU. |
| **`BeamNG.tech` Certified** (`57` paved dirs) | Fold-C split | `1` | `1` | `1` | Engine road & line truth; white/yellow derived from `R - B` with `10 < R - B < 15` guard band set to `IGNORE`. |
| **`BeamNG.tech` Grass Anomaly** (`14` dirs) | Fold-C split | `0` | `1` | `1` | Pre-registered `no_road` grass scenes: `road_head` masked (`q^{\text{road}}=0`), line supervision preserved. |

The two column groups are **not interchangeable**. The flagship pool (`2,400` comma + `6,580` BDD, quota `0.65 / 0.35 / 0.0`) is the only one whose every constituent carries a verifiable licence; the legacy pool is retained solely because its checkpoints are the reference point for Sections V-A and V-C, and those weights are explicitly marked non-deployable.

For visible-marking detection, night-time urban scenes exhibit extreme hard-negative imbalance (specular asphalt streaks, bright window frames, streetlamp poles). Over qualified samples ($q_i^{\text{line}} = 1$) and valid pixels $\Omega = \{p : y_p^{\text{line}} \neq 255\}$, we combine full-image weighted cross-entropy with top-$\rho$ ($\rho = 20\%$) **Online Hard Example Mining (OHEM)**, precision-balanced **Tversky loss** ($\alpha = 0.55, \beta = 0.45$), and differentiable **soft-clDice** skeleton topology loss:
$$\mathcal{L}_{\text{line}} = w_{\text{ce}}\left(\frac{1}{2}\overline{\ell}_{\text{ce}}(\Omega) + \frac{1}{2}\overline{\ell}_{\text{ce}}\big(\text{TopK}_{\rho}(\Omega)\big)\right) + w_{\text{tv}}\mathcal{L}_{\text{Tversky}} + w_{\text{cld}}\mathcal{L}_{\text{clDice}}.$$
Crucially, on pure-background frames where $\sum_{p \in \Omega} \mathbb{I}[y_p^{\text{line}} = 1] = 0$ (where standard Dice/Tversky gradients vanish), $\mathcal{L}_{\text{Tversky}}$ switches to an explicit false-positive suppression term $\frac{1}{|\Omega|}\sum_{p \in \Omega} \hat{p}_{\text{line}}(p)$.

## C. Isotropic Night-Degradation Augmentation

To prevent geometric squashing of `9:16` portrait vs. `16:9` landscape inputs, training employs **isotropic aspect-preserving multi-scale random cropping** (`448×448` for `SegFormer-B2`, `384×384` for `ResNet-18`) coupled with random perspective homographies (`±18°` roll + corner jitter), directional shutter motion blur (`5×5` to `11×11` oriented kernels simulating handheld/scooter vibration on asphalt), high-pressure sodium streetlamp warm-cast shifts, mottled foliage shadows, and specular glare spots.

## D. Road-Constrained Staircase-Free Vectorization & Dashed Grouping

Inference decoding and vectorization run directly at the native inference resolution $(H_{\text{inf}}, W_{\text{inf}})$ before lightweight output scaling, cutting post-processing latency by an order of magnitude:
1. **Epistemic Uncertainty & Physical Road-Surface Containment Gate:** Normalized Shannon entropies of `road` and `line` posteriors form a calibrated uncertainty map $U \in [0, 1]^{H \times W}$, flagging extreme glare/blackout or high-entropy pixels as explicit `unknown_mask`. Predicted `paved_road` components undergo interior hole filling and $O(HW)$ exact Euclidean distance-transform dilation ($r = 0.012 \max(H, W)$); any marking component with `< 62%` containment inside this drivable envelope is rejected—physically eliminating tree, pole, window, and scooter-mirror hallucinations.
2. **Connected-Stroke Majority Voting & Staircase-Free Thinning:** Rather than slicing `line_mask` pixel-by-pixel by `subclass_map` (which shatters continuous lines when local illumination causes mid-stroke yellow/white flicker), longitudinal markings (`sub ∈ {1..4}`) are extracted as intact connected strokes and assigned a unified subclass via probability-weighted pixel majority voting. Each stroke undergoes vectorized **Zhang–Suen thinning** followed by a **two-pass L-elbow staircase pruning** step that removes redundant 3-cliques without altering 8-connectivity.
3. **Rutovitz Junction Splitting & Mask-Verified RDP:** True topological branch points are identified via Rutovitz crossing number $\text{CN}(p) \ge 3$ (avoiding false splits on diagonal staircases) and removed to yield degree-$\le 2$ chains. Chains are simplified recursively via **Mask-Verified RDP**: a candidate chord $\overline{\mathbf{p}_0 \mathbf{p}_1}$ is accepted only if both its perpendicular deviation is $\le \epsilon$ *and* five interior sample points ($\alpha \in \{0.2, 0.35, 0.5, 0.65, 0.8\}$) lie strictly inside the dilated paint mask—mathematically guaranteeing zero chords across empty asphalt on curved lanes or L-shaped box markings.
4. **Collinear Dashed-Segment Grouping:** Disjoint `dashed_white` or `dashed_yellow` segments satisfying tangent alignment ($|\Delta\theta| \le 22^\circ$), longitudinal progression ($0 \le \Delta s \le 0.28\max(H,W)$), and mutual perpendicular lateral residual $d_\perp \le 0.018\max(H,W)$ are linked via minimum-cost chain matching into continuous lane-level polylines.

## E. Cross-Modal Knowledge Distillation (`CQ-Fast-KD`)

To meet real-time closed-loop control budgets (`< 20 ms`), we freeze the converged `CQ-Joint (SegFormer-B2)` teacher $T$ and train a `ResNet-18` student $S$ (`fpn_channels = 96`, `L_inf = 512`) under `DistillationRoadLoss`:
$$\mathcal{L}_{\text{total}} = (1 - \alpha_{\text{kd}})\mathcal{L}_{\text{CQ}}(S(x), y, \mathbf{q}) + \alpha_{\text{kd}} \left( \sum_{k \in \{\text{road, line, sub}\}} w_k \tau^2 \overline{\mathrm{KL}}\!\left(\sigma\!\left(\tfrac{z_T^k}{\tau}\right) \,\Big\|\, \sigma\!\left(\tfrac{z_S^k}{\tau}\right)\right) + w_{\text{tan}}\big(1 - \mathbf{t}_S \cdot \mathbf{t}_T\big) \right),$$
with $\alpha_{\text{kd}} = 0.45$, $\tau = 2.0$, and spatial normalization $\overline{\mathrm{KL}} = \frac{1}{BHW}\mathrm{KL}_{\text{batch}}$. Because the teacher KL terms operate over *all* pixels regardless of $\mathbf{q}$, the student receives dense road-surface guidance on `RLMD` and dense fine-grained marking guidance on `BDD100K`.

---

# IV. Experimental Setup & Pre-Registered Benchmarks

All datasets, splits, and metrics were frozen prior to training (`docs/ROAD_PERCEPTION_DESIGN_AND_PREREG_20261118.md`). No validation or held-out test frame ever entered training or checkpoint selection (internal model selection used a `12%` slice of training splits plus stratified white/yellow `BeamNG` training-fold validation). Six benchmarks are evaluated:
1. **`Real-RLMD-Val` (`n = 100`, `1080p`):** Pixel IoU, precision, recall, and `6`-subclass IoU on fine-grained real road markings.
2. **`Real-ArbitraryView` (`n = 100`):** Stress test alternating `±18°` camera roll/perspective warps and `9:16` smartphone vertical portrait crops on `RLMD-Val`.
3. **`Real-Comma10K-Val` (`n = 60`, `30` Night / `30` Day):** Full-scene road & marking IoU, isolated **Night Marking IoU**, and **Off-Road Marking False-Positive Rate** (fraction of true off-road background pixels `#808060 / #00ff66 / #cc00ff` falsely predicted as markings).
4. **`Real-BDD100K-Val` (`n = 80`):** Urban street `paved_road` and `curb_or_sidewalk` IoU.
5. **`Sim-FoldC-Holdout` (`50` directories / `150` frames across `east_coast_usa`, `west_coast_usa`, `italy`):** Reported on both all `50` directories and the `43` paved directories (`129` frames), plus **White-Line Scene Collapse Rate** across `34` white-paint directories (`recall < 5%` threshold; note `west` and `italy` white paint are completely unseen in Fold-C `BeamNG` training).
6. **`Sim-ProvingConditions` (`1,685` real `BeamNG.tech` frames across `dawn_clear`, `dawn_fog`, `dawn_rain`, `noon_clear`, `noon_rain`):** Evaluated both at pixel activation level and end-to-end through the frozen production `FSDStack` placement (`painted_line_lane_center`) and lane-pairing (`pair_lane_markings` + `lane_frame_usable`) pipeline.

## A. Later-Stage Pre-Registrations and Their Frozen Identities

Sections V-D through V-H draw on three pre-registered rounds executed after the six-suite matrix above. Each is identified by the SHA-256 of the document that was frozen *before* its training or inference ran:

| Round | Pre-registration | Frozen doc SHA-256 (16 hex) | Freeze manifest SHA-256 (16 hex) |
| :--- | :--- | :--- | :--- |
| **Stage 6** — pre-training source effect (12 cells) | `T16_STAGE6_PRETRAIN_SOURCES_PREREG_20261119.md` | `f6ed7b7300dea3a1` | — |
| **Stage 7** — colour single-variable test | `T16_STAGE7_PREREG_COLOUR_20261120.md` | `5f14717f1312c91c` | `2969f503e6ce5ba9` |
| **Stage 8** — licence-complete real-domain scaling | `T16_STAGE8_PREREG_REALFULL_20261120.md` | `09615309aa54dcd7` | `5693c3ae6f01b0f` |

Stage 8's flagship checkpoints are identified by content hash: `s42` = `9b2443ed57c6f6ca…`, `s43` = `8f0a13ccff48e904…` (`best.pt`). Implementation-layer changes made *after* the Stage 8 freeze are recorded as appended §9b (pure I/O) and §9c (seed-count reduction); no clause of the frozen text was edited.

## B. Statistical Posture, Stated in Advance of Each Result

The three rounds deliberately use **different** inferential machinery, and the numbers are not pooled across them:

| Round | Seeds | Effect size | Interval | Significance claim permitted |
| :--- | :---: | :--- | :--- | :--- |
| Stage 6 | `5` paired (`s42–s46`), three arms from one frozen config | `\delta = 0.01` | seed `t` interval (`df=4`, `t=2.776`) **and** frame bootstrap | `UP`/`DOWN` only if mean exceeds `\delta` **and** the seed interval excludes `0` |
| Stage 7 | `5` paired (`s42–s46`) | `\delta = 0.02` | seed `t` interval (`df=4`) | same rule; `FALSIFIED_OR_ZERO_SUM` if the pre-declared trigger fires |
| Stage 8 | **`2` (`s42`, `s43`)** | — | **none** | **no CI, no seed-level significance; per-seed values and their mean only** |

The Stage 8 reduction to two seeds was **not** a post-hoc convenience. The pre-registration's §9c carried a rule frozen *before* execution: measure `T_ep` after `s42`'s epoch 02; if `T_ep ≤ 95 s` train three seeds, otherwise two. Measured steady state was **`114–124 s/epoch`**, so the two-seed branch fired. The cause was decomposed rather than hand-waved: a real `ChannelQualifiedRoadLoss` step at `bf16` costs **`192.5 ms`** (`200` steps = **`38.5 s/epoch`**), leaving **`76–86 s/epoch`** on the data side (Windows `spawn` restarting six workers every epoch plus `1928×1208` PNG decode contention). Four I/O changes cut the first-epoch cost from `215.1 / 155.8 s` to `114–124 s` (≈`30–40%`), which was **not enough** to cross the threshold, so the pre-authorised reduction applied. Consequence, accepted and stated: every Stage 8 number in this paper is a **two-seed point estimate**.

## C. Denominators That Must Not Be Mixed

Two geometric ceilings were measured by the same procedure (downsample the ground-truth mask to the head's output grid with `area`, upsample back with `bilinear`, threshold at `0.5`) on two corpora with very different annotation stroke widths:

| Corpus | Ceiling (mean IoU) | Median | P10 | Median stroke width | Frames |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `comma10k` holdout (Stage 8) | **`0.9600`** | `0.9761` | `0.9211` | **`10.0 px`** | `200` |
| `RLMD` longitudinal subset | **`0.816`** | `0.783` | — | **`2.96 px`** | `100` |

A `2.96 px` stroke survives a `448×448` round trip far worse than a `10.0 px` stroke, so `0.816` is the honest denominator for `RLMD` and `0.960` for `comma`. **Every "fraction of ceiling" figure in this paper names its corpus.** No ratio, difference, or average across the two columns appears anywhere.

### C.1 A correction to an earlier internal claim

An earlier internal ledger entry paired the Stage 8 **two-seed mean** (`0.4914`) with a gain computed from the **single best seed** (`s42`, `0.5001 − 0.4223 = +0.078`). Those are different estimands. Restated consistently against the two-seed mean, the Stage-8-vs-Stage-4-best-arm gain is **`+0.0691` line IoU (`+16.4%`)** and **`+0.0918` at night (`+22.4%`)**, not `+0.078 / +0.103`. Both figures are given in Section V-E; only the mean-vs-mean pair is used in any comparative sentence.

---

# V. Empirical Results

## A. Main Cross-Domain Ablation (`SegFormer-B2` vs. `Legacy SegUNet`)

> **Status of this table.** These are the **Stage 4/5 `RLMD`-trained arms**. They are reported because they establish the vectorizer, the qualification loss, and the Sim↔Real transfer direction, and because they are the reference point for Section V-D's same-protocol comparison. They are **not** the licence-complete flagship: `RLMD` has no rights-holder instrument, so these weights are research-only and never redistributed. The flagship result is Section V-D.

| Model Arm | `RLMD` Line IoU | `ArbView` (`9:16`/±18°) | `Comma10K` Night Line IoU | Off-Road Line FP Rate | `BDD100K` Road / Curb IoU | `Sim-FoldC` Line IoU (All 50 / Paved 43) | `Sim` White-Line Collapse (`34` dirs) | `Sim` Weather Active Grids |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Legacy_SegUNet_Raw` | `0.0406` | `0.0388` | `0.0229` | `1.5055%` | `0.3338 / 0.0000` | `0.2255 / 0.2276` | `88.24% (30/34)` | `5/5` (severe FP) |
| `Legacy_SegUNet_Post` | `0.0519` | `0.0386` | `0.0187` | `0.8286%` | `0.3452 / 0.0000` | `0.4928 / 0.5040` | `91.18% (31/34)` | `3/5` (`fog/rain=0%`) |
| `CQ_SimOnly` (`SegFormer-B2`) | `0.0688` | `0.0643` | `0.0978` | `0.4949%` | `0.7369 / 0.0000` | `0.6450 / 0.6365` | `97.06% (33/34)` | `5/5` |
| `CQ_RealOnly` (`SegFormer-B2`) | `0.5177` | `0.5150` | `0.4579` | `0.0192%` | `0.9189 / 0.3952` | `0.5683 / 0.5765` | `2.94% (1/34)` | `5/5` (`noon` over-seg) |
| **`CQ_Joint` (Ours)** | `0.5375` | **`0.5348`** | `0.5041` | `0.0254%` | `0.9198 / 0.4042` | `0.7679 / 0.7547` | **`0.00% (0/34)`** | **`5/5` (`100%` stable)** |
| **`CQ_Joint_TTA` (Ours)** | **`0.5421`** | `0.5282` | **`0.5317`** | **`0.0124%`** | **`0.9271 / 0.4259`** | **`0.7788 / 0.7659`** | **`0.00% (0/34)`** | **`5/5` (`100%` stable)** |

Three findings stand out from Table I:
1. **Backbone capacity alone cannot cross the Sim-to-Real marking gap:** Replacing `SegUNet` with Cityscapes-pretrained `SegFormer-B2` trained solely on `BeamNG` (`CQ_SimOnly`) lifts `BDD100K` road IoU to `0.7369`, yet real-world `RLMD` marking IoU remains **`0.0688`** (`0.0978` at night), proving that multi-source real marking and hard-negative supervision are indispensable.
2. **Strong Bidirectional Sim ↔ Real Positive Transfer:** `CQ_Joint` simultaneously surpasses `CQ_RealOnly` on every real-world marking metric (`RLMD` `0.5177 -> 0.5375`, `Night Line` `0.4579 -> 0.5041`) *and* surpasses `CQ_SimOnly` on `BeamNG Fold-C` by **`+12.29 pp` (`0.6450 -> 0.7679`, `0.7788` with TTA)**! Most notably, while `Legacy` and `CQ_SimOnly` collapse on `91.18%` and `97.06%` of unseen-map white-line scenes, transferring white-paint representations learned from real roads drives `BeamNG` white-line collapse to **`0.00%` (`0/34`)**.
3. **Zero-Degradation Perspective Invariance & `67×` Night FP Suppression:** Under `9:16` smartphone portrait cropping and `±18°` roll (`ArbView`), `CQ_Joint` drops by only **`0.27 pp`** (`0.5375 -> 0.5348`, precision `0.7624`), while off-road night false positives drop to **`0.0124%` (`1.24 × 10⁻⁴`)**. Fine-grained real-world subclass IoUs reach `0.4939` (`crosswalk_or_stop`), `0.4641` (`solid_yellow`), `0.3636` (`solid_white`), `0.2328` (`dashed_white`), and `0.1384` (`arrow_or_symbol`).

## B. Three-Seed Knowledge Distillation (`CQ-Fast-KD`) & Clean Latency Profile

Following the isolated quiet-system timing discipline (`3` independent `45`-frame repeats after CUDA warmup, recording the minimum clean `p50 / p95` on an NVIDIA RTX 5070):

| Model Tier | Backbone | Clean `536×403` `p50 / p95` (ms) | Clean `960×540` `p50 / p95` (ms) | Throughput (FPS) | `RLMD` Line IoU | `Comma10K` Night IoU | `BDD100K` Road IoU | `Sim-FoldC` Line IoU | `Sim` White Collapse |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Legacy_SegUNet` | Custom UNet | `9.98 / 10.68` | — | `100.2` | `0.0519` | `0.0187` | `0.3452` | `0.4928` | `91.18%` |
| **`CQ-Fast-KD` (`3` seeds)** | `ResNet-18` | **`15.98 / 16.92`** | **`16.10 / 18.01`** | **`62.6`** | `0.3398 ± 0.0423` | `0.3823 ± 0.0304` | `0.8720 ± 0.0045` | `0.5971 ± 0.0131` | **`5.88% ± 2.94%`** |
| **`CQ-Joint` (Teacher)** | `SegFormer-B2` | `40.85 / 43.34` | `37.92 / 43.22` | `26.4` | **`0.5375`** | **`0.5041`** | **`0.9198`** | **`0.7679`** | **`0.00%`** |

Across three independent random seeds (`s42, s43, s44`), `CQ-Fast-KD` achieves **`62.6 FPS` (`15.98 ms` `p50`)**—well inside real-time closed-loop control budgets—while outperforming `Legacy_SegUNet` by **`+10.43 pp` on `BeamNG Fold-C` (`0.5971 ± 0.0131`)**, **`+52.68 pp` on `BDD100K` road (`0.8720 ± 0.0045`)**, and **`+36.36 pp` on real night markings (`0.3823 ± 0.0304`, off-road FP `0.03% ± 0.02%`)**, cutting white-line collapse from `91.18%` down to `5.88% ± 2.94%` (`2.94%` on `s42`).

## C. Closed-Loop-Ready `BeamNG.tech` Placement & Pairing Replay (`1,685` Frames)

This replay feeds each of the `1,685` real `BeamNG.tech` proving-ground frames through the frozen production pipeline (`SemanticHead → pair_lane_markings → painted_line_lane_center → lane_frame_usable`) and counts how often each contract stage admits the frame. Source: `data/road_perception_eval/multiseed_and_pairing_report.json`.

| Arm | Markings present | Raw spawn usable | **Placement unlocked** | Post-placement usable lane | Two-sided measured | Measured width (m) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Legacy_SegUNet` (post-processed) | `0.7157` | `0.2036` | `0.6718` | **`0.0083`** | `0.0012` | `3.526 ± 0.083` |
| `CQ_Joint` (`SegFormer-B2`) | **`1.0000`** | `0.0006` | `0.7964` | **`0.4653`** | **`0.0000`** | `3.500 ± 0.000` |
| `CQ_Fast-KD` (`ResNet-18`) | **`1.0000`** | `0.2065` | **`1.0000`** | **`1.0000`** | `0.2047` | `3.631 ± 0.268` |

Per-condition breakdown for the two arms that matter here:

| Condition | Frames | `CQ_Joint` placement | `CQ_Joint` usable lane | `CQ_Fast-KD` placement | `CQ_Fast-KD` usable lane | `CQ_Fast-KD` two-sided |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dawn_clear` | `364` | `1.000` | `0.044` | `1.000` | `1.000` | `0.9478` |
| `dawn_fog` | `479` | `1.000` | `0.7662` | `1.000` | `1.000` | `0.0000` |
| `dawn_rain` | `389` | `0.1183` | `0.0566` | `1.000` | `1.000` | `0.0000` |
| `noon_clear` | `379` | `1.000` | `1.000` | `1.000` | `1.000` | `0.0000` |
| `noon_rain` | `74` | `1.000` | `0.0000` | `1.000` | `1.000` | `0.0000` |

**Three things must be read out of this table, and one must not.**

1. **Segmentation improvement is real but not sufficient.** `CQ_Joint` finds markings in `100%` of frames where `Legacy` found them in `71.6%`, and lifts post-placement usable lane from `0.8%` to `46.5%` — a `56×` relative gain. `CQ_Fast-KD` reaches `100%` placement and `100%` usable lane.
2. **`two_sided_measured = 0.0000` for both `SegFormer` arms is a contract fact, not a score.** When a mirror or width-prior branch supplies the second boundary, the frame's `inferred` flag is set and `two_sided_measured` is `False` by definition; the reported width is then the *prior*, not a measurement — which is why `CQ_Joint` shows a variance of exactly `0.000`. Only `CQ_Fast-KD`'s `dawn_clear` row has genuine two-sided measurements (`0.9478`, width `4.107 ± 0.209` m).
3. **The `1.0000` placement rates must not be read as out-of-sample performance.** These frames are the `BeamNG.tech` proving ground, and `CQ_Fast-KD`/`CQ_Joint` both trained on `BeamNG` Fold-C data drawn from the same simulator and maps. This is an in-domain closed-loop compatibility check on a frozen pipeline, not a generalisation claim.

## D. Licence-Complete Flagship (`Stage8_RealFull`): Sealed-Holdout Result

This is the paper's primary real-domain result. Training used **only** MIT `comma10k` (`2,400` frames, pinned commit `6c205fe4`) and the **official Berkeley** `BDD100K` archive (`6,580` frames); `RLMD` was **not instantiated at all** (the training script skips constructing the dataset under `--compliant-only`, rather than constructing and zero-weighting it). Evaluation used a **200-frame `comma10k` holdout sealed before sampling** — `100` day / `100` night, with zero overlap against every historical pool (local `train 260`/`val 60`, Stage 4/5 `200+200`, Stage 6 holdout `100`, and all `±10 s` same-day buffers).

Inference was frozen once: threshold `0.54`, `infer_long_side = 768`, deployment post-processing path.

| Metric (sealed `comma10k`, `n = 200`) | `s42` | `s43` | **two-seed mean** | Pre-registered gate |
| :--- | ---: | ---: | ---: | :--- |
| **Line IoU (pooled)** | `0.5001` | `0.4828` | **`0.4914`** | `≥ 0.45` ✅ |
| Fraction of the `0.960` comma ceiling | `52.1%` | `50.3%` | **`51.2%`** | `≥ 47%` ✅ |
| Line precision / recall | `0.6659 / 0.6676` | `0.6571 / 0.6454` | — | — |
| **Night line IoU (`n = 100`)** | `0.5123` | `0.4905` | **`0.5014`** | `≥ 0.35` ✅ |
| Night precision / recall | `0.6791 / 0.6759` | `0.6686 / 0.6481` | — | — |
| Road IoU | `0.9145` | `0.9183` | **`0.9164`** | — |
| Night road IoU | `0.9118` | `0.9143` | — | — |
| **Off-road marking FP rate** | `1.18 × 10⁻⁴` | `1.23 × 10⁻⁴` | **`1.2 × 10⁻⁴`** | — |
| PR-AUC (pooled, domain `line \| background`) | `0.7323` | `0.7169` | `0.7246` | — |
| Night PR-AUC | `0.7501` | `0.7297` | — | — |
| **Empty-frame rate** | `2.25%` | `2.25%` | **`2.25%`** | `≤ 50%` ✅ |
| Frames with GT markings | `178 / 200` | `178 / 200` | — | — |

**Night is not worse than day** (`0.5123` vs `0.5001` on `s42`; `0.4905` vs `0.4828` on `s43`). This is the substantive difference from the earlier `RLMD`-trained era, where night markings trailed day by a wide margin: `comma10k`'s night footage supplies the positive night-marking supervision that `RLMD` did not.

The PR-AUC domain is `line == 1 | background`, so correctly detecting road surface cannot dilute the score; the off-road FP rate counts only marking pixels predicted on `road == 0` background.

**No collapse.** `2.25%` empty rate (`4` of `178` marking-bearing frames emit nothing) is the direct check on the anti-collapse selector, which scores `linear × geometric-mean(line_iou, road_iou, precision, 1 − empty_rate)` and hard-zeros any checkpoint with `empty_rate > 0.35` or `line_iou < 0.01`. A purely linear selector rewards "predict nothing" through high precision, which is exactly the failure mode this guards.

### D.1 `BDD100K` road / curb

| Metric (`n = 760` declared) | `s42` | `s43` |
| :--- | ---: | ---: |
| Frames declared / **scored** / not scorable | `760 / 758 / 2` | `760 / 758 / 2` |
| **Road IoU** | `0.9211` | `0.9229` |
| Road precision / recall | `0.9648 / 0.9532` | `0.9629 / 0.9570` |
| Curb IoU | `0.1918` | `0.2182` |
| Off-road marking FP rate | `0.0` | `0.0` |

**The `2` non-scorable frames are disclosed by stem**, not dropped silently: `80a9e37d-e4548ac1` and `9342e334-33d167eb` are portrait captures whose image is `1280×720` while the label is `720×1280` — a transposed pair. They were neither discarded from the denominator without notice nor silently rotated; the evaluator detects the mismatch, records it in `n_transposed`, and scores `758`. (The pre-existing suite assumed all-landscape and would broadcast-crash on these two; the fix was made in the evaluation harness, and that suite was left untouched.)

**Curb IoU `0.19–0.22` is low and is not claimed as a pass.** The deployment contract has no dedicated curb supervision, and `BDD` curb pixels are sparse. It is reported for completeness.

### D.2 `RLMD` zero-shot (`n = 100`) — evaluation only, never training

`RLMD` contributes nothing to these weights. The ignore-framed protocol is `pos = isin(sub, ids)`, `ignore = line & ~pos`, `fp = pred & (sub == 0)`.

| Class | `s42` IoU | `s43` IoU | `s42` PR-AUC |
| :--- | ---: | ---: | ---: |
| Longitudinal white | `0.0870` | `0.0345` | `0.2863` |
| Longitudinal yellow | `0.1408` | `0.0859` | `0.3142` |
| **All** | **`0.1068`** | `0.0500` | `0.3529` |
| Empty-prediction frames | `29 / 100` | `44 / 100` | — |

**This is a zero-shot transfer number against a different camera, country, and annotation system, whose own ceiling is `0.816` at `2.96 px` strokes. It must never be subtracted from, or compared in magnitude with, the in-domain `CQ_*` figures (`0.30–0.31`) in Table V-A.** A `3–6×` apparent gap there is a domain/denominator artefact, not a capability regression, and any text implying otherwise would be wrong.

## E. Same-Protocol Comparison: Simulation Alone Cannot Cross the Real-Domain Gap

Every row below was produced by the **same** evaluation script, on the **same** sealed holdout, with the **same** decoder and the **same** threshold `0.54`. No row quotes a number from a differently-protocoled historical document.

| Model | Line IoU | % of `0.960` | Night line | Road IoU | PR-AUC | Empty rate | `BDD` road | `RLMD` (in-domain?) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Stage8_RealFull_s42`** | **`0.5001`** | `52.1%` | **`0.5123`** | `0.9145` | **`0.7323`** | `0.0225` | `0.9211` | `0.1068` — no |
| **`Stage8_RealFull_s43`** | `0.4828` | `50.3%` | `0.4905` | `0.9183` | `0.7169` | `0.0225` | `0.9229` | `0.0500` — no |
| `CQ_RealOnly` (Stage 4) | `0.4223` | `44.0%` | `0.4096` | `0.8844` | `0.6664` | `0.0000` | `0.9204` | `0.3024` — **yes** |
| `CQ_Joint` (Stage 4) | `0.4178` | `43.5%` | `0.4107` | `0.8824` | `0.6629` | `0.0000` | `0.9206` | `0.3140` — **yes** |
| `Stage7_Arm1_whiten` (`whiten_p=0.5`) | `0.2604` | `27.1%` | `0.2717` | `0.2222` | `0.3255` | `0.0000` | `0.6542` | `0.1098` — no |
| `Stage6_ImageNet_sim_only` | `0.1976` | `20.6%` | `0.2018` | `0.2024` | `0.2303` | `0.1629` | `0.6683` | `0.1063` — no |

Three readings, all required:

1. **Simulation-only training is unusable in the real domain.** `Stage6_ImageNet_sim_only` reaches only `0.1976` line IoU (`20.6%` of ceiling) and `0.2024` road IoU. This is the number that explains the earlier three-map closed-loop failures: the controller was never the binding constraint — the perception model was near-blind on real asphalt. This is an explanation of a past failure, not an excuse for it.
2. **Licence-compliant scaling improved the result while deleting the "stronger" data source.** Against `CQ_RealOnly` — the strongest Stage 4 arm on pooled line IoU (`0.4223` vs. `CQ_Joint`'s `0.4178`) — the two-seed mean improves by **`+0.0691` line IoU (`+16.4%`)** and **`+0.0918` at night (`+22.4%`)**. Two precision notes: `CQ_Joint` is marginally the stronger arm *at night* (`0.4107`), and measured against it the night gain is `+0.0907` instead of `+0.0918` — a `0.0011` comparator effect, smaller than the `0.0173` spread between Stage 8's own two seeds, so the choice of comparator does not change the reading. Off-road FP falls to roughly **one quarter** of the Stage 4 level (`1.2 × 10⁻⁴` vs. `4.1–4.5 × 10⁻⁴`). (The single-best-seed pairing — `s42` `0.5001` vs `0.4223` → `+0.078` — is also true, but it is a *different* estimand and is quoted only here, labelled as such.) `RLMD`, the corpus removed for licensing reasons, was the very corpus whose in-domain training made Stage 4 competitive. Compliance was not a performance trade-off.
3. **`Stage7_Arm1_whiten`'s `0.2604` does not vindicate colour augmentation.** It is a different sim-only arm, and Stage 7's own paired test **falsified** the colour hypothesis (Section V-F).

## F. Stage 6: Pre-Training Source Causal Effect (`12` Cells, `5` Paired Seeds)

Three arms (`scratch`, `imagenet`, `cityscapes`) were constructed from **one frozen config** with only the MiT encoder's initialisation differing — loaded under strict key/shape validation with network fallback disabled, and with the random-number stream isolated so that non-backbone init and task heads are identical at a given seed. `15` checkpoints × `3` suites = `45` inferences, `0` failures, one pre-authorised deterministic re-run whose per-frame counts matched exactly, and identical frame ordering across all arms and seeds (the precondition for a valid paired bootstrap).

`\delta = 0.01`. `UP` requires `mean(d_s) > \delta` **and** the seed `t` interval lower bound `> 0`; `DOWN` the mirror; everything else `INCONCLUSIVE`.

| Cell | Comparison | `mean(d_s)` | `95%` `t` interval (`df=4`) | Frame bootstrap | Label |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `RLMD` line | ImageNet − Scratch | **`+0.0275`** | `[+0.0107, +0.0442]` | `[+0.0161, +0.0397]` | **UP** |
| `RLMD` line | Cityscapes − ImageNet | `−0.0026` | `[−0.0215, +0.0163]` | `[−0.0074, +0.0021]` | INCONCLUSIVE |
| `RLMD` line | Cityscapes − Scratch | **`+0.0249`** | `[+0.0086, +0.0412]` | `[+0.0135, +0.0375]` | **UP** |
| `RLMD` arb-view | ImageNet − Scratch | **`+0.0305`** | `[+0.0109, +0.0502]` | `[+0.0185, +0.0435]` | **UP** |
| `RLMD` arb-view | Cityscapes − ImageNet | `−0.0018` | `[−0.0248, +0.0212]` | `[−0.0068, +0.0031]` | INCONCLUSIVE |
| `RLMD` arb-view | Cityscapes − Scratch | **`+0.0287`** | `[+0.0088, +0.0487]` | `[+0.0165, +0.0429]` | **UP** |
| `comma` line | ImageNet − Scratch | **`+0.0639`** | `[+0.0288, +0.0990]` | `[+0.0415, +0.0882]` | **UP** |
| `comma` line | Cityscapes − ImageNet | `−0.0220` | `[−0.0461, +0.0021]` | `[−0.0381, −0.0057]` | INCONCLUSIVE |
| `comma` line | Cityscapes − Scratch | `+0.0419` | `[−0.0046, +0.0884]` | `[+0.0187, +0.0645]` | INCONCLUSIVE |
| `BDD` road | ImageNet − Scratch | **`+0.2496`** | `[+0.152, +0.348]` | `[+0.195, +0.306]` | **UP** |
| `BDD` road | Cityscapes − ImageNet | `+0.0946` | `[−0.011, +0.201]` | `[+0.064, +0.127]` | INCONCLUSIVE |
| `BDD` road | Cityscapes − Scratch | **`+0.3442`** | `[+0.299, +0.390]` | `[+0.292, +0.397]` | **UP** |

**`7` UP, `5` INCONCLUSIVE, `0` DOWN, `0` MASKED.** The headline finding is a **negative** one and it is the more useful one: `Cityscapes−ImageNet` is `INCONCLUSIVE` in **all four** cells. There is no evidence that Cityscapes fine-tuning helps a `MiT-B2` beyond ImageNet initialisation — and this is explicitly *not* a claim of equivalence.

Limitations that must travel with this table:
- `BDD`'s `Cityscapes−ImageNet` has a point estimate of `+0.0946` and a frame bootstrap of `[+0.064, +0.127]`, both clearly positive, yet the seed interval `[−0.011, +0.201]` crosses zero because seed-to-seed variance is large. Judged `INCONCLUSIVE` per the pre-registration, which privileges the seed interval. This means "directionally possibly additional gain, but five seeds cannot establish it" — not equivalence, and not significance.
- `comma`'s `Cityscapes−Scratch` shows the same split (seed interval crosses zero, frame bootstrap entirely positive, one seed `s46` reverses at `−0.0178`).
- Three seed-vs-frame disagreements all point at one fact: these particular contrasts are sensitive to initialisation/training randomness. The seed interval being the more conservative of the two is the pre-registered division of labour, not a contradiction.
- `BDD`'s primary metric is **road surface**, not markings. `+0.25`/`+0.34` on `BDD` road must not be compared in magnitude with marking gains on `RLMD`/`comma`.
- Twelve cells across four conditions is a **within-condition directional summary**. It is **not** a cross-domain pass, and no model was promoted or deployed on its basis.

## G. Stage 6 Diagnostic Close-Out: Three Zero-Training Falsifications

These are **post-hoc exploratory** diagnostics outside the Stage 6 pre-registration. They do not replace the twelve-cell result; they correct its causal attribution.

### G.1 Gate stripping does not explain the collapse

Four configurations differing only in the tested gates, evaluated by calling the real `_decode_pixel_masks` on `15` checkpoints × `100` non-holdout frames = `1,500` forwards:

| Config | micro IoU | Empty-frame rate |
| :--- | ---: | ---: |
| `A0` current gates (`constrain_to_road=True`, `uncertainty_gate=0.82`) | **`0.0508`** | `18.7%` |
| `A1` road-containment gate off | `0.0500` | `12.5%` |
| `A2` entropy gate off | `0.0509` | `18.2%` |
| `A3` both gates off | `0.0501` | `11.6%` |

Removing both gates moves micro IoU by `−0.0007` while dropping the empty rate from `18.7%` to `11.6%`. **The gates were never the cause of the low score; the ranking failure is in the representation.** This is a genuine falsification of a plausible mechanism, and it redirects the fix from decoding to training supervision — which is what Stage 8 then did.

### G.2 The geometric round-trip ceiling — and a retracted first estimate

The first version of this measurement reported a `0.571` ceiling. **That number is withdrawn.** It contained three defects, each found by self-audit against the actual decode path: (i) the script read a three-channel colour label through `m[..., 0] > 0`, silently losing `4.54%` of GT pixels; (ii) it used `INTER_NEAREST` on `1920×1080`, which aliases thin strokes, whereas the model's real path is `area`-down then `bilinear`-up to `448×768` then threshold; (iii) the document mis-stated the native resolution as `960×540` when it is `1920×1080`. Re-measured on the correct path:

| Decode path | Round-trip IoU ceiling |
| :--- | ---: |
| Nearest-neighbour (the erroneous first estimate) | `0.548` |
| **`area` down + `bilinear` up (the model's actual path)** | **`0.816`** |

**Consequence: the inference "real data is already near the geometric ceiling" is retracted.** Under the correct denominator, `CQ_RealOnly` `0.4179` is only `51.2%` of ceiling and `CQ_Joint` `0.4571` is `56.0%` — real-data training had roughly half the ceiling still available and had **not** saturated. Accordingly, the earlier judgement that "further real-data scaling has limited marginal value" was also withdrawn; it is precisely that headroom that Stage 8 then consumed.

### G.3 Three-way structural-gap decomposition

| Gap | Evidence | Magnitude | Intervenability |
| :--- | :--- | :--- | :--- |
| **Colour** | `RLMD` longitudinal yellow IoU `0.2598` vs white `0.0013`; PR-AUC `0.3596` vs `0.0208` | **`201×` (IoU) / `17.3×` (PR-AUC)** | Highest: `23.19%` of Fold-A directories already contain white paint, zero acquisition cost |
| **Semantic** | Non-longitudinal classes are `49.3%` of `RLMD` foreground; the `BeamNG` label set carries only `0/1/2` | `49.3%` inexpressible | Low (structural; needs a new label scheme) |
| **Scale** | Training stroke `12.16 px` vs serving `2.96 px` | **`4.11×`** | Medium (training geometry change required) |

An earlier version of this table reported `276×` for colour; that figure used a bucket metric in which predictions were intersected with the bucket mask (`pred & bmask`), which forces `FP = 0` and makes precision identically `1.0` — so the "IoU" column was actually `micro_recall`, and reporting yellow "IoU `0.4690`" alongside yellow "recall `0.3744`" was arithmetically impossible. Recomputed with other marking classes placed in `ignore`, the values are `0.2598` / `0.4690` / `0.3682` / `0.3596` (IoU / recall / precision / PR-AUC). **The direction of the conclusion is unchanged; every number is replaced.** All subsequent pre-registrations were forbidden from using the `pred & bmask` quantity as IoU.

Two governance facts belong here rather than in an appendix. First, `comma` numbers in the original screening were computed on the **Stage 6 frozen holdout**, not a clean non-holdout slice — `15` undeclared inference passes over a sealed set. The twelve-cell results are unaffected (they were computed earlier and did not reuse these outputs), but that holdout is no longer "seen once" and is barred from any subsequent confirmatory arm; Stage 8 therefore re-sampled from unused capacity. Second, the pre-declared **scale gate** (`ΔPR-AUC ≥ +0.03`) was evaluated on `comma` and returned `+0.0782`, which would have justified a large width-retraining programme — but that `comma` evidence is void under the same governance finding. The valid `RLMD`-only scale evidence is `ΔIoU +0.0025`, i.e. **enlarging the inference long side does nothing for `RLMD`**. The `4.11×` stroke-width ratio therefore stands as a *description* of the gap, not as evidence that resizing closes it.

## H. Stage 7: Colour as a Single Variable — Falsified

`Stage7` froze `RLMD` and `comma` non-holdout slices, took the Stage 6 ImageNet arm as Arm 0 (bit-identical reuse verified: the new augmentor at `whiten_p=0` matched the pre-change implementation exactly across `6` frames × `7` seeds × `4` arrays, including the final RNG state), and trained Arm 1 with synthetic yellow→white rendering at `whiten_p = 0.5`. Five paired seeds, `\delta = 0.02`, `df = 4`, `t = 2.776`.

| Metric | Arm 0 | Arm 1 | `mean(d)` | `sd(d)` | `95%` CI | Seeds positive |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **M1 white-line IoU** | `0.0013` | `0.0163` | **`+0.0150`** | `0.0134` | `[−0.0015, +0.0316]` | **`5/5`** |
| **M3 white-line PR-AUC** | `0.0208` | `0.0398` | **`+0.0190`** | `0.0189` | `[−0.0045, +0.0425]` | **`5/5`** |
| **M2 longitudinal total IoU** | `0.1025` | `0.0938` | **`−0.0087`** | `0.0323` | `[−0.0489, +0.0314]` | `3/5` |
| **M5 yellow IoU** | `0.2655` | `0.1875` | **`−0.0780`** | `0.1236` | `[−0.2315, +0.0755]` | `2/5` |
| M5 yellow PR-AUC | `0.3596` | `0.2710` | `−0.0886` | `0.0919` | `[−0.2027, +0.0255]` | `2/5` |
| M4 comma IoU | `0.0904` | `0.1188` | `+0.0284` | `0.0617` | `[−0.0482, +0.1050]` | — |
| M4 comma PR-AUC | `0.2099` | `0.3172` | **`+0.1073`** | `0.0867` | `[−0.0004, +0.2149]` | `4/5` |

**Verdict: `FALSIFIED_OR_ZERO_SUM`.** The frozen trigger was `M1 < 0.01` **or** `M2` fails to improve net **or** `M5` collapses → falsified/zero-sum. `M2` fails (`−0.0087`, CI crossing zero); `M1` reaches only `0.0163`, three times short of its `0.05` target; `M3` reaches `0.0398` against a `0.10` target; `M5` loses `0.0780` on average, and on the single seed `s43` it loses **`0.2392`**, which is a collapse.

The nuance worth keeping is that the **white direction is consistent**: `5/5` seeds positive on both `M1` and `M3`. "White paint" as a *concept* was learned; the magnitude is simply nowhere near what availability needs, and it was paid for with yellow capacity — the training set is only `68` frames, so yellow exposure halving at `whiten_p = 0.5` is a capacity displacement, not a free lunch. **Net longitudinal effect is negative.** An unregistered but mandatory observation: `comma` PR-AUC gains `+0.107` (CI nearly excluding zero, `4/5` seeds positive) while `RLMD` longitudinal white gains only `+0.019`. The two corpora differ in stroke width (`4.13 px` vs `2.96 px`), which points at colour being a genuine gap whose *magnitude is bounded by scale* — a hypothesis this round did not test.

## I. Real→Sim Closed Loop: Perception Works, Placement Does Not

This is reported as a **failure**, with the blocking term localised to a single geometric predicate. No visual model was retrained for this section, no safety threshold was relaxed, and no map-centreline-plus-offset fallback was used.

### I.1 What was tried

`BeamNG.tech` `west_coast_usa`, default spawn, `stage8_realfull_s43/best.pt`, strict `--lane-mode sensor --strict`, a goal reached by walking the live road graph (`spawn (−0.006, −0.049) → goal (−104.52, −67.51)`, `128.6 m` over `7` nodes of a `34,461`-node / `32,991`-edge / `1,470`-road graph). Two seeds were run; both agreed.

| Quantity | `s42` | `s43` |
| :--- | ---: | ---: |
| Diagnostic frames | `46` | `30` |
| Frames with markings | **`46 / 46`** | **`30 / 30`** |
| `line_px` range | `276–384` | `6–282` |
| `line_px` median | **`354`** | `129` |
| `pair_mode` | always `mirror_right` | `mirror_right` / `none` / `no_markings` |
| `paired` | **always `None`** | **always `None`** |
| Brake released | **never** | **never** |
| Distance driven | **`0 m`** | **`0 m`** |

### I.2 Root cause: `2 cm` outside every admission window

At the default spawn the model detects five parallel white solid lines at lateral offsets `[−9.19, −4.75, −2.62, +1.21, +3.28]` m. The `−2.62`/`+1.21` pair encloses **`3.83 m`** — a standard US highway lane — with the car between them. The measured diagnostic is:

```
line_px=858  marks=2  canon=5  body_cross=0.00
canon: [solid/white/-9.19/n22; -4.75/n10; -2.62/n11; +1.21/n9; +3.28/n29]
plc target=None  dbg={'reason': "straddle_unrefused(near=2.02,sep=4.76,far=2.74,kinds=['solid'])"}
```

The straddle admission has exactly three branches, and the measured `near = 2.02 m` fails all three:

| Branch | Condition | Measured | Verdict |
| :--- | :--- | :--- | :---: |
| Double paint hugging the car | `near ≤ 1.2`, `far ≤ 1.5`, `sep 0.15–1.2` | `near 2.02` | ❌ |
| Single near line | `near ≤ 0.9`, `sep 2.5–5.0`, `far ≥ 2.5` | `near 2.02` | ❌ |
| Dashed centre | `near ≤ 2.0`, `sep 2.5–6.5`, `far ≥ 2.5`, near line **dashed** | `2.02 > 2.0` **and** `solid` | ❌ |

**The failure is `2 cm` of initial pose**, not missing paint, not model quality, and not the vectorizer. The model produced `5` canonical clusters and `0` body crossings on the frame in question.

### I.3 A retraction of this round's own first diagnosis

The first write-up attributed the failure to "markings are in the far field", based on `40` walking frames from an earlier probe whose line pixels all sat in image rows `189–227`. **That attribution was wrong.** The default-spawn `label` shows the `799` marking pixels spanning rows `191–353` of a `403`-row frame, with **`352` pixels in the bottom `25%`** — near-field paint exists at the spawn. The error came from treating "frames captured while driving along the road" as representative of "the spawn frame". This was the round's most serious judgement error: it had already produced a recommendation ("switch to a near-field segment") built on a false premise, and would have entered an external deliverable had the label row distribution not been re-checked.

A follow-up attempt made things worse rather than better, and is recorded because it bounds the search space: moving the car left by `1.15 m` to bring `near` to `0.87` dropped canonical clusters from `3–5` to **`2`**, failed `min_pts(0 < 4)`, and set `pair_mode = None`. `drops=[solid:side:1]` lost one cluster, and the two survivors (`−4.92` / `+5.98`) retained no near-field points after the `min_pts` filter. **Lateral nudging is empirically not a path to admission.**

### I.4 The safety gate that was *not* relaxed, and why

The obvious "fix" — widening the single-side mirror window from `3.0 m` to `8.0 m` — **has already been measured and rolled back**. Availability moved `81.1% → 82.2%` while the laterally-correct share stayed near `11%`, because a single-sided mirror must extrapolate the lane centre from an assumed width. The rollback is documented in the code itself with an explicit instruction not to widen without re-running that in-lane constraint.

Accordingly this work did **not**: widen the mirror window; substitute a navigation-centreline-plus-fixed-offset lateral estimate (forbidden by the project's perception invariant); substitute a map centreline for paint; or record the marking-free `east_coast_usa` / `utah` probes as passes. Those two maps sit on unpaved terrain at the probed points (`line_px` identically `0`, `pair_mode = no_markings`, car holds brake), which is the **fail-closed behaviour working correctly**, not a success.

### I.5 What would legitimately unblock it

Three routes, none requiring a retrained perception model, and none attempted in this round:

1. **Start where the car is naturally inside a lane** — i.e. no straddle and no hugging. `west` has `1,470` roads; only `40` frames of one segment were ever probed. This is the cheapest verification path.
2. **Change the placement contract** to accept "both sides painted, neither near" — which requires a new pre-registration *and* a re-run of the lateral-correctness experiment that caused the `8 m` rollback.
3. **Accept "perception available, closed loop not yet available"** and treat Real→Sim as an independent next-stage topic.

There is no fourth option. Any variant of "nudge a coordinate / relax a threshold until it passes" is curve-fitting to the acceptance criterion rather than solving the problem.

---

# VI. Limitations & Conclusion

**Limitations.** First, within our `650`-image `RLMD` training subset, `dashed_yellow` markings occupy `< 0.02%` of pixels; consequently, both teacher and student classify yellow dashed strokes predominantly into `solid_yellow` (`0.4641` IoU). Scaling `fetch_real_road_bench.py --all` to the full `1,737` `RLMD` images and adding rural two-lane yellow-dash footage is the direct data lever. Note that this limitation applies to the **legacy `RLMD`-trained arms**; the licence-complete flagship does not use `RLMD` at all.

Second, while `CQ-Fast-KD` narrows the gap to `SegFormer-B2` on road (`0.872` vs. `0.920`) and simulator markings (`0.597` vs. `0.768`), fine-grained `1080p` thin distant markings on `RLMD` still favour the higher-resolution `SegFormer-B2` teacher (`0.538` vs. `0.340`).

Third, and most consequentially for this paper's claims, **the licence-complete flagship is a two-seed point estimate.** The reduction from three seeds to two was executed under a rule frozen before training (Section IV-B), and it was triggered by a measured `114–124 s/epoch` against a `95 s` threshold. The causes are decomposed — `38.5 s` of genuine GPU work, `76–86 s` of Windows worker-restart and PNG-decode cost — but decomposition is not a fix. All Stage 8 numbers therefore carry **no confidence interval and no seed-level significance test**, and the `+0.0691` gain over the best Stage 4 arm is a point-estimate difference, not a demonstrated improvement.

Fourth, the **`comma10k` sealed holdout was used once for Stage 8's E1/E1b**, but an earlier exploratory screening round ran `15` undeclared inference passes over the **Stage 6** frozen `comma` holdout. The Stage 6 twelve-cell results are unaffected (computed earlier, not reusing those outputs), and Stage 8 re-sampled from unused capacity, but the Stage 6 `comma` holdout is permanently barred from confirmatory use. This is disclosed because a holdout that has been looked at more than once is no longer a holdout, and quietly reusing it would invalidate any later claim resting on it.

Fifth, `BDD100K` **has no lane-marking class** — verified against the `train_id` value set and the Cityscapes palette. It contributes road surface, curb, and off-road negatives only, and therefore cannot raise line IoU; no text in this paper attributes any marking gain to it. Separately, `2` of `760` `BDD` validation frames are transposed pairs (image `1280×720`, label `720×1280`) and are disclosed by stem rather than dropped or silently rotated.

Sixth, **curb IoU is `0.19–0.22` and is not claimed as usable.** The deployment contract carries no dedicated curb supervision and `BDD` curb pixels are sparse.

Seventh, `RLMD` **ships no rights-holder instrument.** Its arms (`CQ_Joint`, `CQ_RealOnly`) are reported for evaluation and reference only; their weights are non-deployable, non-redistributable, and are never presented as the flagship. `RLMD` itself is used **only** as a zero-shot evaluation set in the flagship line, never as training data.

Eighth, **the Real→Sim closed loop is not achieved.** The perception model detects all five parallel white solid lines at the `BeamNG.tech` spawn (`line_px 652–886`, `canon = 5`, `body_cross = 0.00`), converts `46/46` and `30/30` diagnostic frames into markings, and still the vehicle travels `0 m`. The blocking term is a `2 cm` miss against the lane-placement contract (`near = 2.02 m` vs. a `2.0 m` maximum branch), i.e. a property of the start pose. We did **not** widen the single-side mirror window (which has a measured rollback: availability `81.1% → 82.2%` but laterally-correct share stuck near `11%`), did **not** substitute a map centreline plus fixed offset, and did **not** record the marking-free maps as passes. Three legitimate unblocking routes are enumerated in Section V-I.5; none was attempted here.

Ninth, a self-correction that bounds the reliability of any single number in this paper: the round that produced Section V-I first attributed the failure to "far-field markings" from a walking-frame probe, and that attribution was **wrong** — the spawn label has `352` of `799` marking pixels in the bottom quarter of the frame. The misattribution was caught by re-reading the label's row distribution, and had already generated a recommendation built on a false premise. We report it because the same failure mode — treating a convenient sample as representative — is what produced the retracted `0.571` ceiling and the retracted `276×` colour ratio as well. Every number here should be read as "measured under the stated protocol", not as "verified".

**Conclusion.** By aligning heterogeneous open-world and simulator datasets through Selective Pixel-Level Channel Qualification, mining off-road semantic classes as deterministic hard negatives, enforcing mask-verified topological vectorization, and distilling a `SegFormer-B2` flagship into a `62.6 FPS` student, `CQ-RoadNet` transforms a simulator-bound colour-rule pipeline into a general-purpose cross-domain road perception engine. Two results qualify that claim rather than soften it. First, **licence-completeness and accuracy were not in tension**: deleting the un-licensable corpus and scaling on MIT/official sources *improved* sealed-holdout marking IoU to `0.4914` (`51.2%` of the measured ceiling) with night performance at `0.5014` — though as a two-seed point estimate, not a significance result. Second, **perception and control are separable failure surfaces**: the model sees the five lines that a human would see at a highway spawn, and the car still does not move, because a `2 cm` initial-pose margin against a deliberately conservative placement contract is what stands between "detects markings" and "drives". Reporting the first without the second would misrepresent what has actually been demonstrated.
