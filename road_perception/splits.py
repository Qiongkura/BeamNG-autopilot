"""Group-aware, stratified internal splits for the real-domain training pools.

The upstream trainer splits each real dataset by "take the last 12%", which on
comma10k means the validation slice is whatever sorts last -- and comma stems
carry a <clip-hash>@<timestamp> identity, so "last by name" clusters whole
driving clips together and can hand the internal validation set a single
recording session. That flatters the selection score and makes early stopping
noisy. This module builds splits that respect three constraints:

  1. **Group containment**: every frame of a clip (same 16-hex clip hash) lands
     on the same side of the split. A clip is never half-trained/half-validated.
  2. **Stratification**: comma is balanced on day/night; BDD is balanced on a
     coarse scene prefix so one street does not dominate either side.
  3. **Determinism**: the same (items, seed, val_frac) always yields the same
     split, independent of directory listing order.

It is a *pure* function over item identities; it does not read pixels, so it
cannot leak image content into a decision.

Import this from the trainer; do not change the historical dataset classes.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

CLIP_RE = re.compile(r'_([0-9a-f]{16})_')
TS_RE = re.compile(r'(\d{4}-\d{2}-\d{2})--(\d{2})-(\d{2})-(\d{2})')
NIGHT = set(range(18, 24)) | set(range(7))


def _digest(*parts: str) -> str:
    return hashlib.sha256('|'.join(parts).encode('utf-8')).hexdigest()


def comma_group(stem: str) -> str:
    """Clip identity for a comma10k stem, or the stem itself when unknown.

    A null group is *not* evidence of independence (same rule the frozen
    Stage 6 sampler used); grouping only by what the filename actually states.
    """
    m = CLIP_RE.search(stem)
    t = TS_RE.search(stem)
    if m and t:
        return f'{m.group(1)}@{t.group(1)}'
    if m:
        return f'{m.group(1)}@unknown'
    return f'stem:{stem}'


def comma_period(stem: str) -> str:
    t = TS_RE.search(stem)
    if not t:
        return 'unknown'
    return 'night' if int(t.group(2)) in NIGHT else 'day'


def bdd_group(stem: str) -> str:
    """Coarse scene prefix for a BDD stem (<uuid-prefix>-<uuid-suffix>).

    BDD filenames are random video-frame ids, not scene ids; taking the first
    hex triplet is a deliberately coarse, declared heuristic -- it is a
    stratification key, NOT a claim of scene independence.
    """
    return stem.split('-')[0][:3] if '-' in stem else stem[:3]


def grouped_split(items, *, group_fn, stratum_fn, val_frac: float,
                  seed: int, min_val_per_stratum: int = 1
                  ) -> tuple[list, list]:
    """Split items so no group straddles the boundary, stratified by stratum.

    `items` is any sequence of identifiers (stems). Returns (train, val) as
    lists of the original items, both sorted by identifier for reproducibility.

    Strata are assigned **per group**, not per item. A clip that crosses the
    day/night boundary (its timestamp spans the 18:00 cutoff) would otherwise
    appear in two strata at once, and a stratum-level split could then put the
    same clip on both sides -- which is exactly the leak this function exists
    to prevent. The group's stratum is its modal item stratum, ties broken by
    the lexicographically smallest so the choice stays deterministic.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError('val_frac must be in (0, 1)')
    group_items: dict[str, list] = defaultdict(list)
    for it in items:
        group_items[str(group_fn(it))].append(it)

    group_stratum: dict[str, str] = {}
    for g, members in group_items.items():
        counts = defaultdict(int)
        for it in members:
            counts[str(stratum_fn(it))] += 1
        group_stratum[g] = min(counts, key=lambda s: (-counts[s], s))

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for g, stratum in group_stratum.items():
        by_stratum[stratum].append(g)

    train, val = [], []
    for stratum in sorted(by_stratum):
        order = sorted(by_stratum[stratum],
                       key=lambda g: _digest(str(seed), stratum, g))
        n_groups = len(order)
        if n_groups <= 1:
            # Cannot split a single group without straddling it: keep it in
            # train and report the stratum as validation-empty upstream.
            for g in order:
                train.extend(group_items[g])
            continue
        target = max(min_val_per_stratum, int(round(n_groups * val_frac)))
        target = min(target, n_groups - 1)     # never empty the training side
        for i, g in enumerate(order):
            (val if i < target else train).extend(group_items[g])
    return sorted(train), sorted(val)


def comma_split(stems, *, val_frac: float, seed: int):
    return grouped_split(stems, group_fn=comma_group, stratum_fn=comma_period,
                         val_frac=val_frac, seed=seed)


def bdd_split(stems, *, val_frac: float, seed: int):
    return grouped_split(stems, group_fn=bdd_group,
                         stratum_fn=lambda s: 'all', val_frac=val_frac, seed=seed)


def collapse_guard(metrics: dict, *, empty_rate: float, empty_rate_cap: float,
                   line_iou_floor: float) -> float:
    """Selection score that refuses to reward an all-empty predictor.

    The historical score (0.48*line_iou + 0.14*prec + 0.22*road_iou +
    0.16*sub_macro) is maximised by a model that predicts almost nothing: an
    empty line mask has no false positives, so precision is 1.0 and line_iou is
    only mildly penalised. Measured failure mode: a checkpoint that emits zero
    line pixels scores 0.14 on precision alone while being useless.

    The guard multiplies the score by a geometric-mean factor over the
    quantities that must all be non-trivial, and zeroes it outright when the
    empty-frame rate exceeds the cap or line IoU falls under the floor. The
    multiplier is in (0, 1] and only ever *lowers* the score.
    """
    base = (0.48 * metrics['line_iou']
            + 0.14 * metrics['line_precision']
            + 0.22 * metrics['road_iou']
            + 0.16 * metrics['subclass_macro_iou'])
    if empty_rate > empty_rate_cap or metrics['line_iou'] < line_iou_floor:
        return 0.0
    # geometric mean of "how much of each useful thing did we get"
    parts = [
        max(0.0, min(1.0, metrics['line_iou'])),
        max(0.0, min(1.0, metrics['road_iou'])),
        max(0.0, min(1.0, metrics['line_precision'])),
        max(0.0, 1.0 - empty_rate),
    ]
    n = len(parts)
    geo = 1.0
    for p in parts:
        geo *= p
    geo **= 1.0 / n
    return base * geo
