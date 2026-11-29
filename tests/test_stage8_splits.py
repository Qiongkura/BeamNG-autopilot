"""Tests for the Stage 8 group-aware split and collapse guard."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception.splits import (  # noqa: E402
    bdd_group,
    bdd_split,
    collapse_guard,
    comma_group,
    comma_period,
    comma_split,
    grouped_split,
)


def _stem(idx: int, clip: str, ts: str = '2021-02-14--14-05-48') -> str:
    return f'{idx:04d}_e_{clip}_{ts}_1_{idx}'


class TestCommaGrouping:
    def test_frames_of_one_clip_share_a_group(self):
        a = _stem(1, 'a1fc603d9a8ddfc4')
        b = _stem(2, 'a1fc603d9a8ddfc4')
        assert comma_group(a) == comma_group(b)

    def test_different_clips_do_not_share_a_group(self):
        assert comma_group(_stem(1, 'a1fc603d9a8ddfc4')) != comma_group(
            _stem(2, '5352b3c0dcecc48d'))

    def test_unparseable_stem_falls_back_to_itself(self):
        """A stem with no clip hash must not be merged with another stem.

        Merging them would invent an independence claim the filename never made.
        """
        assert comma_group('plain_stem_a') != comma_group('plain_stem_b')
        assert comma_group('plain_stem_a') == 'stem:plain_stem_a'

    def test_night_boundaries_match_the_frozen_sampler(self):
        # The frozen Stage 6 sampler used 18-23 and 0-6 as night.
        assert comma_period(_stem(1, 'x' * 16, '2021-02-14--18-00-00')) == 'night'
        assert comma_period(_stem(1, 'x' * 16, '2021-02-14--23-59-59')) == 'night'
        assert comma_period(_stem(1, 'x' * 16, '2021-02-14--00-00-01')) == 'night'
        assert comma_period(_stem(1, 'x' * 16, '2021-02-14--06-59-59')) == 'night'
        assert comma_period(_stem(1, 'x' * 16, '2021-02-14--07-00-00')) == 'day'
        assert comma_period(_stem(1, 'x' * 16, '2021-02-14--17-59-59')) == 'day'


class TestGroupedSplit:
    def test_no_group_straddles_the_boundary(self):
        items = [f'{g}-{i}' for g in range(20) for i in range(3)]
        tr, va = grouped_split(
            items, group_fn=lambda s: s.split('-')[0],
            stratum_fn=lambda s: 'all', val_frac=0.25, seed=42)
        assert not (set(tr) & set(va))
        assert len(tr) + len(va) == len(items)
        trg = {s.split('-')[0] for s in tr}
        vag = {s.split('-')[0] for s in va}
        assert not (trg & vag), 'a group leaked across the split'

    def test_split_is_deterministic_and_order_independent(self):
        items = [f'{g}-{i}' for g in range(30) for i in range(2)]
        a = grouped_split(items, group_fn=lambda s: s.split('-')[0],
                          stratum_fn=lambda s: 'all', val_frac=0.2, seed=7)
        shuffled = list(items)
        np.random.default_rng(0).shuffle(shuffled)
        b = grouped_split(shuffled, group_fn=lambda s: s.split('-')[0],
                          stratum_fn=lambda s: 'all', val_frac=0.2, seed=7)
        assert a == b, 'split depends on input order'

    def test_single_group_stratum_stays_in_train(self):
        """With one group there is no way to validate without straddling it."""
        tr, va = grouped_split(['a-1', 'a-2'], group_fn=lambda s: 'a',
                               stratum_fn=lambda s: 'all', val_frac=0.3, seed=1)
        assert va == [] and sorted(tr) == ['a-1', 'a-2']

    def test_never_empties_the_training_side(self):
        items = [f'{g}-{i}' for g in range(3) for i in range(1)]
        tr, va = grouped_split(items, group_fn=lambda s: s.split('-')[0],
                               stratum_fn=lambda s: 'all', val_frac=0.9, seed=1)
        assert len(tr) >= 1

    def test_strata_are_both_represented_when_possible(self):
        items = ([_stem(i, f'{i:016x}', '2021-02-14--14-00-00') for i in range(10)]
                 + [_stem(100 + i, f'{i:016x}', '2021-02-14--22-00-00')
                    for i in range(10)])
        tr, va = comma_split(items, val_frac=0.3, seed=42)
        assert any(comma_period(s) == 'day' for s in va)
        assert any(comma_period(s) == 'night' for s in va)

    def test_real_pool_has_no_group_leak(self):
        """No clip group may straddle the split on the actual Stage 8 pool."""
        from road_perception.datasets import Comma10KDataset
        root = ROOT / 'data/real_datasets/stage8_realfull/comma10k'
        if not (root / 'images' / 'train').is_dir():
            pytest.skip('Stage 8 comma pool not materialised on this machine')
        ds = Comma10KDataset(root, 'train', out_h=64, out_w=64)
        stems = [s for s, _i, _l in ds.samples]
        tr, va = comma_split(stems, val_frac=0.12, seed=42)
        assert not ({comma_group(s) for s in tr} & {comma_group(s) for s in va})
        assert not (set(tr) & set(va))

    def test_bdd_split_keeps_prefixes_together(self):
        items = [f'{i:03x}-0000{i:04x}' for i in range(60)]
        tr, va = bdd_split(items, val_frac=0.2, seed=42)
        assert not (set(tr) & set(va))
        assert not ({bdd_group(s) for s in tr} & {bdd_group(s) for s in va})

    def test_day_night_crossing_clip_never_straddles(self):
        """A clip whose frames span the 18:00 cutoff must stay on one side.

        Regression: assigning strata per *item* let such a clip appear in both
        strata, and the per-stratum split then placed the same clip in train and
        validation (measured: 6 clip groups leaked on the real 2400-frame pool).
        """
        clip = 'a1fc603d9a8ddfc4'
        items = ([_stem(i, clip, '2021-02-14--17-58-00') for i in range(3)]
                 + [_stem(10 + i, clip, '2021-02-14--18-02-00') for i in range(3)]
                 + [_stem(100 + i, f'{i:016x}', '2021-02-14--12-00-00')
                    for i in range(40)])
        tr, va = comma_split(items, val_frac=0.4, seed=42)
        tr_g = {comma_group(s) for s in tr}
        va_g = {comma_group(s) for s in va}
        assert not (tr_g & va_g), 'a day/night-crossing clip leaked across'


class TestCollapseGuard:
    def _good(self) -> dict:
        return {'line_iou': 0.45, 'line_precision': 0.70,
                'road_iou': 0.85, 'subclass_macro_iou': 0.40}

    def test_healthy_model_scores_below_plain_base(self):
        m = self._good()
        base = (0.48 * m['line_iou'] + 0.14 * m['line_precision']
                + 0.22 * m['road_iou'] + 0.16 * m['subclass_macro_iou'])
        got = collapse_guard(m, empty_rate=0.05, empty_rate_cap=0.30,
                             line_iou_floor=0.02)
        assert 0.0 < got < base, 'guard must only ever lower the score'

    def test_empty_predictor_is_penalised_not_rewarded(self):
        """The historical failure: precision 1.0 with zero line pixels."""
        empty = {'line_iou': 0.0, 'line_precision': 1.0,
                 'road_iou': 0.85, 'subclass_macro_iou': 0.0}
        base = (0.48 * 0.0 + 0.14 * 1.0 + 0.22 * 0.85 + 0.16 * 0.0)
        got = collapse_guard(empty, empty_rate=0.0, empty_rate_cap=0.30,
                             line_iou_floor=0.0)
        assert got < base, 'guard must break the all-empty optimum'

    def test_empty_rate_cap_zeroes_the_score(self):
        assert collapse_guard(self._good(), empty_rate=0.31,
                              empty_rate_cap=0.30,
                              line_iou_floor=0.02) == 0.0

    def test_line_iou_floor_zeroes_the_score(self):
        m = self._good()
        m['line_iou'] = 0.01
        assert collapse_guard(m, empty_rate=0.0, empty_rate_cap=0.30,
                              line_iou_floor=0.02) == 0.0

    def test_monotone_in_empty_rate(self):
        m = self._good()
        scores = [collapse_guard(m, empty_rate=e, empty_rate_cap=0.9,
                                 line_iou_floor=0.0)
                  for e in (0.0, 0.1, 0.2, 0.4, 0.8)]
        assert scores == sorted(scores, reverse=True)
