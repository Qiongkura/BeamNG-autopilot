"""Orientation sensitivity does not change the horizontal main endpoint."""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys

import cv2
import numpy as np
import pytest

from beamng_autopilot.experiments.labels import roadside_pairs
from scripts.t16_lane_study.curb_audit import compare, counts, scan, sizes
from scripts.t16_lane_study.export import PACKAGE
from scripts.t16_lane_study.public_sample import checksum, select_rlmd


@pytest.mark.parametrize("radius", range(1, 9))
def test_dual_curb_widths_exactly_match_disjoint_windows(radius):
    r = radius
    for w in range(1, 8*r+2):
        road = np.ones((1, w+2), bool)
        road[:, (0, -1)] = False
        base, expanded = scan(road, ~road, road, r)
        # Generate both sets of pairs before any geometric exclusion.
        x = np.arange(r)
        near = np.r_[x, w-1-x]
        inside = np.r_[x+2*r, w-1-x-2*r]
        pixels = list(np.r_[near, inside])
        legal = min(pixels) >= 0 and max(pixels) < w and len(set(pixels)) == 4*r
        assert legal == (w == 4*r or w >= 6*r)
        assert len(base) == (2*r if w >= 6*r else 0)
        assert len(expanded) == (2*r if legal else 0)
        if legal:
            assert set(map(tuple, expanded)) == set(zip(near+1, inside+1))


def test_dual_curb_exact_width_has_to_pass_line_clearance_too():
    road = np.ones((1, 10), bool)
    road[:, (0, -1)] = False
    allowed = road.copy()
    allowed[0, 5] = False
    old, expanded = scan(road, ~road, allowed, 2)
    assert not old.size
    assert set(map(tuple, expanded)) == {(2, 6), (7, 3), (8, 4)}


def test_union_deduplicates_coordinates_and_half_weights_two_controls():
    road = np.ones((5, 5), bool)
    road[0, :] = road[:, 0] = False
    x = compare(road, ~road, road, 1)
    assert sizes(x) == dict(H=4, V=4, H4=4, V4=4, Honly=3, Vonly=3, BothH=1, BothV=1, U=7)
    assert x['BothH'].tolist() == [[6, 8]]
    assert x['BothV'].tolist() == [[6, 16]]
    mask = np.zeros_like(road)
    mask[1, 1] = mask[1, 3] = True
    hits = counts(x, mask)
    assert hits['H'].tolist() == [2, 2]
    assert hits['V'].tolist() == [4, 0]
    # Two unique positive near points, one half-positive interior match.
    assert hits['U'].tolist() == [4, 1]
    assert counts(x, ~mask)['U'].tolist() == [10, 13]


@pytest.mark.parametrize("r", [1, 2, 3, 5])
def test_random_axes_match_the_preexisting_estimator_in_original_coordinates(r):
    rng = np.random.default_rng(2847+r)
    a = rng.choice(4, size=(64, 151), p=(.84, .09, .01, .06))
    road, curb, paint = a == 0, a == 1, a == 2
    dist = cv2.distanceTransform((~paint).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    selections = compare(road, curb, dist > r, r)
    for name in ("H", "V"):
        ix = np.arange(a.size).reshape(a.shape)
        orient = lambda x: x.T if name == "V" else x
        n, f = roadside_pairs(orient(road), orient(curb), orient(paint), radius=r)
        positions = orient(ix).ravel()
        pairs = set(zip(positions[n], positions[f]))
        assert set(map(tuple, selections[name])) == pairs
        assert pairs <= set(map(tuple, selections[name+'4']))
        assert np.unique(selections[name+'4']).size == selections[name+'4'].size


def test_empty_and_invalid_masks_do_not_create_evidence():
    area = np.zeros((4, 7), bool)
    assert not any(sizes(compare(area, ~area, area, 1)).values())
    assert not any(sizes(compare(~area, area, ~area, 100000)).values())
    for bad in (0, -2, True, 1.2, None):
        with pytest.raises(ValueError):
            scan(area, area, area, bad)
    with pytest.raises(ValueError):
        scan(~area, ~area, area, 1)


def test_sample_membership_does_not_depend_on_archive_order():
    entries = [f'x/{kind}/{split}/{name}.{suffix}'
               for kind, suffix in [('images', 'jpg'), ('labels', 'png')]
               for split in ['train', 'val'] for name in ['day_1', *range(700)]]
    first = select_rlmd(entries)
    assert len(first) == len(set(first)) == 750
    assert select_rlmd(list(reversed(entries))) == first
    assert all(split+'/day_1' in first for split in ('train', 'val'))
    assert checksum(first) == hashlib.sha256(''.join(k+'\n' for k in first).encode()).hexdigest()
    with pytest.raises(ValueError):
        select_rlmd(entries[:-1])


def test_label_input_allows_only_fully_opaque_alpha():
    # Keep study_data's private archive paths and sys.path changes out of this process.
    code = """
import os,sys
from pathlib import Path
os.environ["T16_REPO"] = str(Path.cwd().parents[1])
from study_data import cv2, np, decode
bgr = np.array([[[1, 2, 3], [100, 194, 251]]], np.uint8)
bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
def mask(arr):
    ok, data = cv2.imencode('.png', arr)
    assert ok
    return decode(data.tobytes(), photo=False)
assert np.array_equal(mask(bgr), mask(bgra))
assert np.array_equal(mask(bgra), bgr[:,:,::-1])
for alpha in [0, 1, 127, 254]:
    bgra[0,1,3] = alpha
    try:
        mask(bgra)
    except ValueError as exc:
        assert 'non-opaque' in str(exc)
    else:
        raise AssertionError('unexpected alpha accepted')
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=PACKAGE, check=True)


def test_model_free_summary_and_replication(tmp_path):
    if importlib.util.find_spec("pandas") is None:
        pytest.skip("optional paper table dependency pandas")
    # Isolate thread settings and standalone script imports from the test runner.
    code = """
import numpy as np
import csv, hashlib, io
import analysis_core as ac
import verify_tables as independent
from analyse_axes import bounds
labels = np.array([0, 0, 0, 8])
assert np.isnan(ac.metrics(labels)['iou'])
assert ac.metrics(labels)['fp_neg'] == 0
assert ac.metrics(np.array([0, 2, 0, 6]))['iou'] == 0
x = np.array([[1,2,3],[8,4,5],[2,1,2]], float)
assert np.array_equal(ac.draws(x), independent.direct(x))
assert np.array_equal(ac.draws(x)[:, 0], ac.draws(x[:,0]))
q = np.repeat(ac.draws(x)[:,None,:], len(ac.ARMS), axis=1)
diffs = list(ac.results(q, 3))
assert len(diffs) == 8 and all(r['value']==r['low']==r['high']==0 for r in diffs[5:])
s = ac.intervals(np.ones(2+ac.BOOT), 1)
assert np.isnan(s['low']) and np.isnan(s['loo_min']) and s['draws']==10000
x = bounds([1, 9, 0], [2, 9, 3])
assert x['new_scenes'] == 1 and x['pixels'] == 8/14 and x['common'] == .5 and x['scene'] == 1
assert np.isnan(bounds([0],[1])['pixels'])
try:
    bounds([3],[2])
except ValueError:
    pass
else:
    raise AssertionError('shrinkage is not an expansion')
from pathlib import Path
import sys
ac.D=Path(sys.argv[1]);ac.A=ac.D/'audit'
ac.A.mkdir();root=ac.D/'counts/real';root.mkdir(parents=True)
(root/'0000.csv.gz').write_bytes(b'changed')
(ac.A/'counts_real.csv').write_text('part,sha,rows\\n0,invalid,0\\n',encoding='utf8')
try:
    ac.data('real')
except ValueError as exc:
    assert 'changed file' in str(exc)
else:
    raise AssertionError('changed input accepted')
"""
    subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)], cwd=PACKAGE, check=True)
