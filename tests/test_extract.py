import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.extract_map import label_map, masks_from_labels, PALETTE, ROI

def _img():
    h, w = 80, 120
    img = np.full((h, w, 3), 230, dtype=np.uint8)  # paper background
    img[10:30, 10:40] = PALETTE['dorm']
    img[10:30, 50:80] = PALETTE['teach']
    img[40:60, 10:40] = PALETTE['public']
    img[40:60, 50:80] = PALETTE['water']
    img[40:70, 90:110] = (250, 250, 250)  # not in palette -> other
    return img

def test_label_map_assigns_nearest_palette():
    rgb = _img()
    lab = label_map(rgb, roi=(0, 0, 120, 80))
    assert lab[20, 20] == 1 and lab[20, 60] == 2
    assert lab[50, 20] == 3 and lab[50, 60] == 4
    assert lab[55, 100] == 0

def test_masks_from_labels_shapes():
    rgb = _img()
    m = masks_from_labels(label_map(rgb, roi=(0, 0, 120, 80)))
    assert set(m) == {'dorm','teach','public','water','lawn','tree','road','path','boundary'}
    assert m['dorm'][10:30, 10:40].all() and m['dorm'].sum() == 600
    assert m['teach'].dtype == np.bool_

import cv2 as _cv
from scripts.extract_map import mask_to_polys, px_to_m, blank_annotations

def test_mask_to_polys_rectangle():
    m = np.zeros((100, 120), np.uint8); m[20:60, 30:90] = 1
    polys = mask_to_polys(m, min_area=100, eps=1.0)
    assert len(polys) == 1
    assert abs(_cv.contourArea(polys[0].astype(np.float32)) - 2400) < 120

def test_mask_to_polys_filters_small():
    m = np.zeros((100, 120), np.uint8); m[20:24, 30:34] = 1  # 16 px²
    assert mask_to_polys(m, min_area=100, eps=1.0) == []

def test_px_to_m_flips_y_and_scales():
    pts = np.array([[10.0, 20.0]])
    out = px_to_m(pts, origin_px=(10.0, 20.0), px_per_m=2.0)
    assert np.allclose(out, [[0.0, 0.0]])
    out2 = px_to_m(np.array([[30.0, 0.0]]), origin_px=(10.0, 20.0), px_per_m=2.0)
    assert np.allclose(out2, [[10.0, 10.0]])

def test_blank_annotations_zeroes_rects():
    lab = np.ones((120, 100), dtype=np.int16)  # ROI-relative 100x120
    out = blank_annotations(lab, roi=(0, 0, 100, 120),
                            rects=[(10, 10, 30, 40), (80, 100, 200, 200)])
    assert out[10:40, 10:30].sum() == 0
    assert out[0, 0] == 1 and out[60, 50] == 1
    # clamped: rect extending past ROI is clipped, not an error
    assert out[100:120, 80:100].sum() == 0

from scripts.extract_map import calibrate_scale, extract_tracks

def test_calibrate_scale_in_range_and_origin_centroid():
    sq = np.array([[0,0],[100,0],[100,100],[0,100]], np.float64)
    s, o = calibrate_scale(sq)
    assert 4.0 <= s <= 8.0 and abs(o[0]-50) < 1e-6 and abs(o[1]-50) < 1e-6

def test_extract_tracks_finds_ring_with_hole():
    m = np.zeros((400, 600), bool)
    m[200:380, 40:260] = True   # 教学粉大块（无洞，39,600 px²）——不是跑道
    m[40:200, 280:580] = True   # 跑道外轮廓 48,000 px²
    m[70:170, 320:540] = False  # 中心洞 22,000 px²（草地将被填入）→ 洞/外 = 0.46
    masks = {k: np.zeros_like(m) for k in ('dorm','teach','public','water','lawn','tree','road','path','boundary')}
    masks['teach'] = m; masks['lawn'][70:170, 320:540] = True
    tracks = extract_tracks(masks, 1.0, (0, 0))
    assert len(tracks) == 1 and tracks[0]['center'][0] > 0
