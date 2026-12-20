# -*- coding: utf-8 -*-
"""Fast gold-standard checks on the committed data/ + web/ artifacts (no Blender run)."""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return json.load(f)


def test_buildings_sane():
    bs = _load('data/buildings.json')
    assert 280 <= len(bs) <= 360, len(bs)
    ids = [b['id'] for b in bs]
    assert len(ids) == len(set(ids))
    for b in bs:
        assert len(b['poly']) >= 3
        assert b['cat'] in ('dorm', 'teach', 'public')
        assert b['area'] > 0


def test_sports_layers():
    courts = _load('data/courts.json')
    kinds = {}
    for c in courts['courts']:
        kinds[c['kind']] = kinds.get(c['kind'], 0) + 1
    assert len(courts['courts']) >= 50, len(courts['courts'])
    assert kinds.get('basketball', 0) >= 20
    assert kinds.get('tennis', 0) >= 8
    assert len(courts['pads']) >= 4
    assert kinds.get('small', 0) >= 30
    assert len(courts['strips']) == 1
    tracks = _load('data/tracks.json')
    assert len(tracks) == 4
    assert sum(1 for t in tracks if t.get('small')) == 2


def test_landmarks_and_web():
    lms = _load('data/landmarks.json')['landmarks']
    assert len(lms) >= 30, len(lms)
    kinds = {l['kind'] for l in lms}
    for k in ('pavilion', 'bagua_pool', 'ln_complex', 'lifesci_court', 'gate_main', 'north_gate'):
        assert k in kinds, k
    for l in lms:
        assert len(l['anchor_m']) == 2
    web = _load('web/landmarks.json')
    assert len(web['boundary_m']) >= 100
    web_ids = {l['id'] for l in web['landmarks']}
    for lid in ('xingting', 'bagua_pool', 'ln_complex', 'lifesci_1', 'museum'):
        assert lid in web_ids, lid
    # xingting anchor must be the circular-plaza centre measured on the map
    xt = [l for l in web['landmarks'] if l['id'] == 'xingting'][0]
    assert abs(xt['anchor_m'][0] - 38.2) < 0.5 and abs(xt['anchor_m'][1] - 108.5) < 0.5


def test_building_numbers():
    nos = _load('data/building_numbers.json')
    assert len(nos) >= 240, len(nos)
    for v in nos.values():
        assert re.fullmatch(r'\d{3}(/\d{3})*', v), v
    wb = _load('web/buildings.json')['buildings']
    assert len(wb) >= 230
    assert nos.get('355') == '492'      # 怀士堂
    assert nos.get('296') == '335'      # 图书馆
    assert nos.get('299') == '543'      # 博物馆 (551 物理学院单列)
    assert nos.get('243') == '269'      # 锡昌堂
    assert nos.get('330') == '259' and nos.get('327') == '259'   # 紫荆园
    assert any(e['no'] == '309' for e in wb)                    # 陈寅恪故居


def test_web_assets():
    html = open(os.path.join(ROOT, 'web', 'index.html'), encoding='utf-8').read()
    assert "import './viewer.js'" in html
    assert 'id="btnNos"' in html  # 楼栋编号开关按钮（默认开启）
    assert 'id="hint"' in html and 'viewport-fit=cover' in html  # 手机端：操作提示 + 安全区
    js = open(os.path.join(ROOT, 'web', 'viewer.js'), encoding='utf-8').read()
    assert 'updateBuildingNos' in js and 'camera.updateMatrixWorld(true)' in js
    assert 'nosOn' in js and 'btnNos.onclick' in js
    assert 'IS_COARSE' in js and 'pdir' in js  # 移动端渲染降载 + 竖屏取景


def test_outputs_budget_if_built():
    glb = os.path.join(ROOT, 'out', 'sysu-south-campus.glb')
    if os.path.exists(glb):
        assert os.path.getsize(glb) <= 25 * 1024 * 1024
    dist = os.path.join(ROOT, 'dist', '中山大学南校区3D沙盘.html')
    if os.path.exists(dist):
        assert os.path.getsize(dist) <= 30 * 1024 * 1024
