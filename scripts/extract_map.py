"""中山大学南校园平面图 -> 矢量数据提取。
用法: python scripts/extract_map.py [--stage classify|buildings|landmarks-check|all]
"""
import argparse, json, math, os
import cv2, numpy as np
from shapely.geometry import Polygon as _ShpPoly, Point as _ShpPoint
from shapely.ops import unary_union
from shapely.prepared import prep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_FLAT = os.path.join(ROOT, 'src_map', '广州校区南校园平面地图.jpeg')
DATA_DIR = os.path.join(ROOT, 'data')
ROI = (3900, 650, 11060, 7500)  # x0,y0,x1,y1

# 全图坐标系下的图例框与指北针/比例尺框（会污染分类与建筑提取，先抹掉）
ANNOT_RECTS = [
    (6000, 6700, 7950, 7600),   # 图例框（宿舍公寓/教学科研办公/公共配套设施 色块）
    (8950, 6300, 11060, 7250),  # 指北针 + 比例尺
]

def blank_annotations(lab, roi=ROI, rects=None):
    """把图例和指北针区域置为 0（other）。rects 为全图坐标，转为 ROI 相对并裁剪。"""
    if rects is None:
        rects = ANNOT_RECTS
    x0, y0, x1, y1 = roi
    h, w = lab.shape
    for rx0, ry0, rx1, ry1 in rects:
        ax0, ay0 = max(rx0 - x0, 0), max(ry0 - y0, 0)
        ax1, ay1 = min(rx1 - x0, w), min(ry1 - y0, h)
        if ax1 > ax0 and ay1 > ay0:
            lab[ay0:ay1, ax0:ax1] = 0
    return lab

PALETTE = {
    'dorm':     (213, 205, 110),
    'teach':    (209, 143, 137),
    'public':   (210, 169, 190),
    'water':    (122, 151, 181),
    'lawn':     (141, 176, 87),
    'tree':     (109, 120, 72),
    'tree2':    (80, 83, 49),
    'road':     (163, 160, 158),
    'path':     (200, 190, 189),
    'boundary': (188, 59, 51),
    'paper':    (224, 224, 217),
    'paper2':   (217, 216, 206),
}
LABELS = ['other','dorm','teach','public','water','lawn','tree','road','path','boundary']
KEY2LABEL = {'dorm':1,'teach':2,'public':3,'water':4,'lawn':5,'tree':6,'tree2':6,
             'road':7,'path':8,'boundary':9,'paper':0,'paper2':0}
LABEL_COLORS = {0:(224,224,217),1:(213,205,110),2:(209,143,137),3:(210,169,190),
                4:(122,151,181),5:(141,176,87),6:(70,90,50),7:(163,160,158),
                8:(200,190,189),9:(188,59,51)}

def load_rgb(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()

def save_png(path, rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imencode('.png', rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tofile(path)

def label_map(rgb, roi=ROI, max_dist=55.0):
    x0, y0, x1, y1 = roi
    crop = rgb[y0:y1, x0:x1].astype(np.int16)
    names = list(PALETTE)
    pal = np.array([PALETTE[n] for n in names], dtype=np.int16)  # K×3
    h, w, _ = crop.shape
    best_d = np.full((h, w), 1e9, dtype=np.float32)
    out = np.zeros((h, w), dtype=np.int16)
    for k, c in enumerate(pal):
        d = np.abs(crop - c).sum(axis=2).astype(np.float32)  # L1 色距
        sel = d < best_d
        best_d[sel] = d[sel]
        out[sel] = KEY2LABEL[names[k]]
    out[best_d > max_dist] = 0
    return out

MASK_KEYS = {'dorm':1,'teach':2,'public':3,'water':4,'lawn':5,'tree':6,'road':7,'path':8,'boundary':9}

def masks_from_labels(lab):
    return {k: (lab == v) for k, v in MASK_KEYS.items()}

def mask_to_polys(mask_u8, min_area=1200, eps=2.5):
    k3 = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float32)
        if len(ap) >= 3:
            out.append(ap)
    return out

def px_to_m(pts, origin_px, px_per_m):
    p = np.asarray(pts, dtype=np.float64)
    return np.stack([(p[:, 0] - origin_px[0]) / px_per_m,
                     -(p[:, 1] - origin_px[1]) / px_per_m], axis=1)

def poly_metrics(poly_m):
    """poly_m: Nx2 ndarray (meters). Returns dict with cx,cy,area,obb,rect"""
    shp = _ShpPoly(poly_m)
    if not shp.is_valid:
        shp = shp.buffer(0)
    area = float(shp.area)
    (cx, cy) = shp.centroid.x, shp.centroid.y
    (rcx, rcy), (w, h), ang = cv2.minAreaRect(poly_m.astype(np.float32))
    if w < h:
        w, h, ang = h, w, ang + 90.0
    rect_area = max(w * h, 1e-6)
    return {'cx': cx, 'cy': cy, 'area': area,
            'obb': {'c': [float(rcx), float(rcy)], 'size': [float(w), float(h)], 'angle': float(ang % 180)},
            'rect': float(min(area / rect_area, 1.0))}

def extract_buildings(masks, px_per_m, origin_px, min_area_px=1200, roi=ROI):
    res = []
    bid = 0
    off = np.array([roi[0], roi[1]], dtype=np.float32)
    for cat in ('dorm', 'teach', 'public'):
        m = masks[cat].astype(np.uint8)
        for c in mask_to_polys(m * 255, min_area=min_area_px, eps=2.5):
            pm = px_to_m(c + off, origin_px, px_per_m)
            try:
                mt = poly_metrics(pm)
            except Exception:
                continue
            if mt['area'] < 30.0:
                continue
            res.append({'id': bid, 'cat': cat, 'poly': [[round(float(x), 2), round(float(y), 2)] for x, y in pm],
                        **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in mt.items() if k != 'obb'},
                        'obb': {'c': [round(mt['obb']['c'][0], 2), round(mt['obb']['c'][1], 2)],
                                'size': [round(mt['obb']['size'][0], 2), round(mt['obb']['size'][1], 2)],
                                'angle': round(mt['obb']['angle'], 2)}})
            bid += 1
    return res

PX_PER_M = 5.8  # 初始估计，Task 4 校准
BLD_COLORS = {'dorm': (255, 220, 80), 'teach': (220, 60, 50), 'public': (180, 120, 220)}

# ---------------------------------------------------------------- Sports (R2)
# 球场地面在平面图上是一种淡黄绿色 (~185,195,115)，与宿舍色 (213,205,110) 很近，
# 原调色板把它归成 dorm 并挤出成"宿舍楼"。这里用独立颜色掩膜单独提取球场；
# 不动主调色板，保证既有 building id 不漂移（landmarks.json 按 id 引用建筑）。
COURT_RGB = (185, 195, 115)
COURT_MASK_MAX = 30          # L1 色距阈值

# 看台/操场两侧的小球场群所在的教学科研色块（红场地）与小型足球场：
# 这些在 buildings.json 里曾被当成 teach/dorm 建筑，改建成球场垫层。
COURT_PADS = [
    {'bldg_id': 265, 'kind': 'tennis_pad'},     # 英东体育馆东侧 网球场红场地
    {'bldg_id': 284, 'kind': 'tennis_pad'},     # 游泳池南侧 网球场红场地
    {'bldg_id': 286, 'kind': 'tennis_pad'},     # 游泳池南侧偏西 网球场红场地
    {'bldg_id': 160, 'kind': 'football_small'},  # 游泳池东南 小型足球场
    {'bldg_id': 56,  'kind': 'sports_pad'},      # R28: 西区大球场东侧 篮球场场地 (误按宿舍色提取为建筑)
]

# 小型学校田径场：低于 extract_tracks 的尺度阈值，按窗口定点提取 (cx,cy,hw,hh in m)
SMALL_TRACK_SPECS = [
    {'id': 'fuxiao_track',  'name': '附小田径场', 'cx': -777.0, 'cy': -281.0, 'hw': 36.0, 'hh': 44.0},
    {'id': 'fuzhong_track', 'name': '附中田径场', 'cx': -693.5, 'cy': -337.5, 'hw': 46.0, 'hh': 42.0},
]

# 附中田径场西侧的直跑道条带 (cx, cy, length, width, angle_deg metric)
SMALL_STRIPS = [
    {'id': 'fuzhong_straight', 'cx': -760.5, 'cy': -347.5, 'L': 58.0, 'W': 4.4, 'angle': -13.5},
]

# 红场地垫层内部的球场布局（平面图上的网球场有白线/树影遮挡，色块常碎裂，
# 按图面读数用垫层局部坐标 (du, dv) 显式给出；axis 指球场长轴沿垫层的 u 还是 v）。
# du/dv 在垫层 obb 坐标系内（米）：u 沿垫层长轴角，v 垂直于它。
PAD_COURT_LAYOUTS = {
    286: [  # 游泳池西南 网球场红场地: 3 片网球场沿 u 一字排开，长轴沿 v
        {'kind': 'tennis', 'du': -16.65, 'dv': 0.0, 'L': 22.0, 'W': 9.8, 'axis': 'v'},
        {'kind': 'tennis', 'du': 0.0, 'dv': 0.0, 'L': 22.0, 'W': 9.8, 'axis': 'v'},
        {'kind': 'tennis', 'du': 16.65, 'dv': 0.0, 'L': 22.0, 'W': 9.8, 'axis': 'v'},
    ],
    284: [  # 游泳池南 网球场红场地: 3 片网球场沿 u 一字排开，长轴沿 v
        {'kind': 'tennis', 'du': -15.6, 'dv': 0.0, 'L': 22.0, 'W': 9.8, 'axis': 'v'},
        {'kind': 'tennis', 'du': 0.0, 'dv': 0.0, 'L': 22.0, 'W': 9.8, 'axis': 'v'},
        {'kind': 'tennis', 'du': 15.6, 'dv': 0.0, 'L': 22.0, 'W': 9.8, 'axis': 'v'},
    ],
    56: [  # R28: 西区篮球场场地 (37x26 m, 官方 2023 总平面图实测): 居中 1 片标准篮球场, 长轴沿场地长轴
        {'kind': 'basketball', 'du': 0.0, 'dv': 0.0, 'L': 28.0, 'W': 15.0, 'axis': 'u'},
    ],
    265: [  # 英东体育馆东 网球场红场地: 上排 2 片小球场 + 中下两排各 2 片网球场
        {'kind': 'small',  'du': 34.6, 'dv': 11.2, 'L': 16.5, 'W': 7.8, 'axis': 'v'},
        {'kind': 'small',  'du': 34.6, 'dv': -11.2, 'L': 16.5, 'W': 7.8, 'axis': 'v'},
        {'kind': 'tennis', 'du': 8.2,  'dv': 11.2, 'L': 22.0, 'W': 9.8, 'axis': 'u'},
        {'kind': 'tennis', 'du': 8.2,  'dv': -11.2, 'L': 22.0, 'W': 9.8, 'axis': 'u'},
        {'kind': 'tennis', 'du': -27.7, 'dv': 8.2, 'L': 22.0, 'W': 9.8, 'axis': 'u'},
        {'kind': 'tennis', 'du': -27.7, 'dv': -8.2, 'L': 22.0, 'W': 9.8, 'axis': 'u'},
    ],
}

# 误提取为建筑的非建筑色块（博物馆前庭的黄绿色园路，dorm 色被当成宿舍楼）
# 误提取为建筑的非建筑色块：平面图上黄色园路/广场（与宿舍同色）被挤成“宿舍楼”。
# 174 惺亭环道, 180 博物馆前庭园路, 89 怀士堂门前扇形广场, 164 惺亭南侧园路,
# 169 惺亭东侧扇形园路, 183 惺亭北侧环形园路, 220 岭南堂南侧园路,
# 98/99 怡乐路教师公寓圆形庭院路, 223 北门水池北岸月牙广场
NON_BUILDING_IDS = {56, 89, 98, 99, 164, 169, 174, 180, 183, 207, 214, 220, 223}   # 56 = 西区篮球场场地 (R28)   # 207 = 八卦形水池(岭南堂南), 214 = 岭南堂前黄色台阶/铺装条带

def court_mask(rgb, roi=ROI):
    """布尔掩膜：平面图上球场地面的淡黄绿色像素（全图坐标裁到 ROI）。"""
    x0, y0, x1, y1 = roi
    crop = rgb[y0:y1, x0:x1].astype(np.int16)
    dc = np.abs(crop - np.array(COURT_RGB, dtype=np.int16)).sum(axis=2)
    return dc < COURT_MASK_MAX

def extract_courts(rgb, tracks, px_per_m, origin_px, roi=ROI):
    """球场提取：场地面颜色连通域 → 去掉田径场内场条纹 → 按 OBB 尺寸分类。
    kind: basketball (≈26.5x13.5) / tennis (≈23x10) / small (≈16x8) / other。
    返回 [{id, kind, cx, cy, w, h, angle, area, poly}]（米制，y 向北）。"""
    x0, y0, x1, y1 = roi
    cm = court_mask(rgb, roi).astype(np.uint8) * 255
    k3 = np.ones((3, 3), np.uint8)
    cm = cv2.morphologyEx(cm, cv2.MORPH_OPEN, k3)
    # 7x7 close bridges the painted centre line / key lines that split one court
    # into two half-court fragments, without merging neighbouring courts (gaps ~4-5 m).
    cm = cv2.morphologyEx(cm, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fields = []
    for t in tracks:
        for key in ('field_poly', 'ring_poly'):
            if len(t.get(key, [])) >= 3:
                pp = _ShpPoly(t[key])
                if pp.is_valid:
                    fields.append(pp.buffer(-0.6))
    fields_u = unary_union(fields) if fields else None
    off = np.array([x0, y0], dtype=np.float64)
    cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        ap = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(np.float64) + off
        if len(ap) < 4:
            continue
        pm = px_to_m(ap, origin_px, px_per_m)
        try:
            mt = poly_metrics(pm)
        except Exception:
            continue
        if mt['area'] < 70.0:
            continue
        cx, cy = mt['cx'], mt['cy']
        if fields_u is not None and fields_u.covers(_ShpPoint(cx, cy)):
            continue
        w, h = mt['obb']['size']            # poly_metrics already ensures w >= h
        if 11.0 <= h <= 17.0 and 22.0 <= w <= 32.0:
            kind = 'basketball'
        elif 8.5 <= h <= 12.5 and 20.0 <= w <= 27.0:
            kind = 'tennis'
        elif 5.5 <= h <= 11.0 and 12.0 <= w <= 21.0:
            kind = 'small'
        else:
            kind = 'other'
        out.append({'kind': kind, 'cx': round(cx, 2), 'cy': round(cy, 2),
                    'w': round(w, 2), 'h': round(h, 2),
                    'angle': round(mt['obb']['angle'], 2),
                    'area': round(mt['area'], 1),
                    'poly': [[round(float(a), 2), round(float(b), 2)] for a, b in pm]})
    out.sort(key=lambda d: (-d['cy'], d['cx']))
    for i, d in enumerate(out):
        d['id'] = i
    return out

def extract_small_tracks(masks, px_per_m, origin_px, specs=None, roi=ROI):
    """小型学校田径场：在给定窗口内找 teach 色环（外轮廓 + 大孔），输出与
    extract_tracks 相同字段，另加 small=True / id / name。"""
    x0, y0 = int(roi[0]), int(roi[1])
    t = masks['teach'].astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    tc = cv2.morphologyEx(t, cv2.MORPH_CLOSE, k)
    out = []
    for sp in (specs or SMALL_TRACK_SPECS):
        cx_px = sp['cx'] * px_per_m + origin_px[0] - x0
        cy_px = origin_px[1] - sp['cy'] * px_per_m - y0
        hw, hh = sp['hw'] * px_per_m, sp['hh'] * px_per_m
        bx0 = max(0, int(round(cx_px - hw))); bx1 = min(tc.shape[1], int(round(cx_px + hw)))
        by0 = max(0, int(round(cy_px - hh))); by1 = min(tc.shape[0], int(round(cy_px + hh)))
        sub = tc[by0:by1, bx0:bx1]
        cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            print('WARNING: small track %s: no contour in window' % sp['id'])
            continue
        hier = hier[0]
        best = None
        for i, c in enumerate(cnts):
            if hier[i][3] != -1:
                continue
            outer_a = cv2.contourArea(c)
            j = hier[i][2]
            best_j, best_a = -1, 0.0
            while j != -1:
                a = cv2.contourArea(cnts[j])
                if a > best_a:
                    best_a, best_j = a, j
                j = hier[j][0]
            if best_j < 0 or best_a / max(outer_a, 1.0) < 0.35:
                continue
            if best is None or outer_a > best[0]:
                best = (outer_a, i, best_j)
        if best is None:
            print('WARNING: small track %s: no ring contour found' % sp['id'])
            continue
        _, i_out, i_hole = best
        off = np.array([x0 + bx0, y0 + by0], dtype=np.float64)
        ring = cv2.approxPolyDP(cnts[i_out], 3.0, True).reshape(-1, 2).astype(np.float64) + off
        field = cv2.approxPolyDP(cnts[i_hole], 3.0, True).reshape(-1, 2).astype(np.float64) + off
        ring_m = px_to_m(ring, origin_px, px_per_m)
        field_m = px_to_m(field, origin_px, px_per_m)
        M = cv2.moments(cnts[i_hole])
        cxpx = M['m10'] / M['m00'] + x0 + bx0
        cypx = M['m01'] / M['m00'] + y0 + by0
        cm_m = px_to_m(np.array([[cxpx, cypx]]), origin_px, px_per_m)[0]
        (_, _), (w, h), ang = cv2.minAreaRect(cnts[i_out])
        if w < h:
            w, h, ang = h, w, ang + 90.0
        out.append({'center': [round(float(cm_m[0]), 2), round(float(cm_m[1]), 2)],
                    'size': [round(float(w / px_per_m), 2), round(float(h / px_per_m), 2)],
                    'angle': round(float(ang % 180.0), 2),
                    'ring_poly': [[round(float(a), 2), round(float(b), 2)] for a, b in ring_m],
                    'field_poly': [[round(float(a), 2), round(float(b), 2)] for a, b in field_m],
                    'small': True, 'id': sp['id'], 'name': sp['name']})
    return out

# 平面图上画得很小（白线密集，场地面颜色被切碎）的羽毛球场群：按图面读数手工补充。
EXTRA_COURTS = [
    # 体育馆369东侧球场组 右上角的羽毛球场：4 列 x 2 行 + 下方 1 片
    *[{'kind': 'small', 'cx': x, 'cy': y, 'w': 12.4, 'h': 5.8, 'angle': 84.5}
      for y in (426.5, 409.3) for x in (512.9, 520.9, 528.8, 536.7)],
    {'kind': 'small', 'cx': 526.0, 'cy': 393.2, 'w': 12.4, 'h': 5.8, 'angle': 84.5},
    # 游泳池南侧 网球场西边的小球场群：2 列 x 3 行
    *[{'kind': 'small', 'cx': x, 'cy': y, 'w': 9.2, 'h': 6.0, 'angle': 0.5}
      for y in (40.6, 31.9, 23.1) for x in (430.5, 442.5)],
    # R28: 西区大球场东侧 羽毛球场群 (西区篮球/排球场片区, 官方 2023 总平面图实测):
    # 上排 3 + 中排 2 + 下排 5, 12.8x5.9 m, 长轴 ~101.6°
    {'kind': 'small', 'cx': -230.98, 'cy': -130.81, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -223.73, 'cy': -132.27, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -216.48, 'cy': -133.72, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -226.91, 'cy': -147.92, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -219.64, 'cy': -149.38, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -214.02, 'cy': -164.40, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -207.58, 'cy': -165.70, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -201.14, 'cy': -167.00, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -194.70, 'cy': -168.30, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
    {'kind': 'small', 'cx': -188.26, 'cy': -169.60, 'w': 12.8, 'h': 5.9, 'angle': 101.6},
]

def _rect_poly(cx, cy, w, h, angle_deg):
    a = math.radians(angle_deg)
    u = (math.cos(a), math.sin(a)); v = (-math.sin(a), math.cos(a))
    hl, hw = w / 2.0, h / 2.0
    return [[round(cx + su * hl * u[0] + sv * hw * v[0], 2),
             round(cy + su * hl * u[1] + sv * hw * v[1], 2)]
            for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

def _retag_courts(courts, pads):
    """垫层内的球场按 PAD_COURT_LAYOUTS 显式重建（色块易被白线/树影打碎），
    其余球场保持检测结果；小型足球场由垫层带线渲染，不单独保留碎块。"""
    from shapely.geometry import Point as _P
    kept = []
    for c in courts:
        pt = _P(c['cx'], c['cy'])
        in_pad = None
        for p in pads:
            try:
                pp = _ShpPoly(p['poly'])
                if not pp.is_valid:
                    pp = pp.buffer(0)
                if pp.buffer(0.4).covers(pt):
                    in_pad = p
                    break
            except Exception:
                continue
        if in_pad is not None:
            if in_pad.get('kind') == 'football_small':
                continue
            if in_pad.get('from_bldg') in PAD_COURT_LAYOUTS:
                continue  # replaced by curated layout below
        kept.append(c)
    for p in pads:
        layout = PAD_COURT_LAYOUTS.get(p.get('from_bldg'))
        if not layout:
            continue
        a = math.radians(p['angle'])
        u = (math.cos(a), math.sin(a)); v = (-math.sin(a), math.cos(a))
        for spec in layout:
            cx = p['cx'] + spec['du'] * u[0] + spec['dv'] * v[0]
            cy = p['cy'] + spec['du'] * u[1] + spec['dv'] * v[1]
            ang = p['angle'] if spec['axis'] == 'u' else p['angle'] + 90.0
            if spec['axis'] == 'u':
                w, h = spec['L'], spec['W']
            else:
                w, h = spec['L'], spec['W']
                # w (long axis) runs along v -> bearing p.angle + 90
            # polygon corners for QA / exclusion
            aa = math.radians(ang if spec['axis'] == 'u' else ang)
            uu = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
            vv = (-math.sin(math.radians(ang)), math.cos(math.radians(ang)))
            hl, hw = w / 2.0, h / 2.0
            poly = [[round(cx + su * hl * uu[0] + sv * hw * vv[0], 2),
                     round(cy + su * hl * uu[1] + sv * hw * vv[1], 2)]
                    for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            kept.append({'kind': spec['kind'], 'cx': round(cx, 2), 'cy': round(cy, 2),
                         'w': w, 'h': h, 'angle': round(ang % 180.0, 2),
                         'area': round(w * h, 1), 'poly': poly,
                         'from_pad': p.get('from_bldg')})
    for ex in EXTRA_COURTS:
        kept.append({'kind': ex['kind'], 'cx': ex['cx'], 'cy': ex['cy'],
                     'w': ex['w'], 'h': ex['h'], 'angle': ex['angle'],
                     'area': round(ex['w'] * ex['h'], 1),
                     'poly': _rect_poly(ex['cx'], ex['cy'], ex['w'], ex['h'], ex['angle'])})
    kept.sort(key=lambda d: (-d['cy'], d['cx']))
    for i, d in enumerate(kept):
        d['id'] = i
        d.pop('from_pad', None)
    return kept

def _sports_exclusion(blds, courts, tracks, pads_specs, strips, px_per_m, origin_px):
    """所有运动场地（球场/球场垫层/跑道/直道）的并集（shapely），用于把
    之前误提取成建筑的球场/跑道色块从 buildings.json 中剔除。"""
    geoms = []
    for c in courts:
        pp = _ShpPoly(c['poly'])
        if pp.is_valid:
            geoms.append(pp.buffer(0.8))
    for t in tracks:
        for key in ('ring_poly', 'field_poly'):
            if len(t.get(key, [])) >= 3:
                pp = _ShpPoly(t[key])
                if pp.is_valid:
                    geoms.append(pp.buffer(0.5))
    byid = {b['id']: b for b in blds}
    for p in pads_specs:
        b = byid.get(p['bldg_id'])
        if b is not None:
            pp = _ShpPoly(b['poly'])
            if pp.is_valid:
                geoms.append(pp.buffer(0.8))
    for sp in strips:
        u = (math.cos(math.radians(sp['angle'])), math.sin(math.radians(sp['angle'])))
        hl, hw = sp['L'] / 2.0, sp['W'] / 2.0
        corners = [(sp['cx'] + su * hl * u[0] - sv * hw * -u[1],
                    sp['cy'] + su * hl * u[1] - sv * hw * u[0])
                   for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        geoms.append(_ShpPoly(corners).buffer(0.5))
    return unary_union(geoms) if geoms else None

def _drop_sports_buildings(blds, excl, non_building_ids):
    """剔除：中心落在运动场地并集内的建筑；以及 NON_BUILDING_IDS（残留在库）。"""
    kept, dropped = [], []
    for b in blds:
        if b['id'] in non_building_ids:
            dropped.append(b['id'])
            continue
        if excl is not None:
            try:
                shp = _ShpPoly(b['poly'])
                if not shp.is_valid:
                    shp = shp.buffer(0)
                if excl.covers(_ShpPoint(b['cx'], b['cy'])) or \
                        shp.intersection(excl).area > 0.5 * max(shp.area, 1e-6):
                    dropped.append(b['id'])
                    continue
            except Exception:
                pass
        kept.append(b)
    return kept, dropped

def _write_qa_courts(rgb, courts, tracks, pads, strips, px_per_m, origin_px, name, box_m=None, width=1400):
    """QA 叠加图：在平面图上画球场框 (按 kind 着色) / 垫层 / 跑道，用于目检识别结果。
    box_m=(xmin,ymin,xmax,ymax) 时可只截局部。"""
    x0, y0, x1, y1 = ROI
    sx0, sy0, sx1, sy1 = x0, y0, x1, y1
    if box_m:
        sx0 = max(x0, int(box_m[0] * px_per_m + origin_px[0]))
        sx1 = min(x1, int(box_m[2] * px_per_m + origin_px[0]))
        sy0 = max(y0, int(origin_px[1] - box_m[3] * px_per_m))
        sy1 = min(y1, int(origin_px[1] - box_m[1] * px_per_m))
    crop = rgb[sy0:sy1, sx0:sx1].copy()

    def to_px(pts_m):
        return np.round(np.array([[p[0] * px_per_m + origin_px[0] - sx0,
                                   origin_px[1] - p[1] * px_per_m - sy0] for p in pts_m],
                                 dtype=np.float64)).astype(np.int32)

    colors = {'basketball': (30, 120, 255), 'tennis': (255, 0, 200),
              'small': (0, 200, 200), 'other': (0, 0, 0)}
    for t in tracks:
        if len(t.get('ring_poly', [])) >= 3:
            cv2.polylines(crop, [to_px(t['ring_poly'])], True, (160, 30, 160), 3)
    for p in pads:
        cv2.polylines(crop, [to_px(p['poly'])], True, (255, 80, 0), 3)
    for c in courts:
        cv2.polylines(crop, [to_px(c['poly'])], True, colors.get(c['kind'], (0, 0, 0)), 2)
        p = to_px([(c['cx'], c['cy'])])[0]
        cv2.putText(crop, '%s%d' % (c['kind'][0], c['id']), (int(p[0]) - 14, int(p[1]) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(crop, '%s%d' % (c['kind'][0], c['id']), (int(p[0]) - 14, int(p[1]) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    for sp in strips:
        a = math.radians(sp['angle'])
        u = (math.cos(a), math.sin(a)); v = (-math.sin(a), math.cos(a))
        hl, hw = sp['L'] / 2.0, sp['W'] / 2.0
        corners = [(sp['cx'] + su * hl * u[0] + sv * hw * v[0],
                    sp['cy'] + su * hl * u[1] + sv * hw * v[1])
                   for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv2.polylines(crop, [to_px(corners)], True, (255, 140, 0), 2)
    sw = max(1, min(width, crop.shape[1]))
    sh = int(round(crop.shape[0] * sw / crop.shape[1]))
    small = cv2.resize(crop[:, :, ::-1], (sw, sh), interpolation=cv2.INTER_AREA)
    cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
        os.path.join(DATA_DIR, name))

def _run_buildings(rgb, m, px_per_m=PX_PER_M, origin_px=None):
    """Extract buildings, write data/buildings.json + QA overlay (small jpg only)."""
    x0, y0, x1, y1 = ROI
    if origin_px is None:
        origin_px = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    blds = extract_buildings(m, px_per_m, origin_px)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, 'buildings.json'), 'w', encoding='utf-8') as f:
        json.dump(blds, f, ensure_ascii=False)
    crop = rgb[y0:y1, x0:x1].copy()
    for b in blds:
        pts = np.array([[x * px_per_m + origin_px[0] - x0, origin_px[1] - y * px_per_m - y0]
                        for x, y in b['poly']], dtype=np.float32)
        cv2.polylines(crop, [np.round(pts).astype(np.int32)], True, BLD_COLORS[b['cat']], 4)
    sw = 1600
    sh = int(round(crop.shape[0] * sw / crop.shape[1]))
    small = cv2.resize(crop[:, :, ::-1], (sw, sh), interpolation=cv2.INTER_AREA)
    cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
        os.path.join(DATA_DIR, 'qa_buildings_small.jpg'))
    cats = ('dorm', 'teach', 'public')
    cnt = {c: sum(1 for b in blds if b['cat'] == c) for c in cats}
    area = {c: round(sum(b['area'] for b in blds if b['cat'] == c), 1) for c in cats}
    print('buildings total:', len(blds), 'count:', cnt, 'area m2:', area,
          'total area m2:', round(sum(area.values()), 1))
    return blds

# ---------------------------------------------------------------- Task 4

# 沙盘地面贴图配色：标签 -> hex
# R15 道路分级: 7 road -> 沥青灰; 8 path -> 浅色步道石; 1(dorm 色)多为中轴线/园路黄色石材铺装 -> 暖石材色
GROUND_HEX = {0: '#EDE6D6', 8: '#D9D3C4', 7: '#8E8A83', 5: '#A8C686', 6: '#7FA65C',
              4: '#6FB7C4', 1: '#E8E0CC', 2: '#E8E0CC', 3: '#E8E0CC', 9: '#EDE6D6'}
GROUND_BASE = '#F4EFE4'

def _hex_rgb(h):
    h = h.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

def calibrate_scale(boundary_poly_px):
    """px_per_m = sqrt(poly_area_px / 1_239_000) clamped to [4,8]; origin = polygon centroid.
    Falls back to 5.8 px/m on failure."""
    try:
        pts = np.asarray(boundary_poly_px, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 3:
            raise ValueError('too few points')
        x, y = pts[:, 0], pts[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        cross = x * y2 - x2 * y
        a2 = float(cross.sum())
        area = abs(a2) / 2.0
        if area <= 0:
            raise ValueError('zero area')
        cx = float(((x + x2) * cross).sum() / (3.0 * a2))
        cy = float(((y + y2) * cross).sum() / (3.0 * a2))
        s = math.sqrt(area / 1_239_000.0)
        s = min(max(s, 4.0), 8.0)
        return s, (cx, cy)
    except Exception:
        try:
            pts = np.asarray(boundary_poly_px, dtype=np.float64).reshape(-1, 2)
            origin = ((float(pts[:, 0].mean()), float(pts[:, 1].mean())) if len(pts)
                      else ((ROI[0] + ROI[2]) / 2.0, (ROI[1] + ROI[3]) / 2.0))
        except Exception:
            origin = ((ROI[0] + ROI[2]) / 2.0, (ROI[1] + ROI[3]) / 2.0)
        return 5.8, origin

# 北门广场: 红线校界在提取时被建筑掩膜裁到了广场南侧 (北门牌坊/广场在界外悬空),
# 这里按官方图把 北门广场 + 北侧草坪 (到牌坊北沿 ~y757) 并入校界 (米制多边形, 与原边界重叠)
BOUNDARY_EXTRA_M = [(86.0, 618.0), (88.0, 757.0), (136.0, 756.0), (199.0, 752.0),
                    (212.0, 618.0)]

def extend_boundary_px(bnd_px, extra_m, origin_px, px_per_m):
    """把校界与给定米制补充多边形 union, 返回新的外轮廓 (像素坐标, Nx2)。"""
    ext_px = np.array([[x * px_per_m + origin_px[0], origin_px[1] - y * px_per_m]
                       for x, y in extra_m], dtype=np.float64)
    a = _ShpPoly(bnd_px); b = _ShpPoly(ext_px)
    if not a.is_valid: a = a.buffer(0)
    if not b.is_valid: b = b.buffer(0)
    u = unary_union([a, b])
    if u.geom_type == 'MultiPolygon':
        u = max(u.geoms, key=lambda g: g.area)
    return np.asarray(u.exterior.coords[:-1], dtype=np.float64)

def extract_boundary(masks, roi=ROI):
    """Campus boundary polygon from dorm|teach|public|water union.
    close(121) -> union of all CCs >= 8000 px (islands such as the 陆佑堂 block sit in bays of the
    main blob) -> dilate 61 -> largest CC -> fill -> erode 61 -> open 81 (cuts thin spurs along
    outer ring roads) -> largest CC -> approxPolyDP(30) -> shapely buffer(20)/buffer(-20) + simplify.
    Returns Nx2 float ndarray in FULL-image px, clockwise (screen, y down)."""
    x0, y0 = int(roi[0]), int(roi[1])
    def _ell(k):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    core = (masks['dorm'] | masks['teach'] | masks['public'] | masks['water']).astype(np.uint8) * 255
    cl = cv2.morphologyEx(core, cv2.MORPH_CLOSE, _ell(121))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(cl, 8)
    if n <= 1:
        raise ValueError('no campus component found')
    keep_ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 8000]
    keep = np.isin(lbl, keep_ids).astype(np.uint8) * 255
    d = cv2.dilate(keep, _ell(123))  # ~61 px reach: bridges the islands into the main blob
    n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(d, 8)
    d = (lbl2 == 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    fill = np.zeros(cl.shape, np.uint8)
    cv2.drawContours(fill, [c], -1, 255, -1)
    er = cv2.erode(fill, _ell(123))
    op = cv2.morphologyEx(er, cv2.MORPH_OPEN, _ell(81))
    n3, lbl3, st3, _ = cv2.connectedComponentsWithStats(op, 8)
    if n3 > 1:
        op = (lbl3 == 1 + int(np.argmax(st3[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
    cnts2, _ = cv2.findContours(op, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c2 = max(cnts2, key=cv2.contourArea)
    ap = cv2.approxPolyDP(c2, 30, True).reshape(-1, 2).astype(np.float64)
    if len(ap) > 60:
        shp = _ShpPoly(ap)
        if not shp.is_valid:
            shp = shp.buffer(0)
        shp = shp.buffer(20).buffer(-20)
        if shp.geom_type == 'MultiPolygon':
            shp = max(shp.geoms, key=lambda g: g.area)
        shp = shp.simplify(8.0)
        if shp.geom_type == 'MultiPolygon':
            shp = max(shp.geoms, key=lambda g: g.area)
        ap = np.asarray(shp.exterior.coords, dtype=np.float64)[:-1]
    ap = ap + np.array([x0, y0], dtype=np.float64)
    x, y = ap[:, 0], ap[:, 1]
    if float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) < 0:  # ensure clockwise (screen)
        ap = ap[::-1]
    return ap

def extract_tracks(masks, px_per_m, origin_px, roi=ROI):
    """Running tracks: teach components that are rings (big outer contour + big child hole).
    Thresholds are scale-aware so tiny/large building courtyards are rejected:
      outer >= max(45000, 5000 m^2 * px_per_m^2), hole >= max(12000, 2500 m^2 * px_per_m^2), hole/outer >= 0.4.
    Returns list of {center,size,angle,ring_poly,field_poly} in meters."""
    x0, y0 = int(roi[0]), int(roi[1])
    t = masks['teach'].astype(np.uint8) * 255
    # lane strips of the west track are fragmented -> close to merge them into a solid ring
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tc = cv2.morphologyEx(t, cv2.MORPH_CLOSE, k)
    min_outer = max(45000.0, 5000.0 * px_per_m * px_per_m)
    min_hole = max(12000.0, 2500.0 * px_per_m * px_per_m)
    cnts, hier = cv2.findContours(tc, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    tracks = []
    if hier is None:
        return tracks
    hier = hier[0]
    for i, c in enumerate(cnts):
        if hier[i][3] != -1:
            continue
        outer_a = cv2.contourArea(c)
        if outer_a < min_outer:
            continue
        j = hier[i][2]
        best_j, best_a = -1, 0.0
        while j != -1:
            a = cv2.contourArea(cnts[j])
            if a > best_a:
                best_a, best_j = a, j
            j = hier[j][0]
        if best_j < 0 or best_a < min_hole or best_a / outer_a < 0.4:
            continue
        hole_c = cnts[best_j]
        M = cv2.moments(hole_c)
        if M['m00'] <= 0:
            continue
        cx_px = M['m10'] / M['m00'] + x0
        cy_px = M['m01'] / M['m00'] + y0
        cm = px_to_m(np.array([[cx_px, cy_px]]), origin_px, px_per_m)[0]
        (_, _), (w, h), ang = cv2.minAreaRect(c)
        if w < h:
            w, h, ang = h, w, ang + 90.0
        ring = cv2.approxPolyDP(c, 4, True).reshape(-1, 2).astype(np.float64) + [x0, y0]
        field = cv2.approxPolyDP(hole_c, 4, True).reshape(-1, 2).astype(np.float64) + [x0, y0]
        ring_m = px_to_m(ring, origin_px, px_per_m)
        field_m = px_to_m(field, origin_px, px_per_m)
        tracks.append({
            'center': [round(float(cm[0]), 2), round(float(cm[1]), 2)],
            'size': [round(float(w / px_per_m), 2), round(float(h / px_per_m), 2)],
            'angle': round(float(ang % 180.0), 2),
            'ring_poly': [[round(float(a), 2), round(float(b), 2)] for a, b in ring_m],
            'field_poly': [[round(float(a), 2), round(float(b), 2)] for a, b in field_m],
            '_outer_px': float(outer_a), '_hole_px': float(best_a),
        })
    tracks.sort(key=lambda d: -d['_outer_px'])
    return tracks

def track_ring_mask(tracks, shape, px_per_m, origin_px, roi=ROI, dilate=2):
    """ROI-relative uint8 mask (255) of the track rings: fill ring_poly, dilate by `dilate` px."""
    x0, y0 = int(roi[0]), int(roi[1])
    out = np.zeros(shape, np.uint8)
    for t in tracks:
        pts = np.array([[p[0] * px_per_m + origin_px[0] - x0, origin_px[1] - p[1] * px_per_m - y0]
                        for p in t['ring_poly']], dtype=np.float32)
        cv2.drawContours(out, [np.round(pts).astype(np.int32)], -1, 255, -1)
    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        out = cv2.dilate(out, k)
    return out

def water_gradient_mask(rgb, water_mask, roi=ROI):
    """湖面在平面图上带深浅渐变 (深蓝 -> 浅蓝): 纯色阈值只认了深蓝部分, 湖面浅水区/文字周围
    会被判成 path/未分类 -> 3D 水体只覆盖一部分, 其余露出米白地面.
    这里把"明显偏蓝"的像素并入水体, 但只保留与既有 water 掩膜连通 (含 >=200 水体像素) 的
    连通域, 避免把校外的灰蓝屋顶吸进来 (边界提取仍用原始 water_mask, 不受影响)."""
    x0, y0, x1, y1 = roi
    crop = rgb[y0:y1, x0:x1].astype(np.int16)
    bl = ((crop[:, :, 2] - crop[:, :, 0] > 22) & (crop[:, :, 2] - crop[:, :, 1] > 8))
    cand = (water_mask | bl).astype(np.uint8)
    n, lbl = cv2.connectedComponents(cand, 8)
    if n <= 1:
        return water_mask
    counts = np.bincount(lbl.ravel(), weights=water_mask.ravel().astype(np.float64), minlength=n)
    keep = counts >= 200.0
    keep[0] = False
    return water_mask | (bl & keep[lbl])

def extract_water(masks, px_per_m, origin_px, roi=ROI, min_area_px=3000):
    x0, y0 = int(roi[0]), int(roi[1])
    off = np.array([x0, y0], dtype=np.float64)
    lakes = []
    for c in mask_to_polys(masks['water'].astype(np.uint8) * 255, min_area=min_area_px, eps=4.0):
        pm = px_to_m(c.astype(np.float64) + off, origin_px, px_per_m)
        try:
            mt = poly_metrics(pm)
        except Exception:
            continue
        if mt['area'] <= 0:
            continue
        lakes.append({'poly': [[round(float(a), 2), round(float(b), 2)] for a, b in pm],
                      'area': round(mt['area'], 1),
                      'cx': round(mt['cx'], 2), 'cy': round(mt['cy'], 2)})
    lakes.sort(key=lambda d: -d['area'])
    return lakes

def extract_green(masks, px_per_m, origin_px, roi=ROI, min_area_m2=200.0):
    x0, y0 = int(roi[0]), int(roi[1])
    off = np.array([x0, y0], dtype=np.float64)
    l = masks['lawn'].astype(np.uint8) * 255
    l = cv2.morphologyEx(l, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    l = cv2.morphologyEx(l, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    min_px = min_area_m2 * px_per_m * px_per_m
    cnts, _ = cv2.findContours(l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lawns = []
    for c in cnts:
        if cv2.contourArea(c) < min_px:
            continue
        ap = cv2.approxPolyDP(c, 4, True).reshape(-1, 2).astype(np.float64) + off
        if len(ap) < 3:
            continue
        pm = px_to_m(ap, origin_px, px_per_m)
        try:
            mt = poly_metrics(pm)
        except Exception:
            continue
        if mt['area'] < min_area_m2:
            continue
        lawns.append({'poly': [[round(float(a), 2), round(float(b), 2)] for a, b in pm],
                      'area': round(mt['area'], 1),
                      'cx': round(mt['cx'], 2), 'cy': round(mt['cy'], 2)})
    lawns.sort(key=lambda d: -d['area'])
    return lawns

def bake_ground_texture(lab, boundary_mask, out_px=2048, qa_width=1200):
    """Re-color the label map with diorama palette, mask outside campus to base color,
    median-blur 9, resize to out_px wide, save data/ground_texture.png + data/qa_ground.jpg.

    Each label mask is first opened with a 5x5 ellipse to strip the thin strokes of the
    original map labels (e.g. 怀士堂 ghost text) before recoloring."""
    h, w = lab.shape
    # Clean thin text strokes from every label mask before recoloring.
    clean = np.zeros((h, w), np.int16)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for lbl in sorted(GROUND_HEX):
        if lbl == 0:
            continue
        mm = (lab == lbl).astype(np.uint8)
        mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, k)
        clean[mm > 0] = lbl
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = _hex_rgb(GROUND_BASE)
    for lbl, hx in GROUND_HEX.items():
        rgb[clean == lbl] = _hex_rgb(hx)
    rgb[~boundary_mask] = _hex_rgb(GROUND_BASE)
    rgb = cv2.medianBlur(rgb, 9)
    # 细节微噪点: 打破大面纯色 (沥青/石材/草地/水面); 确定性种子保证可复现
    rng = np.random.default_rng(20261220)
    noise = rng.integers(-6, 7, size=(h, w, 1)).astype(np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    rgb = cv2.medianBlur(rgb, 3)
    out_h = int(round(out_px * h / w))
    tex = cv2.resize(rgb, (out_px, out_h), interpolation=cv2.INTER_AREA)
    save_png(os.path.join(DATA_DIR, 'ground_texture.png'), tex)
    qh = int(round(qa_width * out_h / out_px))
    qa = cv2.resize(tex, (qa_width, qh), interpolation=cv2.INTER_AREA)
    cv2.imencode('.jpg', qa[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
        os.path.join(DATA_DIR, 'qa_ground.jpg'))
    return tex

def _boundary_mask_roi(poly_px, shape, roi=ROI):
    x0, y0 = int(roi[0]), int(roi[1])
    msk = np.zeros(shape, np.uint8)
    pts = np.round(np.asarray(poly_px, dtype=np.float64) - [x0, y0]).astype(np.int32)
    cv2.drawContours(msk, [pts], -1, 255, -1)
    return msk > 0

def _write_qa_boundary(rgb, bnd_px, tracks, lakes, px_per_m, origin_px, width=1600):
    x0, y0, x1, y1 = ROI
    crop = rgb[y0:y1, x0:x1].copy()
    def to_roi(pts_m):
        return np.round(np.array([[p[0] * px_per_m + origin_px[0] - x0,
                                   origin_px[1] - p[1] * px_per_m - y0] for p in pts_m],
                                 dtype=np.float32)).astype(np.int32)
    cv2.polylines(crop, [np.round(np.asarray(bnd_px) - [x0, y0]).astype(np.int32)], True, (230, 30, 30), 10)
    for t in tracks:
        cv2.polylines(crop, [to_roi(t['ring_poly'])], True, (200, 40, 200), 8)
        cv2.polylines(crop, [to_roi(t['field_poly'])], True, (30, 160, 60), 6)
        c = to_roi([t['center']])[0]
        cv2.circle(crop, (int(c[0]), int(c[1])), 12, (255, 0, 0), -1)
    for lk in lakes:
        cv2.polylines(crop, [to_roi(lk['poly'])], True, (20, 140, 230), 6)
    sh = int(round(crop.shape[0] * width / crop.shape[1]))
    small = cv2.resize(crop[:, :, ::-1], (width, sh), interpolation=cv2.INTER_AREA)
    cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(
        os.path.join(DATA_DIR, 'qa_boundary.jpg'))

def _write_json(name, obj):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, name), 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)

def _run_full_pipeline(rgb, lab, m, stage_classify=False):
    x0, y0, x1, y1 = ROI
    if stage_classify:
        vis = np.zeros((*lab.shape, 3), dtype=np.uint8)
        for v, c in LABEL_COLORS.items():
            vis[lab == v] = c
        save_png(os.path.join(DATA_DIR, 'qa_classify.png'), vis)
        print('labeled px:', {k: int(v.sum()) for k, v in m.items()})

    # 1) boundary + scale calibration
    bnd_px = extract_boundary(m)
    s, origin = calibrate_scale(bnd_px)
    # 北门广场并入校界 (标定后再合并, 不影响 px_per_m)
    bnd_px = extend_boundary_px(bnd_px, BOUNDARY_EXTRA_M, origin, s)
    poly_m = px_to_m(bnd_px, origin, s)
    area_m2 = float(_ShpPoly(poly_m).area)
    print('boundary: verts=%d area_m2=%.1f' % (len(bnd_px), area_m2))
    print('calibrated px_per_m=%.4f origin_px=(%.2f, %.2f)' % (s, origin[0], origin[1]))

    # 2) tracks (before buildings; rings removed from teach mask)
    tracks = extract_tracks(m, s, origin)
    for t in tracks:
        print('  track center=(%.1f, %.1f) size=(%.1f x %.1f) m angle=%.1f outer_px=%.0f hole/outer=%.2f'
              % (t['center'][0], t['center'][1], t['size'][0], t['size'][1], t['angle'],
                 t['_outer_px'], t['_hole_px'] / t['_outer_px']))
    print('tracks:', len(tracks))
    if len(tracks) != 2:
        print('WARNING: expected 2 tracks, got', len(tracks))
    rmask = track_ring_mask(tracks, lab.shape, s, origin)
    removed = int((m['teach'] & (rmask > 0)).sum())
    m['teach'] = m['teach'] & (rmask == 0)
    print('track rings removed from teach mask: %d px' % removed)
    for t in tracks:
        t.pop('_outer_px', None); t.pop('_hole_px', None)

    # 2.5) sports: courts + small school tracks (independent court-colour mask,
    #      so the main palette / building ids stay exactly as before)
    small_tracks = extract_small_tracks(m, s, origin)
    for t in small_tracks:
        print('  small track %s center=(%.1f, %.1f) size=(%.1f x %.1f) m'
              % (t['id'], t['center'][0], t['center'][1], t['size'][0], t['size'][1]))
    courts = extract_courts(rgb, tracks, s, origin)
    court_kinds = {}
    for c in courts:
        court_kinds[c['kind']] = court_kinds.get(c['kind'], 0) + 1
    print('courts:', len(courts), court_kinds)
    tracks_all = tracks + small_tracks

    # 3) buildings in the calibrated frame
    blds = extract_buildings(m, s, origin)
    pads = []
    byid_b = {b['id']: b for b in blds}
    for pi, ps in enumerate(COURT_PADS):
        b = byid_b.get(ps['bldg_id'])
        if b is None:
            print('WARNING: court pad bldg_id %s not found' % ps['bldg_id'])
            continue
        pads.append({'id': '%s_%d' % (ps['kind'], pi), 'kind': ps['kind'],
                     'from_bldg': ps['bldg_id'],
                     'cx': b['cx'], 'cy': b['cy'],
                     'w': b['obb']['size'][0], 'h': b['obb']['size'][1],
                     'angle': b['obb']['angle'], 'poly': b['poly']})
    courts = _retag_courts(courts, pads)
    ck2 = {}
    for c in courts:
        ck2[c['kind']] = ck2.get(c['kind'], 0) + 1
    print('courts after pad retag:', len(courts), ck2)
    excl = _sports_exclusion(blds, courts, tracks_all, COURT_PADS, SMALL_STRIPS, s, origin)
    blds, dropped_sports = _drop_sports_buildings(blds, excl, NON_BUILDING_IDS)
    print('buildings dropped as sports / non-building: %d ids=%s'
          % (len(dropped_sports), sorted(dropped_sports)))
    _write_json('courts.json', {'courts': courts, 'pads': pads, 'strips': SMALL_STRIPS})
    _write_qa_courts(rgb, courts, tracks_all, pads, SMALL_STRIPS, s, origin,
                     'qa_courts_center.jpg', box_m=(-300, -200, 600, 300), width=1400)
    _write_qa_courts(rgb, courts, tracks_all, pads, SMALL_STRIPS, s, origin,
                     'qa_courts_all.jpg', width=1600)
    _write_qa_courts(rgb, courts, tracks_all, pads, SMALL_STRIPS, s, origin,
                     'qa_courts_fuzhong.jpg', box_m=(-830, -390, -640, -220), width=1200)
    # QA check: building centroids inside boundary
    outside = 0
    for b in blds:
        px = b['cx'] * s + origin[0]; py = origin[1] - b['cy'] * s
        if cv2.pointPolygonTest(np.asarray(bnd_px, dtype=np.float32), (float(px), float(py)), False) < 0:
            outside += 1
    os.makedirs(DATA_DIR, exist_ok=True)
    _write_json('buildings.json', blds)
    crop = rgb[y0:y1, x0:x1].copy()
    for b in blds:
        pts = np.array([[x * s + origin[0] - x0, origin[1] - y * s - y0] for x, y in b['poly']],
                       dtype=np.float32)
        cv2.polylines(crop, [np.round(pts).astype(np.int32)], True, BLD_COLORS[b['cat']], 4)
    sw = 1600
    sh = int(round(crop.shape[0] * sw / crop.shape[1]))
    cv2.imencode('.jpg', cv2.resize(crop[:, :, ::-1], (sw, sh), interpolation=cv2.INTER_AREA),
                 [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
        os.path.join(DATA_DIR, 'qa_buildings_small.jpg'))
    cats = ('dorm', 'teach', 'public')
    cnt = {c: sum(1 for b in blds if b['cat'] == c) for c in cats}
    area = {c: round(sum(b['area'] for b in blds if b['cat'] == c), 1) for c in cats}
    print('buildings total:', len(blds), 'count:', cnt, 'area m2:', area,
          'total area m2:', round(sum(area.values()), 1))
    print('building centroids outside boundary: %d/%d' % (outside, len(blds)))

    # 4) water / green — 先把湖面浅蓝渐变并入 water 掩膜 (边界此前已用原始掩膜算好)
    w_before = int(m['water'].sum())
    m['water'] = water_gradient_mask(rgb, m['water'])
    print('water gradient expand: +%d px (x%.2f)' % (int(m['water'].sum()) - w_before,
          m['water'].sum() / max(w_before, 1)))
    lakes = extract_water(m, s, origin)
    lawns = extract_green(m, s, origin)
    _write_json('water.json', {'lakes': lakes})
    _write_json('green.json', {'lawns': lawns})
    print('lakes:', len(lakes), 'areas m2:', [l['area'] for l in lakes])
    print('lawns:', len(lawns), 'total area m2:', round(sum(l['area'] for l in lawns), 1))

    # 4.5) trees (deterministic grid + 大草坪 avenue)
    landmarks = []
    try:
        landmarks = _load_json('landmarks.json').get('landmarks', [])
    except Exception:
        pass
    bnd_shp = _ShpPoly(poly_m)
    if not bnd_shp.is_valid:
        bnd_shp = bnd_shp.buffer(0)
    trees = place_trees(m, bnd_shp, blds, lakes, landmarks, s, origin,
                        tracks=tracks_all, courts=courts)
    _write_json('trees.json', {'trees': trees})

    # 5) ground texture
    bmask = _boundary_mask_roi(bnd_px, lab.shape)
    tex = bake_ground_texture(lab, bmask)
    print('ground_texture:', tex.shape[1], 'x', tex.shape[0])

    # 6) boundary / tracks / meta json
    _write_json('boundary.json', {
        'poly': [[round(float(a), 2), round(float(b), 2)] for a, b in poly_m],
        'poly_px': [[round(float(a), 1), round(float(b), 1)] for a, b in bnd_px],
        'area_m2': round(area_m2, 1)})
    _write_json('tracks.json', tracks_all)
    bx = [float(p[0]) for p in poly_m]; by = [float(p[1]) for p in poly_m]
    bounds_m = {'xmin': round(min(bx), 2), 'ymin': round(min(by), 2),
                'xmax': round(max(bx), 2), 'ymax': round(max(by), 2)}
    roi_bounds_m = {'xmin': round((x0 - origin[0]) / s, 2), 'ymin': round(-(y1 - origin[1]) / s, 2),
                    'xmax': round((x1 - origin[0]) / s, 2), 'ymax': round(-(y0 - origin[1]) / s, 2)}
    meta = {'px_per_m': round(float(s), 4),
            'origin_px': [round(float(origin[0]), 2), round(float(origin[1]), 2)],
            'roi': [int(x0), int(y0), int(x1), int(y1)],
            'size_m': [round(bounds_m['xmax'] - bounds_m['xmin'], 2),
                       round(bounds_m['ymax'] - bounds_m['ymin'], 2)],
            'bounds_m': bounds_m,
            'roi_bounds_m': roi_bounds_m}
    _write_json('meta.json', meta)
    print('meta:', meta)

    # 7) QA boundary overlay
    _write_qa_boundary(rgb, bnd_px, tracks_all, lakes, s, origin)

# ---------------------------------------------------------------- Task 5

BUILDING_KINDS = ('hall', 'clock', 'modern')


def _run_landmarks_check(rgb, landmarks, blds, meta, roi=ROI, width=1600):
    """QA overlay for data/landmarks.json on the flat-map ROI (full-res drawing, then 1600-wide jpg).
    Red dot at anchor_px, green long-axis line along ridge_deg (length = size L), green outline of the
    matched building polygon, cyan outline for a landmark poly_m (大草坪). CJK labels via PIL.
    Prints a warning for any building-kind landmark whose anchor is not inside a building polygon."""
    x0, y0, x1, y1 = roi
    s = float(meta['px_per_m']); ox, oy = meta['origin_px']

    def to_roi(pts_m):
        return np.round(np.array([[p[0] * s + ox - x0, oy - p[1] * s - y0] for p in pts_m],
                                 dtype=np.float32)).astype(np.int32)

    crop = rgb[y0:y1, x0:x1].copy()
    byid = {b['id']: b for b in blds}
    warns = []
    for lm in landmarks:
        ax, ay = lm['anchor_px']
        rax, ray = int(round(ax - x0)), int(round(ay - y0))
        b = byid.get(lm.get('bldg_id'))
        if b is not None:
            cv2.polylines(crop, [to_roi(b['poly'])], True, (255, 140, 0), 5)   # matched polygon (orange)
        if lm.get('poly_m'):
            cv2.polylines(crop, [to_roi(lm['poly_m'])], True, (0, 190, 190), 4)  # lawn polygon (cyan)
        if b is not None and lm.get('size'):
            th = math.radians(lm['ridge_deg']); L = lm['size'][0] * s
            dx, dy = math.cos(th) * L / 2.0, -math.sin(th) * L / 2.0
            cv2.line(crop, (int(round(rax - dx)), int(round(ray - dy))),
                     (int(round(rax + dx)), int(round(ray + dy))), (0, 205, 0), 6)  # ridge (green)
        if lm.get('kind') in BUILDING_KINDS:
            am = lm['anchor_m']
            inside = any(cv2.pointPolygonTest(np.asarray(bb['poly'], np.float32),
                                              (float(am[0]), float(am[1])), False) >= 0 for bb in blds)
            if not inside:
                warns.append(lm['id'])
                print('WARNING: landmark %s (%s) anchor_m=%s is not inside any building polygon'
                      % (lm['id'], lm['name_zh'], am))
        cv2.circle(crop, (rax, ray), 22, (255, 255, 255), -1)
        cv2.circle(crop, (rax, ray), 16, (225, 20, 30), -1)
        if b is None and lm.get('kind') in BUILDING_KINDS:
            cv2.circle(crop, (rax, ray), 28, (0, 90, 255), 5)  # no matched polygon -> ring marker
    sh = int(round(crop.shape[0] * width / crop.shape[1]))
    small = cv2.resize(crop, (width, sh), interpolation=cv2.INTER_AREA)
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = None
        for fp in (r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf'):
            try:
                font = ImageFont.truetype(fp, 15); break
            except Exception:
                pass
    except Exception:
        font = None
    if font is not None:
        img = Image.fromarray(small); dr = ImageDraw.Draw(img)
        sx, sy = width / float(x1 - x0), sh / float(y1 - y0)
        for lm in landmarks:
            tx = int(round((lm['anchor_px'][0] - x0) * sx)) + 7
            ty = int(round((lm['anchor_px'][1] - y0) * sy)) - 22
            tx = max(2, min(tx, width - 96)); ty = max(2, ty)
            dr.text((tx, ty), lm['name_zh'], font=font, fill=(0, 0, 0),
                    stroke_width=2, stroke_fill=(255, 255, 255))
        small = np.array(img)
    else:  # fallback: ASCII id via cv2
        sx, sy = width / float(x1 - x0), sh / float(y1 - y0)
        for lm in landmarks:
            tx = int(round((lm['anchor_px'][0] - x0) * sx)) + 7
            ty = int(round((lm['anchor_px'][1] - y0) * sy)) - 14
            cv2.putText(small, lm['id'], (tx, max(12, ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 3)
            cv2.putText(small, lm['id'], (tx, max(12, ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 1)
    cv2.imencode('.jpg', small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
        os.path.join(DATA_DIR, 'qa_landmarks.jpg'))
    print('landmarks: %d  qa -> data/qa_landmarks.jpg (%dx%d)' % (len(landmarks), small.shape[1], small.shape[0]))
    if warns:
        print('WARNING: %d building landmark(s) not inside any building polygon: %s'
              % (len(warns), ', '.join(warns)))
    return warns


def _load_json(name):
    with open(os.path.join(DATA_DIR, name), encoding='utf-8') as f:
        return json.load(f)


# ---------------------------------------------------------------- Task 8 (trees)

def place_trees(masks, boundary_poly_m, buildings, water_polys, landmarks,
                px_per_m, origin_px, roi=ROI, tracks=None, courts=None):
    """Deterministic low-poly tree placement on an 8 m grid over roi_bounds_m.

    A grid cell (center) is planted when it sits on the `lawn` or `tree` mask,
    inside the campus boundary, not on a building (2 m buffer), not on water
    (1.5 m buffer), and not where the road mask density in a 7x7 px neighborhood
    exceeds 35%. A per-cell deterministic hash picks variant/scale/rot. On the
    `tree` mask every variant is allowed; on `lawn` only round trees at 25%
    probability. The 大草坪 (big_lawn) gets two clean avenue rows of variant-0
    trees along its long axis, and its interior is excluded from the grid rule.
    The TOTAL is capped at 2400: avenue trees are counted first and the grid
    candidates are capped at (2400 - len(avenue)) by hash priority. Returns
    list[dict] {x,y,variant,scale,rot,src}.
    """
    x0, y0, x1, y1 = roi
    h, w = masks['lawn'].shape
    lawn_m = masks['lawn']
    tree_m = masks['tree']
    road_m = masks['road']

    def _clean_polys(poly_list):
        """Validate every polygon (buffer(0) self-heals) and keep area>0 pieces."""
        out = []
        for pts in poly_list:
            try:
                shp = _ShpPoly(pts)
                if not shp.is_valid:
                    shp = shp.buffer(0)
                if shp.is_empty:
                    continue
                if shp.geom_type == 'GeometryCollection':
                    for g in shp.geoms:
                        if g.geom_type in ('Polygon', 'MultiPolygon') and g.area > 1e-6:
                            out.append(g)
                elif shp.area > 1e-6:
                    out.append(shp)
            except Exception:
                continue
        return out

    # Prepared exclusion geometry (buildings + 2 m buffer, water + 1.5 m buffer).
    bld_polys = _clean_polys([[(p[0], p[1]) for p in b['poly']] for b in buildings
                              if b.get('poly') and len(b['poly']) >= 3])
    bld_prep = prep(unary_union(bld_polys).buffer(2.0)) if bld_polys else None
    wat_polys = _clean_polys([[(p[0], p[1]) for p in lk['poly']] for lk in water_polys
                              if lk.get('poly') and len(lk['poly']) >= 3])
    wat_prep = prep(unary_union(wat_polys).buffer(1.5)) if wat_polys else None

    # Track exclusion: keep trees out of the two running-track rings/infields.
    track_polys = _clean_polys([[(p[0], p[1]) for p in t['ring_poly']] for t in (tracks or [])
                                if t.get('ring_poly') and len(t['ring_poly']) >= 3])
    track_prep = prep(unary_union(track_polys).buffer(2.0)) if track_polys else None
    # Court exclusion: keep trees off the extracted sports courts.
    court_polys = _clean_polys([[tuple(p) for p in c['poly']] for c in (courts or [])
                                if c.get('poly') and len(c['poly']) >= 3])
    court_prep = prep(unary_union(court_polys).buffer(1.2)) if court_polys else None

    bnd_shp = boundary_poly_m
    if not bnd_shp.is_valid:
        bnd_shp = bnd_shp.buffer(0)
    bnd_prep = prep(bnd_shp)

    # 大草坪 polygon (avenue rows + keep the lawn clean of sparse grid trees).
    big_lawn_poly = None
    for lm in (landmarks or []):
        if lm.get('id') == 'big_lawn' and lm.get('poly_m'):
            pl = _ShpPoly([(p[0], p[1]) for p in lm['poly_m']])
            big_lawn_poly = pl if pl.is_valid else pl.buffer(0)
            break
    big_lawn_prep = prep(big_lawn_poly) if big_lawn_poly is not None else None

    # ROI bounds in meters.
    xs_min = (x0 - origin_px[0]) / px_per_m
    xs_max = (x1 - origin_px[0]) / px_per_m
    ys_min = -(y1 - origin_px[1]) / px_per_m
    ys_max = -(y0 - origin_px[1]) / px_per_m

    cell = 8.0
    xs = np.arange(xs_min + cell / 2.0, xs_max, cell)
    ys = np.arange(ys_min + cell / 2.0, ys_max, cell)
    X, Y = np.meshgrid(xs, ys)
    px = X * px_per_m + origin_px[0]
    py = origin_px[1] - Y * px_per_m
    ix = np.round(px - x0).astype(np.int64)
    iy = np.round(py - y0).astype(np.int64)
    valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ixc = np.clip(ix, 0, w - 1)
    iyc = np.clip(iy, 0, h - 1)
    on_lawn = lawn_m[iyc, ixc]
    on_tree = tree_m[iyc, ixc]
    candidate = valid & (on_lawn | on_tree)

    grid_trees = []  # (hash, x, y, variant, src)
    rs, cs = candidate.nonzero()
    for r, c in zip(rs.tolist(), cs.tolist()):
        x = round(float(X[r, c]), 2)
        y = round(float(Y[r, c]), 2)
        ixv = int(ix[r, c])
        iyv = int(iy[r, c])
        pt = _ShpPoint(x, y)
        if not bnd_prep.covers(pt):
            continue
        if bld_prep is not None and bld_prep.covers(pt):
            continue
        if wat_prep is not None and wat_prep.covers(pt):
            continue
        if track_prep is not None and track_prep.covers(pt):
            continue
        if court_prep is not None and court_prep.covers(pt):
            continue
        xa, xb = max(ixv - 3, 0), min(ixv + 4, w)
        ya, yb = max(iyv - 3, 0), min(iyv + 4, h)
        if float(road_m[ya:yb, xa:xb].mean()) > 0.35:
            continue
        if big_lawn_prep is not None and big_lawn_prep.covers(pt):
            continue  # avenue rows own the big lawn
        # Deterministic per-cell hash from the grid indices c (x) and r (y).
        # (The meter-based formula collapses to multiples of 4: cell centers sit
        # on an 8 m grid so round(x*10) is always divisible by 4.)
        hsh = (int(c) * 73856093) ^ (int(r) * 19349663)
        if on_tree[r, c]:
            grid_trees.append((hsh, x, y, hsh % 4, 'grid'))
        elif on_lawn[r, c]:
            if hsh % 4 == 0:  # 25% sparse lawn trees
                grid_trees.append((hsh, x, y, (hsh // 4) % 2, 'grid'))

    # 大草坪 avenue FIRST: two rows of variant-0 trees along the long axis.
    # Avenue trees count against the binding TOTAL cap of 2400, so the grid
    # candidates below are capped at (2400 - len(avenue)).
    avenue_trees = []
    if big_lawn_poly is not None:
        pts = np.asarray(big_lawn_poly.exterior.coords[:-1], dtype=np.float32)
        (rcx, rcy), (w0, h0), ang = cv2.minAreaRect(pts)
        if w0 < h0:
            w0, h0, ang = h0, w0, ang + 90.0
        L = w0  # long axis length
        W = h0  # short axis length
        a = math.radians(ang)
        dx, dy = math.cos(a), math.sin(a)
        pxp, pyp = -math.sin(a), math.cos(a)
        off = max(W / 2.0 - 4.0, 1.0)
        idx = 0
        t = -L / 2.0
        while t <= L / 2.0 + 1e-6:
            cx = rcx + t * dx
            cy = rcy + t * dy
            for sgn in (1.0, -1.0):
                ax = round(cx + sgn * off * pxp, 2)
                ay = round(cy + sgn * off * pyp, 2)
                pt = _ShpPoint(ax, ay)
                if not big_lawn_poly.covers(pt):
                    continue
                if bld_prep is not None and bld_prep.covers(pt):
                    continue
                if wat_prep is not None and wat_prep.covers(pt):
                    continue
                if track_prep is not None and track_prep.covers(pt):
                    continue
                avenue_trees.append({'x': round(ax, 2), 'y': round(ay, 2), 'variant': 0,
                                     'scale': round(1.1 + 0.04 * (idx % 6), 2),
                                     'rot': int((idx * 47) % 360), 'src': 'avenue'})
                idx += 1
            t += 9.0

    # Cap grid trees at (2400 - avenue) by hash priority (smallest hsh % 997 first).
    TOTAL_TREE_CAP = 2400
    grid_cap = max(0, TOTAL_TREE_CAP - len(avenue_trees))
    grid_trees.sort(key=lambda t: (t[0] % 997, t[0]))
    grid_trees = grid_trees[:grid_cap]

    trees = []
    for hsh, x, y, variant, src in grid_trees:
        trees.append({'x': round(x, 2), 'y': round(y, 2), 'variant': int(variant),
                      'scale': round(0.85 + ((hsh // 16) % 55) / 100.0, 2),
                      'rot': int((hsh // 64) % 360), 'src': src})
    trees.extend(avenue_trees)
    assert len(trees) <= TOTAL_TREE_CAP, 'tree total %d exceeds cap %d' % (len(trees), TOTAL_TREE_CAP)

    # Programmatic QA: re-verify every output tree against the exclusion zones.
    qa_bld = qa_wat = qa_out = qa_track = 0
    for t in trees:
        pt = _ShpPoint(t['x'], t['y'])
        if not bnd_prep.covers(pt):
            qa_out += 1
        if bld_prep is not None and bld_prep.covers(pt):
            qa_bld += 1
        if wat_prep is not None and wat_prep.covers(pt):
            qa_wat += 1
        if track_prep is not None and track_prep.covers(pt):
            qa_track += 1

    from collections import Counter
    cvar = Counter(t['variant'] for t in trees)
    csrc = Counter(t['src'] for t in trees)
    print('trees=%d by_variant=%s by_source=%s' % (len(trees),
          dict(sorted(cvar.items())), dict(csrc)))
    print('trees_qa: outside_boundary=%d inside_building=%d inside_water=%d inside_track=%d'
          % (qa_out, qa_bld, qa_wat, qa_track))
    return trees


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    args = ap.parse_args()
    rgb = load_rgb(SRC_FLAT)
    if args.stage == 'landmarks-check':
        _run_landmarks_check(rgb, _load_json('landmarks.json')['landmarks'],
                             _load_json('buildings.json'), _load_json('meta.json'))
        return
    lab = label_map(rgb)
    lab = blank_annotations(lab)
    m = masks_from_labels(lab)
    if args.stage == 'classify':
        vis = np.zeros((*lab.shape, 3), dtype=np.uint8)
        for v, c in LABEL_COLORS.items():
            vis[lab == v] = c
        save_png(os.path.join(DATA_DIR, 'qa_classify.png'), vis)
        print('labeled px:', {k: int(v.sum()) for k, v in m.items()})
        return
    if args.stage == 'buildings':
        # same calibrated frame + track-ring removal as the full pipeline
        bnd_px = extract_boundary(m)
        s, origin = calibrate_scale(bnd_px)
        tracks = extract_tracks(m, s, origin)
        rmask = track_ring_mask(tracks, lab.shape, s, origin)
        m['teach'] = m['teach'] & (rmask == 0)
        _run_buildings(rgb, m, s, origin)
        return
    if args.stage == 'trees':
        # Runs the pipeline through tree extraction (data/trees.json) and prints
        # trees=<n>; other stages' outputs are rewritten deterministically too.
        _run_full_pipeline(rgb, lab, m, stage_classify=False)
        return
    _run_full_pipeline(rgb, lab, m, stage_classify=True)

if __name__ == '__main__':
    main()
