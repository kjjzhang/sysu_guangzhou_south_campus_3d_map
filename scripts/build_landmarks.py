# -*- coding: utf-8 -*-
"""One-off generator for data/landmarks.json (values verified on the plan map)."""
import cv2, numpy as np, json, math, os
from shapely.geometry import Polygon, Point
from shapely.ops import nearest_points, split
from shapely.geometry import LineString

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
b = json.load(open(os.path.join(ROOT, 'data', 'buildings.json'), encoding='utf-8'))
meta = json.load(open(os.path.join(ROOT, 'data', 'meta.json'), encoding='utf-8'))
GX, GY, S = meta['origin_px'][0], meta['origin_px'][1], meta['px_per_m']
byid = {x['id']: x for x in b}


def to_px(x, y):
    return [int(round(x * S + GX)), int(round(GY - y * S))]


def px_to_m(px, py):
    return [round((px - GX) / S, 2), round(-(py - GY) / S, 2)]


def ridge_and_size(poly):
    p = np.asarray(poly, np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(p)
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    l1 = float(np.hypot(*e1)); l2 = float(np.hypot(*e2))
    e = e1 if l1 >= l2 else e2
    deg = math.degrees(math.atan2(float(e[1]), float(e[0]))) % 180.0
    return round(deg, 1), [round(max(l1, l2), 2), round(min(l1, l2), 2)]


def interior_anchor(bb):
    """Polygon centroid; if the centroid falls outside a concave footprint, snap to the
    nearest interior point. Returns (x, y, snapped_distance)."""
    pg = Polygon(bb['poly'])
    if not pg.is_valid:
        pg = pg.buffer(0)
    c = Point(bb['cx'], bb['cy'])
    if pg.contains(c):
        return bb['cx'], bb['cy'], 0.0
    q = nearest_points(pg, c)[0]
    rp = pg.representative_point()
    vx, vy = rp.x - q.x, rp.y - q.y
    dist = math.hypot(vx, vy)
    step = min(1.0, dist * 0.5)
    q2 = Point(q.x + vx / dist * step, q.y + vy / dist * step) if dist > 1e-6 else rp
    if not pg.contains(q2):
        q2 = rp
    return q2.x, q2.y, c.distance(q2)


def bldg_entry(id_, bldg_id, name_zh, name_en, kind, floors, note):
    bb = byid[bldg_id]
    rd, sz = ridge_and_size(bb['poly'])
    ax, ay, snap = interior_anchor(bb)
    if snap > 0:
        note = note + ' Polygon centroid falls outside the concave outline; anchor snapped %.1f m to the nearest interior point.' % snap
    return {
        'id': id_, 'name_zh': name_zh, 'name_en': name_en, 'kind': kind,
        'anchor_px': to_px(ax, ay),
        'anchor_m': [round(ax, 2), round(ay, 2)],
        'floors': floors, 'ridge_deg': rd, 'bldg_id': bb['id'], 'size': sz, 'note': note,
    }



def _split_museum_polys(bb, vcut=-32.0, eps=1.4):
    """把合并的 299 多边形按局部 v=-32 切成 543 主楼与 551 北翼两栋 (各自内缩 eps 留缝),
    返回世界坐标多边形 {main543: [...], arm551: [...]}. 551 屋顶是绿色平面、与 543 不相连."""
    c, ang = bb['obb']['c'], bb['obb']['angle']
    uu = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
    vv = (-uu[1], uu[0])
    loc = [((p[0] - c[0]) * uu[0] + (p[1] - c[1]) * uu[1],
            (p[0] - c[0]) * vv[0] + (p[1] - c[1]) * vv[1]) for p in bb['poly']]
    poly = Polygon(loc).buffer(0)
    parts = split(poly, LineString([(-200.0, vcut), (200.0, vcut)]))
    res = {}
    for g in parts.geoms:
        if g.area < 200:
            continue
        g2 = g.buffer(-eps)
        if g2.geom_type == 'MultiPolygon':
            g2 = max(g2.geoms, key=lambda q: q.area)
        key = 'arm551' if g.centroid.y < vcut else 'main543'
        res[key] = [[round(c[0] + q[0] * uu[0] + q[1] * vv[0], 2),
                     round(c[1] + q[0] * uu[1] + q[1] * vv[1], 2)]
                    for q in list(g2.exterior.coords)[:-1]]
    return res

L = []
L.append(bldg_entry('swasey', 355, '怀士堂', 'Swasey Hall', 'swasey', 2,
    'flat map bldg 492 怀士堂 (south end of 大草坪); 3D map label 怀士堂. Polygon 355 (public). R6: 精模: 双前凸山花方塔 + 中央凹廊砖方柱 + 绿瓦大屋顶 + 石阶.'))
L.append(bldg_entry('grant', 278, '格兰堂', 'Grant Hall (Clock Tower)', 'clock', 4,
    'flat map bldg 333 格兰堂 + 3D map label 格兰堂 (student activity centre, clock tower 大钟楼). Polygon 278 (teach).'))
L.append(bldg_entry('blackstone', 359, '黑石屋', 'Blackstone Lodge', 'hall', 2,
    'flat map bldg 306 黑石屋 + 3D map label 黑石屋. Footprint is split by extraction into polygons 359 (main, used here) and 358 (wing, c=(53.6,-69.7)); anchor on 359.'))
L.append(bldg_entry('martin', 280, '马丁堂', 'Martin Hall', 'hall', 3,
    'flat map bldg 334 马丁堂 + 3D map label 马丁堂. Polygon 280 (teach).'))
L.append(bldg_entry('zhongshanlou', 247, '中山楼', 'Zhongshan Building', 'zhongshanlou', 5,
    'flat map bldg 474 中山楼 + 3D map label 中山楼. R23 (调研+官方 2023 总平面图): 2002 年落成的行政办公楼 (曾宪梓捐建), "E" 形平面 (ZSL_BARS_L), 橙红砖 + 白色腰线窗格 + 平屋顶, 东侧连接体中轴白色钟面钟塔 (仿旧大钟楼) + 白色格栅圆筒冠.'))
L.append(bldg_entry('yongfang', 267, '永芳堂', 'Yongfang Hall', 'modern', 4,
    'flat map bldg 503 永芳堂 + 3D map label 永芳堂. Polygon 267 (teach).'))
L.append(bldg_entry('library', 296, '图书馆', 'University Library', 'library', 5,
    'flat map bldg 335 图书馆 + 3D map label 图书馆. R23 (调研+官方 2023 总平面图): 南校园总馆 (1982 现馆舍, 2004 扩建, 3 万余 m2) — 按官方图实测轮廓 LIB_OUTLINE_L 重建: 红砖 + 白色线脚 + 绿琉璃瓦四坡屋顶 (R24), 中庭内院, 西立面宽台阶入口 + 2004 扩建玻璃幕墙中庭. R25: 北半体量简化 — 原 5 条碎条合并为 A1/A2/B/C 四块 (步进更少, 6 块绿瓦屋顶).'))
L.append({
    'id': 'chen_yinke', 'name_zh': '陈寅恪故居', 'name_en': 'Chen Yinke Former Residence', 'kind': 'hall',
    'anchor_px': [8369, 3784], 'anchor_m': px_to_m(8369, 3784), 'floors': 2, 'ridge_deg': 168.3,
    'bldg_id': None, 'size': None,
    'note': 'flat map bldg 309 陈寅恪故居 (footprint ~86x56 px = 21.5x14 m) + 3D map label 陈寅恪故居. No matching polygon in buildings.json: the footprint is fragmented by the printed 309/陈寅恪故居 text and falls below the extraction threshold; anchor = visual centre of the pink footprint (ridge_deg from the footprint orientation, ~168 deg like its neighbours).',
})
L.append(bldg_entry('liang_qiuju', 352, '梁銶琚堂', 'Liang Qiu Ju Hall', 'modern', 4,
    'flat map bldg 487 梁銶琚堂 + 3D map label 梁銶琚堂. Polygon 352 (public, L-shaped).'))
L.append(bldg_entry('yingdong_gym', 360, '英东体育馆', 'Ying Tung Gymnasium', 'modern', 4,
    'flat map bldg 302 英东体育馆 + 3D map label 英东体育馆. Polygon 360 (public, large-span hall).'))
L.append({
    'id': 'xingting', 'name_zh': '惺亭', 'name_en': 'Xingting Pavilion', 'kind': 'pavilion',
    'anchor_px': to_px(38.2, 108.5), 'anchor_m': [38.2, 108.5], 'floors': 1, 'ridge_deg': 169.8,
    'bldg_id': None, 'size': None,
    'note': 'flat map 惺亭 + 3D map label 惺亭: 八角攒尖顶钟亭 (Henry Murphy, 1928), 蓝紫琉璃瓦 + 朱红柱 + 花岗岩栏杆, 重挂在亭中的铁钟. R2: rebuilt as a real octagonal pavilion; the old bldg 174 (ring walk) is no longer a building.'})
L.append({
    'id': 'north_paifang', 'name_zh': '北门牌坊', 'name_en': 'North Gate Archway', 'kind': 'north_gate',
    'anchor_px': to_px(163.0, 720.8), 'anchor_m': [163.0, 720.8], 'floors': 0, 'ridge_deg': -4.0,
    'bldg_id': None, 'size': None,
    'note': 'Gate/arch structure drawn at the north tip of 北门广场 (flat map, px ~8447-8567 x 805-872). Its centroid is ~36 m north of the extracted campus boundary (the boundary follows the building mask and stops at the plaza). R2: rebuilt as the 2001 granite 六柱五间冲天式牌坊 (仿石牌老牌坊, ~25.3 m wide, 12 columns in two rows, no tile roof).',
})
L.append({
    'id': 'yichou_paifang', 'name_zh': '乙丑进士牌坊', 'name_en': 'Yichou Jinshi Archway', 'kind': 'paifang',
    'anchor_px': [7707, 3250], 'anchor_m': px_to_m(7707, 3250), 'floors': 0, 'ridge_deg': 0.0,
    'bldg_id': None, 'size': None,
    'note': 'Purple bar symbol on the walk NW of 惺亭, labelled 乙丑进士牌坊 on the flat map and 乙丑进士牌坊 on the 3D map. Bar ~3 x 14 m, oriented N-S.',
})
L.append({
    'id': 'sun_yat_sen_statue', 'name_zh': '孙中山像', 'name_en': 'Sun Yat-sen Statue', 'kind': 'statue',
    'anchor_px': [7939, 3607], 'anchor_m': px_to_m(7939, 3607), 'floors': 0, 'ridge_deg': 0.0,
    'bldg_id': None, 'size': None,
    'note': 'Plinth rectangle (public colour, ~54x42 px = 13.5x10.5 m) at the north end of 大草坪 on the flat map; 3D map shows the white statue figure at the north end of the big lawn. No text label on either map.',
})
lawn_poly_m = [[10.18, 45.55], [-0.32, -13.45], [-2.57, -15.2], [-1.82, -20.95], [-4.07, -22.95],
               [-5.07, -36.2], [-7.32, -38.2], [-6.57, -43.7], [-9.07, -45.95], [-8.07, -50.95],
               [-10.57, -53.7], [-9.82, -59.45], [-12.07, -61.2], [-11.32, -66.95], [-13.07, -68.45],
               [-11.82, -74.2], [-14.82, -76.45], [-9.57, -86.2], [-0.07, -89.95], [13.43, -87.95],
               [17.93, -83.7], [14.93, -75.45], [17.43, -73.7], [21.68, -44.95], [23.93, -43.2],
               [23.18, -37.45], [25.68, -35.7], [26.43, -22.7], [28.93, -20.45], [28.18, -14.7],
               [30.43, -12.7], [29.68, -7.45], [35.18, 10.05], [34.43, 25.55], [37.43, 25.8],
               [38.43, 37.8], [15.68, 42.3]]
pg = Polygon(lawn_poly_m)
lcx, lcy = pg.centroid.x, pg.centroid.y
print('lawn poly centroid', round(lcx, 2), round(lcy, 2), 'area', round(pg.area, 1))
L.append({
    'id': 'big_lawn', 'name_zh': '大草坪', 'name_en': 'Big Lawn', 'kind': 'lawn',
    'anchor_px': to_px(lcx, lcy), 'anchor_m': [round(lcx, 2), round(lcy, 2)], 'floors': 0, 'ridge_deg': 0.0,
    'bldg_id': None, 'size': None,
    'note': 'The big lawn in front of 怀士堂 (3D map shows it with the statue at its north end). Not present in data/green.json: its turf is drawn in the darker lawn shade (RGB ~100,140,65) which label_map classifies as tree. Polygon segmented from that colour (area ~3880 m2, x -15..38, y -90..46 m); poly_m included for reuse.',
    'poly_m': lawn_poly_m,
})
# ---- R2: 博物馆、八角亭、东南西校门 ----
_museum = bldg_entry('museum', 299, '博物馆', 'University Museum', 'museum', 3,
    'flat map bldg 543 博物馆 + 3D map label 博物馆 (新博物馆, 红砖绿瓦, 地上3层, 建筑在 惺亭—乙丑进士牌坊—八角亭 轴线西端). Polygon 299 (teach). R2: rebuilt as brick landmark with green roofs and an east arcade facing the 八角亭 forecourt. R16: split into separate 543 博物馆 and 551 物理学院 (red brick + green tile roofs), not connected. R26 (调研+官方 2023 总平面图): 543 博物馆/校史馆 (2019 动工, 2022 落成, 2024 开馆; 地上3层/地下2层, 约 3.3 万 m2) 实拍为红砖绿瓦 + 底层拱券: 按官方图分 6 块 (MUS_LOCAL_BLOCKS) 环绕矩形中庭, 各块起绿琉璃瓦四坡顶 (东翼三段屋脊, 中段入口厅略高) + 白色檐口/腰线 + 东立面底层白柱廊 + 东入口门楼 (拱门/匾额/绿瓦顶); 去掉 R20 屋面假绿地与文字噪点假天井.')
_museum['front_deg'] = 0.0
_museum['polys'] = _split_museum_polys(byid[299])
try:  # R20: 从平面图掩膜精细提取的 543/551 多边形 + 543 中庭孔 (去粘连, 形态更准)
    _mp = json.load(open(os.path.join(ROOT, 'data', 'museum_parts.json'), encoding='utf-8'))
    _museum['polys'] = {'main543': _mp['main543'], 'arm551': _mp['arm551']}
    _museum['courtyard_holes'] = _mp.get('courtyard_holes', [])
except Exception as _e:
    print('WARNING: museum_parts.json missing ->', _e)
L.append(_museum)
# 551 = 物理学院 (北翼), 红砖绿瓦; 543 = 博物馆 (主楼), 平绿色屋面 (R17 纠正)
_arm_poly = Polygon(_museum['polys']['arm551'])
_ac = _arm_poly.centroid
L.append({
    'id': 'physics', 'name_zh': '物理学院', 'name_en': 'School of Physics', 'kind': 'physics_label',
    'anchor_px': to_px(round(_ac.x, 2), round(_ac.y, 2)), 'anchor_m': [round(_ac.x, 2), round(_ac.y, 2)],
    'floors': 3, 'ridge_deg': 168.1, 'bldg_id': None, 'size': None,
    'note': '551 号楼的名称标注 (几何体由 museum 地标的 arm551 部分生成): 红砖绿瓦; 与 543 博物馆是两栋分开的建筑.',
})
L.append({
    'id': 'bajiaoting', 'name_zh': '八角亭', 'name_en': 'Octagonal Pavilion', 'kind': 'pavilion_oct2',
    'anchor_px': to_px(-120.5, 137.0), 'anchor_m': [-120.5, 137.0], 'floors': 0, 'ridge_deg': 0.0,
    'bldg_id': None, 'size': None,
    'note': 'flat map 紫色八角符号 + 八角亭 label at the museum forecourt east of 博物馆. 重檐攒尖顶亭阁 (1919), 紫蓝色琉璃瓦, 朱红柱; R2 landmark.',
})
L.append({
    'id': 'south_gate', 'name_zh': '南门', 'name_en': 'South Gate', 'kind': 'gate_main',
    'anchor_px': to_px(-103.3, -592.5), 'anchor_m': [-103.3, -592.5], 'floors': 0, 'ridge_deg': -7.7,
    'bldg_id': None, 'size': None,
    'note': 'flat map 南门 red label + small gate bar on 新港西路 (~32 m wide incl. side wings). 绿瓦飞檐牌楼: red-brick piers, green tile roofs, white 中山大学 plaque; rebuilt R2.',
})
L.append({
    'id': 'east_gate', 'name_zh': '东门', 'name_en': 'East Gate', 'kind': 'gate_side',
    'anchor_px': to_px(557.2, -212.0), 'anchor_m': [557.2, -212.0], 'floors': 0, 'ridge_deg': 20.6,
    'bldg_id': None, 'size': None,
    'note': 'flat map 东门 red label on 新港西路 at the 园东路 entry (near 鹭江站). Red-brick piers + green tile roofs + white 中山大学 plaque; rebuilt R2.',
})
L.append({
    'id': 'west_gate', 'name_zh': '西门', 'name_en': 'West Gate', 'kind': 'gate_side',
    'anchor_px': to_px(-666.8, -429.5), 'anchor_m': [-666.8, -429.5], 'floors': 0, 'ridge_deg': -4.8,
    'bldg_id': None, 'size': None,
    'note': 'flat map 西门 red label on 新港西路 between 科技园一期/二期 (西门不朝西, 朝南向开). Red-brick piers + green tile roofs + white 中山大学 plaque; rebuilt R2.',
})
# ---- R4: 岭南学院建筑群（北门附近）与生命科学楼群 --------------------------------
_lnc = bldg_entry('ln_complex', 324, '岭南学院', 'Lingnan College', 'ln_complex', 5,
    'flat map 392 黄铭衍堂 + 394 叶葆定堂 + 林护堂 + 黄传经堂 (院落综合体, 内院有圆形水池). R4: rebuilt as light-stone + teal glass courtyard complex. R25 (调研+官方 2023 总平面图): 7 块实测分块 (LN_BLOCKS_L) 环绕 L 形内院; 394 北立面通高玻璃幕墙+白色阶梯墩+北入口台阶; 林护堂西立面红砖门楼; 水池圆心 (17.2,6.7); 5 层.')
L.append(_lnc)
_lnadmin = bldg_entry('ln_admin', 322, '岭南行政中心（伍沾德堂）', 'Lingnan Administration Centre (Wu Zhande Hall)', 'ln_brick', 4,
    'flat map 586 伍沾德堂/岭南行政中心. R4: red brick + cream bands + white portico landmark.')
_lnadmin['web'] = False
L.append(_lnadmin)
_xr = bldg_entry('xueren', 372, '学人馆', 'Xueren Hall (Sci-Tech & Culture Exchange Centre)', 'xueren', 15,
    'flat map 588 科技文化交流中心（学人馆）. R4: tall orange-red hotel-like slab with glass bands. R20: 15F modern hotel per research. R21: north annex 373 unified with main body. R22: clean flat-map-measured trapezoid footprint (XUEREN_FOOTPRINT_M in build_scene) as ONE unified 15F volume; extracted polygon jags/pseudo-courtyards and the 373 blob removed (extra_bldg_ids=[373] kept only so the generic building stays skipped / number label deduped).')
_xr['extra_bldg_ids'] = [373]
L.append(_xr)
_lnh = bldg_entry('lingnan_hall', 318, '岭南堂', 'Lingnan Hall', 'lingnan_hall', 5,
    'flat map 577 岭南堂. R4: teal glass hall on a white-stone podium with front steps & stone lions.')
L.append(_lnh)
_wsd = bldg_entry('wu_shunde_library', 316, '伍舜德图书馆', 'Wu Shunde Library', 'wsd_library', 5,
    'flat map 576 伍舜德图书馆. R4: cream modern library with tall vertical windows.')
_wsd['web'] = False
L.append(_wsd)
_j2 = bldg_entry('second_teaching', 321, '第二教学楼', 'Second Teaching Building', 'second_teaching', 4,
    'flat map 389 第二教学楼 (与 388 相邻合并成多边形 321). R6: 院落式红砖教学楼; R7 按官方立体图改为浅色平屋顶(非绿瓦). R27 (官方 2023 总平面图): 中庭改为真实开洞 (SECOND_TEACHING_COURT_L: 主院+东北角+东侧小院), 洞内壁红砖+洞底绿地, 米白腰线沿轮廓.')
_j2['web'] = False
L.append(_j2)
_ls1 = bldg_entry('lifesci_1', 228, '生命科学楼群', 'Life Sciences Building Complex', 'lifesci_court', 5,
    'flat map 408 生命科学楼1号 (回字形, 中庭). R4: red brick + cream bands + green roofs courtyard building (A栋 18.5m).')
L.append(_ls1)
for _lid, _bid, _zname, _fl in (('lifesci_2', 225, '生命科学楼2号', 11),
                                 ('lifesci_3', 226, '生命科学楼3号', 11),
                                 ('lifesci_4', 227, '生命科学楼4号', 10)):
    _e = bldg_entry(_lid, _bid, _zname, _zname.replace('生命科学楼', 'Life Sciences Building No.') + '', 'lifesci_tower', _fl,
        'flat map %s. R4: red-brick high-rise tower with cream bands + green hip roof cap.' % _zname)
    _e['web'] = False
    L.append(_e)
L.append({
    'id': 'bagua_pool', 'name_zh': '八卦池', 'name_en': 'Bagua Pond', 'kind': 'bagua_pool',
    'anchor_px': to_px(89.4, 351.3), 'anchor_m': [89.4, 351.3], 'floors': 0, 'ridge_deg': 0.0,
    'bldg_id': None, 'size': None,
    'note': '岭南堂南侧（中轴线西侧）八角形水池: 黄色八角广场 + 蓝色八角水面 + 中央八角平台. 原被当成宿舍楼提取 (旧 id 207), R5 改为水池景观.',
})
# ---- R6: 文科楼 / 中文堂 / 体育馆369 ----
L.append(bldg_entry('wenke', 248, '文科楼', 'Liberal Arts Building', 'wenke', 4,
    'flat map 275 文科楼 (双中庭院落式). R6: rebuilt as brick + green roofs dual-courtyard landmark.'))
L.append(bldg_entry('zhongwen', 249, '中文堂', 'Chinese Department Hall', 'zhongwen', 4,
    'flat map 274 中文堂 (方形中庭院落式). R6: rebuilt as brick + green roofs courtyard landmark.'))
L.append(bldg_entry('gym369', 371, '体育馆', 'Gymnasium', 'gym369', 3,
    'flat map 369 体育馆 (新馆, 体育馆旁 东区). R6: red-brick base + vertical windows + white cantilevered roof + clerestory.'))
L.append(bldg_entry('fengsheng', 320, '丰盛堂', 'Fengsheng Hall', 'fengsheng', 5,
    'flat map 583 丰盛堂 (回字形中空现代楼). R10: official-polygon prism. R27 (官方 2023 总平面图): 中庭改为真实开洞 (FENGSHENG_COURT_L: 南北向长院, 一端弧形凹边), 洞内壁红砖+洞底绿地, 米白腰线沿轮廓.'))
out = {'landmarks': L}
with open(os.path.join(ROOT, 'data', 'landmarks.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
# web viewer label data (id / names / kind / anchor_m only)
web_lms = [{k: e[k] for k in ('id', 'name_zh', 'name_en', 'kind', 'anchor_m')} for e in L if e.get('web') is not False]
# 校界轮廓（米制）也带上：网页查看器的自动取景用它做贴合的轮廓，而不是包围盒四角
_bnd = json.load(open(os.path.join(ROOT, 'data', 'boundary.json'), encoding='utf-8'))['poly']
with open(os.path.join(ROOT, 'web', 'landmarks.json'), 'w', encoding='utf-8') as f:
    json.dump({'landmarks': web_lms, 'boundary_m': _bnd}, f, ensure_ascii=False)
# 网页端"楼号"图层：{no, x, y}（Blender 米制坐标），来自 OCR 绑定的官方楼号
try:
    _nos = json.load(open(os.path.join(ROOT, 'data', 'building_numbers.json'), encoding='utf-8'))
    _byno_bldg = {b['id']: b for b in json.load(open(os.path.join(ROOT, 'data', 'buildings.json'), encoding='utf-8'))}
    _lm_by_bldg = {}
    _extra_bldg = set()
    for _e in L:
        if _e.get('bldg_id') is not None:
            _lm_by_bldg[_e['bldg_id']] = _e
        _extra_bldg |= set(_e.get('extra_bldg_ids') or [])
    _web_b = []
    for _k, _no in _nos.items():
        _bid = int(_k)
        if _bid in _extra_bldg:
            continue  # R22: 附属于地标的建筑已并入地标主体，不再单独标楼号（588 学人馆原 372+373 两条号）
        if _bid in _lm_by_bldg:
            _ax, _ay = _lm_by_bldg[_bid]['anchor_m']
        elif _bid in _byno_bldg:
            _ax, _ay = _byno_bldg[_bid]['cx'], _byno_bldg[_bid]['cy']
        else:
            continue
        _web_b.append({'no': _no, 'x': round(float(_ax), 1), 'y': round(float(_ay), 1)})
    # R17: 551 物理学院 (museum arm551 部分) 补一条 551 楼号
    try:
        _mus = [x for x in L if x['id'] == 'museum'][0]
        _ac2 = Polygon(_mus['polys']['arm551']).centroid
        _web_b.append({'no': '551', 'x': round(float(_ac2.x), 1), 'y': round(float(_ac2.y), 1)})
    except Exception:
        pass
    # 309 陈寅恪故居 (无建筑记录的地标, 楼号标在地标锚点)
    try:
        _cy = [x for x in L if x['id'] == 'chen_yinke'][0]
        _web_b.append({'no': '309', 'x': round(float(_cy['anchor_m'][0]), 1), 'y': round(float(_cy['anchor_m'][1]), 1)})
    except Exception:
        pass
    _web_b.sort(key=lambda e: e['no'])
    with open(os.path.join(ROOT, 'web', 'buildings.json'), 'w', encoding='utf-8') as f:
        json.dump({'buildings': _web_b}, f, ensure_ascii=False)
    print('web/buildings.json:', len(_web_b), 'numbered buildings')
except FileNotFoundError as _e:
    print('WARNING: building_numbers.json missing ->', _e)
for e in L:
    print(e['id'], e['kind'], e['anchor_px'], e['anchor_m'], e['floors'], e['ridge_deg'], e['bldg_id'], e['size'])
print('n landmarks', len(L))
