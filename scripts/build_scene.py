# -*- coding: utf-8 -*-
"""Blender scene skeleton for the SYSU South Campus low-poly diorama.

Task 6 deliverable. Builds, from data/ (produced by Tasks 2-5):
  - a 30 m-thick base slab extruded from the smoothed campus boundary,
  - a ground plane (ROI rectangle) UV-mapped to data/ground_texture.png,
  - flat water n-gons slightly below ground level,
  - extruded flat-roof buildings (374), one prism each,
  - Sun + area-fill lights and a Hero/Top camera pair (preview only),
then saves a .blend, exports a .glb, and renders two preview PNGs.

Coordinate frame: 1 Blender unit = 1 m; +X east, +Y north, +Z up.
Image y is down -> model y is up, so the ground texture maps with
u=(x-xmin)/W, v=(y-ymin)/H and no extra flip (Blender UV origin is bottom-left = south).

Run (from repo root):
  tools/blender-4.5.9-windows-x64/blender.exe -b -P scripts/build_scene.py -- --data data --out out

Blender's bundled Python has numpy but no shapely/PIL: this file only imports
bpy / bmesh / mathutils / json / os / math / random / argparse / sys.
"""

import argparse
import json
import math
import os
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------------
# Color helpers
# ----------------------------------------------------------------------------

def hex_rgb(h):
    """'#RRGGBB' -> (r, g, b) in sRGB 0..1."""
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def srgb_to_linear(c):
    """sRGB 0..1 tuple -> linear 0..1 tuple (for Principled BSDF Base Color)."""
    def f(x):
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    return tuple(f(x) for x in c)


def make_material(name, hex_col, rough=0.85, metal=0.0):
    """Principled BSDF material from a hex color (converted to linear)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes.get('Principled BSDF')
    if bsdf is None:
        bsdf = tree.nodes.new('ShaderNodeBsdfPrincipled')
    lin = srgb_to_linear(hex_rgb(hex_col))
    bsdf.inputs['Base Color'].default_value = (*lin, 1.0)
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Metallic'].default_value = metal
    mat.diffuse_color = (*hex_rgb(hex_col), 1.0)  # viewport convenience
    return mat


def shade(hex_col, factor):
    """Multiply a hex color's RGB by a factor -> new hex string (for plinth skirts)."""
    r, g, b = hex_rgb(hex_col)
    return '#%02X%02X%02X' % (int(round(r * factor * 255)),
                              int(round(g * factor * 255)),
                              int(round(b * factor * 255)))


def get_material(name, hex_col, rough=0.85, metal=0.0):
    """Return a cached material by name (create it on first use)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = make_material(name, hex_col, rough, metal)
    return mat


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------

def cleanup_poly(pts):
    """Drop consecutive duplicate points (and a duplicate closing point)."""
    out = []
    for p in pts:
        x, y = float(p[0]), float(p[1])
        if out and math.hypot(x - out[-1][0], y - out[-1][1]) < 1e-4:
            continue
        out.append((x, y))
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < 1e-4:
        out.pop()
    return out


def poly_face_obj(name, pts_m, z0, height, mat, collection, mat_top=None):
    """Extrude an arbitrary 2D polygon into a solid prism.

    Bottom n-gon at z0, top n-gon at z0+height, side quads. Normals are made
    outward via bmesh recalc_face_normals (works for closed shells). If
    mat_top is given it goes to the top face (material slot 0) and `mat` to
    every other face (slot 1); otherwise `mat` is used everywhere.
    """
    pts = cleanup_poly(pts_m)
    if len(pts) < 3:
        return None
    n = len(pts)
    bm = bmesh.new()
    verts_bot = [bm.verts.new((x, y, z0)) for (x, y) in pts]
    verts_top = [bm.verts.new((x, y, z0 + height)) for (x, y) in pts]
    bm.verts.ensure_lookup_table()
    bm.faces.new(verts_bot)
    bm.faces.new(verts_top)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((verts_bot[i], verts_bot[j], verts_top[j], verts_top[i]))
    bm.faces.ensure_lookup_table()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    if mat_top is not None:
        for f in bm.faces:
            f.material_index = 0 if f.normal.z > 0.5 else 1
    else:
        for f in bm.faces:
            f.material_index = 0

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if mat_top is not None:
        mesh.materials.append(mat_top)
        mesh.materials.append(mat)
    else:
        mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def flat_ngon(name, pts_m, z, mat, collection):
    """A single flat n-gon face (facing +Z) — used for water surfaces."""
    pts = cleanup_poly(pts_m)
    if len(pts) < 3:
        return None
    bm = bmesh.new()
    verts = [bm.verts.new((x, y, z)) for (x, y) in pts]
    bm.verts.ensure_lookup_table()
    f = bm.faces.new(verts)
    # Fix winding to +Z using the 2D signed (shoelace) area; do NOT read f.normal
    # here — it is stale (zero) until bmesh.normal_update() is called.
    area2 = 0.0
    for k in range(len(verts)):
        x0, y0 = verts[k].co.x, verts[k].co.y
        x1, y1 = verts[(k + 1) % len(verts)].co.x, verts[(k + 1) % len(verts)].co.y
        area2 += x0 * y1 - x1 * y0
    if area2 < 0:
        bmesh.ops.reverse_faces(bm, faces=[f])
    f.material_index = 0
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def make_ground_plane(boundary_poly, roi, tex_path, collection):
    """Ground face cut to the campus boundary (possibly concave), UV-mapped to
    the ROI ground texture. Triangulated with mathutils.geometry.tessellate_polygon
    (robust ear clipping) — bmesh.ops.triangulate(EAR_CLIP) silently produced
    overlapping/missing triangles on the 114-vertex boundary (R15, huge blank wedges)."""
    from mathutils.geometry import tessellate_polygon
    pts = cleanup_poly(boundary_poly)
    if len(pts) < 3:
        return None
    xmin, xmax = roi['xmin'], roi['xmax']
    ymin, ymax = roi['ymin'], roi['ymax']
    W = xmax - xmin
    H = ymax - ymin
    z = 0.5
    tris = tessellate_polygon([[Vector((x, y, 0.0)) for (x, y) in pts]])
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new('UVMap')
    verts = [bm.verts.new((x, y, z)) for (x, y) in pts]
    for (i0, i1, i2) in tris:
        if len({i0, i1, i2}) < 3:
            continue
        ax, ay = pts[i0]; bx, by = pts[i1]; cx, cy = pts[i2]
        area2 = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        idx = (i0, i1, i2) if area2 > 0 else (i0, i2, i1)
        f = bm.faces.new((verts[idx[0]], verts[idx[1]], verts[idx[2]]))
        for loop in f.loops:
            x, y = loop.vert.co.x, loop.vert.co.y
            loop[uv_layer].uv = ((x - xmin) / W, (y - ymin) / H)
        f.material_index = 0
    mesh = bpy.data.meshes.new('GroundPlane')
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(make_ground_material(tex_path))
    obj = bpy.data.objects.new('GroundPlane', mesh)
    collection.objects.link(obj)
    return obj


def make_ground_material(tex_path):
    """Principled BSDF driven by the baked ground texture (Base Color)."""
    mat = bpy.data.materials.new('GroundTex')
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes.get('Principled BSDF')
    if bsdf is None:
        bsdf = tree.nodes.new('ShaderNodeBsdfPrincipled')
    img = bpy.data.images.load(tex_path)
    img.name = 'ground_texture'
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = img
    tex.interpolation = 'Linear'
    tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 0.95
    return mat


# ----------------------------------------------------------------------------
# Building skeleton
# ----------------------------------------------------------------------------

FLOOR_CHOICES = {
    'dorm': [3, 4, 5, 5, 6, 7],
    'teach': [3, 4, 4, 5, 6],
    'public': [2, 3, 4],
}


def building_floors(bld):
    """Deterministic floor count from building id + category."""
    rng = random.Random(bld['id'] * 7919 + 13)
    base = rng.choice(FLOOR_CHOICES.get(bld['cat'], [3, 4, 5]))
    if bld.get('area', 0.0) > 2500.0:
        base += 2
    return base


# ----------------------------------------------------------------------------
# Building styling (Task 7)
# ----------------------------------------------------------------------------

# Roof / parapet / plinth constants (meters; ridge heights are * W, already
# carry the vertical-compression feel).
EAVE = 0.8            # hip-roof eave overhang beyond the OBB
HIP_RIDGE_K = 0.28    # hip ridge height = K * W
GABLE_EAVE = 0.5      # dorm gable eave overhang
GABLE_RIDGE_K = 0.12  # gable ridge height = K * W
PARAPET_EXPAND = 0.4  # parapet outer wall offset from footprint
PARAPET_H = 1.2       # parapet height above body top
PARAPET_TH = 0.35     # parapet ring wall thickness
PLINTH_H = 0.6        # dark skirt height
PLINTH_FADE = 0.82    # wall color multiplier for the skirt


def obb_local_to_world(pt_local, obb):
    """Map an OBB-local point (u along long axis, v along short axis) to world (x, y).

    `obb.angle` is the long-axis direction in the metric frame (deg CCW from +X).
    """
    u, v = pt_local
    a = math.radians(obb['angle'])
    cx, cy = obb['c']
    x = cx + u * math.cos(a) - v * math.sin(a)
    y = cy + u * math.sin(a) + v * math.cos(a)
    return (x, y)


def _poly_winding(pts):
    """Signed shoelace area (x1*y2 - x2*y1); > 0 means CCW in the metric XY frame."""
    s = 0.0
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        s += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
    return s


def _edge_outward(pts, i, j, ccw):
    """Unit horizontal outward normal for footprint edge i->j.

    For a CCW polygon the interior lies to the left of each directed edge, so the
    outward normal is the right-hand perpendicular (and vice-versa for CW). This is
    robust for concave footprints (the centroid-based test was not)."""
    ex = pts[j][0] - pts[i][0]
    ey = pts[j][1] - pts[i][1]
    px, py = (ey, -ex) if ccw else (-ey, ex)
    ln = math.hypot(px, py) or 1.0
    return (px / ln, py / ln)


# R25: 少数普通建筑带内天井 (官方 2023 总平面图实测, OBB 局部坐标 (u0, v0, u1, v1))。
# 364 宿舍 (id 221): 3 个矩形天井 —— 东侧竖井 / 中部横井 / 西侧竖井。
BUILDING_COURTYARDS = {
    221: [(-27.3, -8.1, -20.1, 8.5), (-8.1, -2.3, 11.3, 2.3), (23.5, -8.4, 30.4, 7.9)],
}


def add_roof_and_style(bld, mats, coll):
    """Build one low-poly building (body + roof) as a single bmesh object.

    Roof style by category (see Task 7 brief):
      - teach && rect>0.75 && area>150 : hip roof (green tile), body red / white
      - dorm && rect>0.8 && W<18     : shallow gable roof
      - otherwise                     : flat roof + parapet ring
    Body gets a darker 0.6 m plinth skirt. Normals are oriented explicitly per
    face (no reliance on stale f.normal). Returns the mesh object (or None).
    """
    pts = cleanup_poly(bld.get('poly', []))
    if len(pts) < 3:
        return None
    cat = bld['cat']
    rect = bld.get('rect', 0.0)
    area = bld.get('area', 0.0)
    obb = bld.get('obb')
    floors = building_floors(bld)
    z_top = floors * 3.2 * 0.6
    name = 'Bldg_%s_%d' % (cat, bld['id'])
    courts = BUILDING_COURTYARDS.get(bld['id']) if obb is not None else None
    if courts:
        # R25: 带内天井的建筑 — 用官方图实测的干净 OBB 矩形替代提取多边形的小缺口
        cu, cv = obb['size'][0] / 2.0, obb['size'][1] / 2.0
        pts = cleanup_poly([obb_local_to_world((su * cu, sv * cv), obb)
                            for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    # ---- materials ----
    wall_mat = mats.get(cat + '_wall') or mats.get('dorm_wall')
    plinth_mat = mats.get(cat + '_plinth') or mats.get('dorm_plinth')
    # R9: 教学科研普通建筑统一红砖外墙 (原按 area>3000 自动改白墙的规则取消, 个别白色楼用 overrides)

    ov = bld.get('_style') or {}
    if ov.get('wall') == 'teach_white':
        wall_mat = mats.get('teach_white') or wall_mat
        plinth_mat = mats.get('teach_white_plinth') or plinth_mat
    elif ov.get('wall') == 'brick':
        wall_mat = mats.get('teach_wall') or wall_mat
        plinth_mat = mats.get('teach_plinth') or plinth_mat
    is_hip = (cat == 'teach' and rect > 0.75 and area > 150.0)
    is_gable = False
    if obb is not None:
        L, W = obb['size'][0], obb['size'][1]
        is_gable = (cat == 'dorm' and rect > 0.8 and W < 18.0)
    if ov.get('roof') == 'flat':
        is_hip = is_gable = False
    elif ov.get('roof') == 'gable':
        is_hip = False; is_gable = True
    elif ov.get('roof') == 'hip':
        is_hip = True; is_gable = False
    if courts:
        is_hip = is_gable = False

    # ---- footprint winding (drives outward wall normals) ----
    ccw = _poly_winding(pts) > 0.0

    bm = bmesh.new()
    slot_mats = []

    def use(mat):
        if mat not in slot_mats:
            slot_mats.append(mat)
        return slot_mats.index(mat)

    face_hints = []

    def add_face(verts, mat, want):
        f = bm.faces.new(tuple(verts))
        f.material_index = use(mat)
        face_hints.append((f, want))
        return f

    n = len(pts)
    v0 = [bm.verts.new((x, y, 0.0)) for (x, y) in pts]
    vp = [bm.verts.new((x, y, PLINTH_H)) for (x, y) in pts]
    vt = [bm.verts.new((x, y, z_top)) for (x, y) in pts]

    # body bottom (hidden under the ground plane)
    add_face(v0, plinth_mat, (0.0, 0.0, -1.0))

    # body walls (+ plinth skirt)
    for i in range(n):
        j = (i + 1) % n
        out = _edge_outward(pts, i, j, ccw)
        want = (out[0], out[1], 0.0)
        add_face((v0[i], v0[j], vp[j], vp[i]), plinth_mat, want)
        add_face((vp[i], vp[j], vt[j], vt[i]), wall_mat, want)

    if is_hip:
        roof_mat = mats.get('roof_green')
        eu = L / 2.0 + EAVE
        ev = W / 2.0 + EAVE
        ridge_half = max(L - 0.6 * W, 0.2 * L) / 2.0
        rz = z_top + HIP_RIDGE_K * W
        # eave corners (SW, SE, NE, NW) in OBB-local, then to world
        ecs = [obb_local_to_world((su * eu, sv * ev), obb)
               for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        ve = [bm.verts.new((x, y, z_top)) for (x, y) in ecs]
        r0 = obb_local_to_world((-ridge_half, 0.0), obb)
        r1 = obb_local_to_world((ridge_half, 0.0), obb)
        vr0 = bm.verts.new((r0[0], r0[1], rz))
        vr1 = bm.verts.new((r1[0], r1[1], rz))
        add_face((ve[0], ve[1], ve[2], ve[3]), roof_mat, (0.0, 0.0, -1.0))  # soffit
        add_face((ve[3], ve[2], vr1, vr0), roof_mat, (0.0, 0.0, 1.0))  # +v long slope
        add_face((ve[0], ve[1], vr1, vr0), roof_mat, (0.0, 0.0, 1.0))  # -v long slope
        add_face((ve[1], ve[2], vr1), roof_mat, (0.0, 0.0, 1.0))       # +u end triangle
        add_face((ve[3], ve[0], vr0), roof_mat, (0.0, 0.0, 1.0))       # -u end triangle
    elif is_gable:
        roof_mat = mats.get('dorm_gable')
        eu = L / 2.0 + GABLE_EAVE
        ev = W / 2.0 + GABLE_EAVE
        rz = z_top + GABLE_RIDGE_K * W
        ecs = [obb_local_to_world((su * eu, sv * ev), obb)
               for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        ve = [bm.verts.new((x, y, z_top)) for (x, y) in ecs]
        r0 = obb_local_to_world((-eu, 0.0), obb)
        r1 = obb_local_to_world((eu, 0.0), obb)
        vr0 = bm.verts.new((r0[0], r0[1], rz))
        vr1 = bm.verts.new((r1[0], r1[1], rz))
        a = math.radians(obb['angle'])
        udir = (math.cos(a), math.sin(a), 0.0)
        add_face((ve[0], ve[1], ve[2], ve[3]), roof_mat, (0.0, 0.0, -1.0))  # soffit
        add_face((ve[3], ve[2], vr1, vr0), roof_mat, (0.0, 0.0, 1.0))  # +v slope
        add_face((ve[0], ve[1], vr1, vr0), roof_mat, (0.0, 0.0, 1.0))  # -v slope
        add_face((ve[1], ve[2], vr1), roof_mat, udir)                  # +u gable end
        add_face((ve[3], ve[0], vr0), roof_mat, (-udir[0], -udir[1], 0.0))  # -u gable end
    else:
        # flat roof top (n-gon at body top)
        roof_mat = mats.get('roof_gray')
        trim_mat = mats.get('trim')
        if courts:
            # 顶面: 局部 OBB 网格剖分, 跳过天井格 (R25)
            hu, hv = obb['size'][0] / 2.0, obb['size'][1] / 2.0
            ub = sorted({-hu, hu, *[c[0] for c in courts], *[c[2] for c in courts]})
            vb = sorted({-hv, hv, *[c[1] for c in courts], *[c[3] for c in courts]})
            for ii in range(len(ub) - 1):
                for jj in range(len(vb) - 1):
                    uc, vc = 0.5 * (ub[ii] + ub[ii + 1]), 0.5 * (vb[jj] + vb[jj + 1])
                    if any(c[0] <= uc <= c[2] and c[1] <= vc <= c[3] for c in courts):
                        continue
                    quad = [bm.verts.new((*obb_local_to_world((uu, vv), obb), z_top))
                            for (uu, vv) in ((ub[ii], vb[jj]), (ub[ii + 1], vb[jj]),
                                             (ub[ii + 1], vb[jj + 1]), (ub[ii], vb[jj + 1]))]
                    add_face(quad, roof_mat, (0.0, 0.0, 1.0))
            # 天井内壁 (朝井心) + 井底绿地
            grass_mat = get_material('CourtGrass', '#8FBF6B', rough=0.9)
            for (h0u, h0v, h1u, h1v) in courts:
                cs = [obb_local_to_world(q, obb)
                      for q in ((h0u, h0v), (h1u, h0v), (h1u, h1v), (h0u, h1v))]
                cb = [bm.verts.new((x, y, 0.0)) for (x, y) in cs]
                ct = [bm.verts.new((x, y, z_top)) for (x, y) in cs]
                cxm, cym = obb_local_to_world((0.5 * (h0u + h1u), 0.5 * (h0v + h1v)), obb)
                for k in range(4):
                    k2 = (k + 1) % 4
                    mxx, myy = 0.5 * (cs[k][0] + cs[k2][0]), 0.5 * (cs[k][1] + cs[k2][1])
                    add_face((cb[k], cb[k2], ct[k2], ct[k]), wall_mat,
                             (cxm - mxx, cym - myy, 0.0))
                fg = [bm.verts.new((x, y, 0.64)) for (x, y) in cs]   # R29: 0.52->0.64
                add_face(fg, grass_mat, (0.0, 0.0, 1.0))
        else:
            add_face(vt, roof_mat, (0.0, 0.0, 1.0))
        # parapet ring: per-edge thin wall (outer + inner + top cap)
        for i in range(n):
            j = (i + 1) % n
            ox, oy = _edge_outward(pts, i, j, ccw)
            o = PARAPET_EXPAND
            it = PARAPET_EXPAND - PARAPET_TH
            ztop = z_top + PARAPET_H

            def ring_vert(k, off, z):
                return bm.verts.new((pts[k][0] + ox * off, pts[k][1] + oy * off, z))

            ob_i = ring_vert(i, o, z_top); ob_j = ring_vert(j, o, z_top)
            ot_i = ring_vert(i, o, ztop);  ot_j = ring_vert(j, o, ztop)
            ib_i = ring_vert(i, it, z_top); ib_j = ring_vert(j, it, z_top)
            it_i = ring_vert(i, it, ztop);  it_j = ring_vert(j, it, ztop)
            add_face((ob_i, ob_j, ot_j, ot_i), trim_mat, (ox, oy, 0.0))
            add_face((ib_i, ib_j, it_j, it_i), trim_mat, (-ox, -oy, 0.0))
            add_face((ot_i, ot_j, it_j, it_i), trim_mat, (0.0, 0.0, 1.0))

    # orient every face outward via an explicit direction hint
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    for f, want in face_hints:
        if f.normal.dot(Vector(want)) < 0.0:
            f.normal_flip()
    bm.normal_update()

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    # NOTE: do NOT call mesh.materials.clear() here — it zeroes every polygon's
    # material_index. The mesh is fresh (0 materials), so just append in order.
    for m in slot_mats:
        mesh.materials.append(m)

    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    obj['cat'] = cat
    obj['bid'] = bld['id']
    return obj


# ----------------------------------------------------------------------------
# Trees (Task 8) — shared low-poly mesh variants + instanced scatter
# ----------------------------------------------------------------------------

def make_tree_variants():
    """4 shared low-poly tree meshes (flat shading, meters, base at z=0).

    Material slot 0 = leaf, slot 1 = trunk (materials cached by name). Objects
    place these at z=0.5 and share the datablocks so the glTF exporter instances
    them instead of duplicating per-node mesh data.
    """
    trunk_mat = get_material('Trunk', '#7A6A4F', rough=0.95)
    leaf_specs = [('Leaf_A', '#5E9B4E'), ('Leaf_B', '#4E8A45'),
                  ('Leaf_C', '#3F7A46'), ('Leaf_D', '#6FAE5A')]
    leaf_mats = [get_material(nm, hx, rough=0.9) for (nm, hx) in leaf_specs]

    def tag(bm, verts, mat_idx):
        vs = set(verts)
        for f in bm.faces:
            if vs.issuperset(f.verts):
                f.material_index = mat_idx

    def add_ico(bm, r, loc):
        # bmesh create_icosphere is off-by-one on subdivisions in Blender 4.5:
        # subdivisions=2 -> 80 faces (the classic "subdiv 1" icosphere).
        return bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r,
                                          matrix=Matrix.Translation(loc),
                                          calc_uvs=False)['verts']

    def add_cone(bm, r1, r2, depth, loc, segments=12):
        return bmesh.ops.create_cone(bm, cap_ends=True, segments=segments,
                                     radius1=r1, radius2=r2, depth=depth,
                                     matrix=Matrix.Translation(loc),
                                     calc_uvs=False)['verts']

    def finalize(bm, name, leaf_mat):
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        for f in bm.faces:
            f.smooth = False  # flat shading
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(leaf_mat)
        mesh.materials.append(trunk_mat)
        return mesh

    meshes = []

    # 0 round-canopy large tree
    bm = bmesh.new()
    tag(bm, add_ico(bm, 3.4, (0, 0, 5.5)), 0)
    tag(bm, add_cone(bm, 0.45, 0.45, 3.2, (0, 0, 1.6), 12), 1)
    meshes.append(finalize(bm, 'Tree_0', leaf_mats[0]))

    # 1 multi-ball canopy
    bm = bmesh.new()
    for loc in ((0, 0, 5.2), (1.6, 0.4, 4.6), (-1.6, 0.3, 4.4)):
        tag(bm, add_ico(bm, 2.2, loc), 0)
    tag(bm, add_cone(bm, 0.45, 0.45, 3.2, (0, 0, 1.6), 12), 1)
    meshes.append(finalize(bm, 'Tree_1', leaf_mats[1]))

    # 2 cone pine (8-sided)
    bm = bmesh.new()
    tag(bm, add_cone(bm, 2.6, 0.0, 6.5, (0, 0, 5.75), 8), 0)
    tag(bm, add_cone(bm, 0.45, 0.45, 2.5, (0, 0, 1.25), 8), 1)
    meshes.append(finalize(bm, 'Tree_2', leaf_mats[2]))

    # 3 palm: thin trunk + 6 drooping blades radiating at 60-deg steps
    bm = bmesh.new()
    tag(bm, add_cone(bm, 0.35, 0.35, 7.0, (0, 0, 3.5), 10), 1)
    tilt = math.radians(38.0)
    S = Matrix.Diagonal((3.6, 0.9, 0.12, 1.0))  # 4x4 scale so it composes with rotations
    for k in range(6):
        th = math.radians(k * 60.0)
        M = Matrix.Translation((math.cos(th) * 1.6, math.sin(th) * 1.6, 6.4)) @ \
            Matrix.Rotation(th, 4, 'Z') @ Matrix.Rotation(tilt, 4, 'Y') @ S
        tag(bm, bmesh.ops.create_cube(bm, size=1.0, matrix=M, calc_uvs=False)['verts'], 0)
    meshes.append(finalize(bm, 'Tree_3', leaf_mats[3]))

    return meshes


def scatter_trees(trees_json, coll):
    """Create one object per tree, sharing the 4 variant mesh datablocks."""
    meshes = make_tree_variants()
    n = 0
    for i, t in enumerate(trees_json):
        v = int(t.get('variant', 0)) % 4
        obj = bpy.data.objects.new('Tree_%d' % i, meshes[v])
        obj.location = (float(t['x']), float(t['y']), 0.5)
        obj.rotation_euler = Euler((0.0, 0.0, math.radians(float(t.get('rot', 0)))), 'XYZ')
        s = float(t.get('scale', 1.0))
        obj.scale = (s, s, s)
        coll.objects.link(obj)
        n += 1
    return n


# ----------------------------------------------------------------------------
# Running tracks (Task 8)
# ----------------------------------------------------------------------------

def _metric_min_area_rect(pts):
    """Min-area bounding rect of a metric-frame (y-up) polygon, without cv2.

    Brute-forces the rectangle orientation over candidate angles 0..180 deg
    (0.5 deg steps) on numpy arrays. Returns (deg, w, h, cx, cy) where `deg`
    is the long-axis direction in the y-up metric frame (CCW from +X), w >= h.

    NOTE: tracks.json's stored `angle` is a cv2 pixel-space (y-down) angle, so
    the metric-frame long axis is NOT `angle` — derive it from the polygon.
    """
    P = np.asarray(pts, dtype=np.float64)[:, :2]
    best = None
    for deg in np.arange(0.0, 180.0, 0.5):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        u = P[:, 0] * c + P[:, 1] * s
        v = -P[:, 0] * s + P[:, 1] * c
        w = float(u.max() - u.min())
        h = float(v.max() - v.min())
        area = w * h
        if best is None or area < best[0]:
            uc = 0.5 * (float(u.min()) + float(u.max()))
            vc = 0.5 * (float(v.min()) + float(v.max()))
            best = (area, deg, w, h, uc, vc)
    area, deg, w, h, uc, vc = best
    a = math.radians(deg)
    cx = uc * math.cos(a) - vc * math.sin(a)
    cy = uc * math.sin(a) + vc * math.cos(a)
    if h > w:
        deg = (deg + 90.0) % 180.0
        w, h = h, w
    return float(deg), w, h, cx, cy


def build_tracks(tracks_json, coll):
    """Low-poly running tracks: red ring + green infield + white lane lines.

    The outer ring polygon is filled at z=0.55 (red); the inner field is filled
    at z=0.66 (green) on top so the red shows only as the ring around it. The
    0.11 m z-steps are large enough to survive 24-bit depth precision at ~1 km
    viewing distance in the web viewer (a 0.02 m step z-fought there). Four
    white lane strips sit at z=0.70 along the two long straight sides.

    The lane geometry is derived in metric space from the *field* polygon:
    its min-area-rect long axis gives the direction, its half-width Wf/2 the
    lateral offsets (Wf/2 + 1.5 m and Wf/2 + 3.0 m, inside the red band between
    field edge and ring edge). Small school tracks (t['small']) derive their
    lane offsets from the actual ring/field band width instead, so the two
    lanes fit inside the narrower band. The stored `angle` is a cv2 y-down
    pixel angle and is NOT used here.
    """
    red = get_material('TrackRed', '#C96A57', rough=0.9)
    field = get_material('TrackField', '#8FBF6B', rough=0.9)
    line = get_material('TrackLine', '#F5F2E8', rough=0.6)
    n = 0
    for i, t in enumerate(tracks_json):
        ring = t.get('ring_poly', [])
        field_poly = t.get('field_poly', [])
        if len(ring) < 3:
            continue
        flat_ngon('Track_%02d_ring' % i, ring, 0.62, red, coll)      # R29: 0.55->0.62 防与地面深度冲突
        if len(field_poly) >= 3:
            flat_ngon('Track_%02d_field' % i, field_poly, 0.66, field, coll)

        axis_poly = field_poly if len(field_poly) >= 3 else ring
        deg, Lf, Wf, cx, cy = _metric_min_area_rect(axis_poly)
        ang = math.radians(deg)
        dx, dy = math.cos(ang), math.sin(ang)
        px, py = -math.sin(ang), math.cos(ang)
        if t.get('small'):
            _, _, Wr, _, _ = _metric_min_area_rect(ring)
            band = max((Wr - Wf) / 2.0, 0.8)
            offsets = (Wf / 2.0 + band * 0.36, Wf / 2.0 + band * 0.72)
            lw = max(0.10, min(0.22, band * 0.11))
            hl = 0.36 * Lf
        else:
            offsets = (Wf / 2.0 + 1.5, Wf / 2.0 + 3.0)
            lw = 0.25
            hl = 0.4 * Lf  # strip length = 0.8 * field length
        lidx = 0
        for sgn in (1.0, -1.0):
            for off in offsets:
                corners = [
                    (cx - hl * dx + (sgn * off - lw / 2.0) * px,
                     cy - hl * dy + (sgn * off - lw / 2.0) * py),
                    (cx + hl * dx + (sgn * off - lw / 2.0) * px,
                     cy + hl * dy + (sgn * off - lw / 2.0) * py),
                    (cx + hl * dx + (sgn * off + lw / 2.0) * px,
                     cy + hl * dy + (sgn * off + lw / 2.0) * py),
                    (cx - hl * dx + (sgn * off + lw / 2.0) * px,
                     cy - hl * dy + (sgn * off + lw / 2.0) * py),
                ]
                flat_ngon('Track_%02d_line_%d' % (i, lidx), corners, 0.70, line, coll)
                print('TRACK_STRIP track=%d idx=%d side=%+.0f off=%.2f center=(%.2f, %.2f) axis_deg=%.1f'
                      % (i, lidx, sgn, sgn * off, cx + sgn * off * px, cy + sgn * off * py, deg))
                lidx += 1
        n += 1
    return n


# ----------------------------------------------------------------------------
# Sports courts (R2): basketball / tennis / small courts, pads, sprint strip
# ----------------------------------------------------------------------------

def _rect_pts(cx, cy, angle_deg, w, h):
    """4 corners of a w x h rectangle rotated by angle_deg (w along that bearing)."""
    a = math.radians(angle_deg)
    u = (math.cos(a), math.sin(a)); v = (-math.sin(a), math.cos(a))
    hl, hw = w / 2.0, h / 2.0
    return [(cx + su * hl * u[0] + sv * hw * v[0],
             cy + su * hl * u[1] + sv * hw * v[1])
            for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _court_line_rects(c, lw=0.14, inset=0.45):
    """White line strips for one court: boundary rectangle + mid line.
    Returns [(cx, cy, angle, w, h)] in world coords (w along long axis)."""
    cx, cy, ang, w, h = c['cx'], c['cy'], c['angle'], c['w'], c['h']
    a = math.radians(ang)
    u = (math.cos(a), math.sin(a)); v = (-math.sin(a), math.cos(a))
    lu, lv = w / 2.0 - inset, h / 2.0 - inset

    def off_pt(du, dv):
        return (cx + du * u[0] + dv * v[0], cy + du * u[1] + dv * v[1])

    out = []
    for sgn in (1.0, -1.0):  # two long edges (along u), full inner length
        ox, oy = off_pt(0.0, sgn * lv)
        out.append((ox, oy, ang, 2.0 * lu, lw))
    for sgn in (1.0, -1.0):  # two short edges (along v) + centre line at du=0
        ox, oy = off_pt(sgn * lu, 0.0)
        out.append((ox, oy, ang + 90.0, 2.0 * lv, lw))
    ox, oy = off_pt(0.0, 0.0)  # mid line / net line across the short axis
    out.append((ox, oy, ang + 90.0, 2.0 * lv, lw))
    return out


def build_courts(cdata, coll):
    """Flat court surfaces with white line markings + pads + sprint strip.

    z ladder: pads 0.56, surfaces 0.74, lines 0.84 — above the big-track
    infield (0.66) so courts inside the 附中 track infield show on top.
    """
    mats = {
        'basketball': get_material('CourtBasketball', '#7FAE5A', rough=0.9),
        'tennis': get_material('CourtTennis', '#7CAE6C', rough=0.9),
        'small': get_material('CourtSmall', '#97BE78', rough=0.9),
        'pad': get_material('CourtPad', '#D08A74', rough=0.9),
        'pad_turf': get_material('CourtPadTurf', '#8FBF6B', rough=0.9),
        'line': get_material('CourtLine', '#F5F2E8', rough=0.6),
        'track': get_material('TrackRed', '#C96A57', rough=0.9),
    }
    n_c = n_p = 0
    for i, p in enumerate(cdata.get('pads', [])):
        poly = p.get('poly') or []
        if len(poly) < 3:
            continue
        if p.get('kind') == 'football_small':
            flat_ngon('Pad_%02d' % i, poly, 0.62, mats['pad_turf'], coll)
            cx, cy, ang, w, h = p['cx'], p['cy'], p['angle'], p['w'], p['h']
            for (lx, ly, la, lw_, lh_) in _court_line_rects(
                    {'cx': cx, 'cy': cy, 'angle': ang, 'w': w, 'h': h}, lw=0.16, inset=1.2):
                flat_ngon('Pad_%02d_line' % i, _rect_pts(lx, ly, la, lw_, lh_), 0.84,
                          mats['line'], coll)
            # centre circle (ring of 16 segments as a thin annulus)
            a = math.radians(ang)
            for k in range(16):
                t0 = 2.0 * math.pi * k / 16.0
                t1 = 2.0 * math.pi * (k + 1) / 16.0
                r0, r1, rw = 2.6, 2.78, 2.78
                pts = [(cx + r0 * math.cos(t0), cy + r0 * math.sin(t0)),
                       (cx + r1 * math.cos(t0), cy + r1 * math.sin(t0)),
                       (cx + r1 * math.cos(t1), cy + r1 * math.sin(t1)),
                       (cx + r0 * math.cos(t1), cy + r0 * math.sin(t1))]
                flat_ngon('Pad_%02d_circle%d' % (i, k), pts, 0.84, mats['line'], coll)
        else:
            flat_ngon('Pad_%02d' % i, poly, 0.62, mats['pad'], coll)
        n_p += 1

    for i, c in enumerate(cdata.get('courts', [])):
        poly = c.get('poly') or []
        if len(poly) < 3:
            continue
        mat = mats.get(c['kind'], mats['small'])
        flat_ngon('Court_%02d' % i, poly, 0.74, mat, coll)
        for (lx, ly, la, lw_, lh_) in _court_line_rects(c):
            flat_ngon('Court_%02d_line' % i, _rect_pts(lx, ly, la, lw_, lh_), 0.84,
                      mats['line'], coll)
        n_c += 1

    for i, s in enumerate(cdata.get('strips', [])):
        pts = _rect_pts(s['cx'], s['cy'], s['angle'], s['L'], s['W'])
        flat_ngon('Strip_%02d' % i, pts, 0.74, mats['track'], coll)
        # 3 thin white lane lines along the strip
        a = math.radians(s['angle'])
        v = (-math.sin(a), math.cos(a))
        for k in (-1, 0, 1):
            dv = k * s['W'] / 4.0
            lx = s['cx'] + dv * v[0]; ly = s['cy'] + dv * v[1]
            flat_ngon('Strip_%02d_lane%d' % (i, k + 1),
                      _rect_pts(lx, ly, s['angle'], s['L'], 0.14), 0.84, mats['line'], coll)

    print('COURTS objects courts=%d pads=%d strips=%d' % (n_c, n_p, len(cdata.get('strips', []))))
    return n_c


# ----------------------------------------------------------------------------
# Landmarks (Task 9) — parametric detailed models
# ----------------------------------------------------------------------------

# Palette (Task 9) — shared via get_material so they dedup with existing mats.
BRICK = '#B4573F'
GREEN_ROOF = '#2F6B4F'
MODERN_WHITE = '#F2EFE9'
WARM_WHITE = '#EADFCB'
ROOF_GRAY = '#CFC8BA'
PARAPET_COL = '#D8CFC0'
BRONZE = '#7A6A4F'
STONE = '#E4DCCB'
WHITE = '#F5F2E8'
WHITE_STONE = '#F0EBDD'

BIG_LAWN = (11.95, -23.52)   # 大草坪 anchor_m, used to pick each building's "front"

_BLDG_BY_ID = {}             # set from run() before landmarks are built


def _ridge_basis(deg):
    """u (ridge/long axis) and v (perpendicular) unit vectors for a bearing."""
    a = math.radians(deg)
    return (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))


def _wp(anchor, u, v, du, dv, z):
    """World point from local (du, dv) offsets along (u, v) plus height z."""
    return (anchor[0] + du * u[0] + dv * v[0],
            anchor[1] + du * u[1] + dv * v[1],
            z)


def _obb_rect(anchor, angle_deg, L, W):
    """4 corners of an OBB rectangle (world coords), CCW starting SW."""
    obb = {'c': anchor, 'size': [L, W], 'angle': angle_deg}
    return [obb_local_to_world((su * L / 2.0, sv * W / 2.0), obb)
            for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _front_sign(spec, anchor, v):
    """+1 if the 'front' faces +v, else -1 (perpendicular-to-ridge direction
    that points toward the 大草坪 anchor, unless spec['front_deg'] is given)."""
    if spec.get('front_deg') is not None:
        a = math.radians(spec['front_deg'])
        f = (math.cos(a), math.sin(a))
        return 1.0 if (v[0] * f[0] + v[1] * f[1]) >= 0 else -1.0
    d = (BIG_LAWN[0] - anchor[0], BIG_LAWN[1] - anchor[1])
    return 1.0 if (v[0] * d[0] + v[1] * d[1]) >= 0 else -1.0


def _bldg_for(spec):
    bid = spec.get('bldg_id')
    if bid is None:
        return None
    return _BLDG_BY_ID.get(bid)


def _lm_frame(spec, anchor, ridge_deg, default_size):
    """Local (u, v) frame laid out on the real building geometry.

    Origin = the building's OBB centre (obb.c), axes along the OBB angle when
    the landmark has a building record with an OBB; otherwise anchor_m /
    ridge_deg / default_size. `anchor_m` is used ONLY by _front_sign to pick
    which side is the front. Also returns the footprint polygon projected into
    this frame (`pts_local`) and its local extents (u_min, u_max, v_min, v_max).
    """
    bldg = _bldg_for(spec)
    obb = bldg.get('obb') if bldg is not None else None
    if obb:
        centre = (float(obb['c'][0]), float(obb['c'][1]))
        angle = float(obb['angle'])
        L, W = float(obb['size'][0]), float(obb['size'][1])
    else:
        centre = (float(anchor[0]), float(anchor[1]))
        angle = float(ridge_deg)
        L, W = float(default_size[0]), float(default_size[1])
    u, v = _ridge_basis(angle)
    pts = cleanup_poly(bldg.get('poly', [])) if bldg is not None else []
    if len(pts) >= 3:
        pts_local = [((p[0] - centre[0]) * u[0] + (p[1] - centre[1]) * u[1],
                      (p[0] - centre[0]) * v[0] + (p[1] - centre[1]) * v[1])
                     for p in pts]
        us = [p[0] for p in pts_local]
        vs = [p[1] for p in pts_local]
        ext = (min(us), max(us), min(vs), max(vs))
    else:
        pts = _obb_rect(centre, angle, L, W)
        pts_local = [(-L / 2.0, -W / 2.0), (L / 2.0, -W / 2.0),
                     (L / 2.0, W / 2.0), (-L / 2.0, W / 2.0)]
        ext = (-L / 2.0, L / 2.0, -W / 2.0, W / 2.0)
    return {'centre': centre, 'angle': angle, 'u': u, 'v': v,
            'L': L, 'W': W, 'pts': pts, 'pts_local': pts_local, 'ext': ext,
            'bldg': bldg}


def _wall_v(pts_local, u0, front):
    """Front-most footprint boundary v at local u=u0: the wall that a front
    feature centred on that u sits against (+v side if front > 0, else -v)."""
    vs = []
    n = len(pts_local)
    for i in range(n):
        (u1, v1), (u2, v2) = pts_local[i], pts_local[(i + 1) % n]
        if (u1 - u0) * (u2 - u0) <= 0.0 and abs(u2 - u1) > 1e-9:
            t = (u0 - u1) / (u2 - u1)
            vs.append(v1 + t * (v2 - v1))
        elif abs(u1 - u0) < 1e-9:
            vs.append(v1)
    if not vs:
        return None
    return max(vs) if front > 0 else min(vs)


def _wall_quantile(pts_local, u0, u1, front, q=0.30):
    """q-th quantile of the front-most footprint boundary v across u in [u0, u1].

    Unlike `_wall_v` (a single u), this samples the wall across the band's whole
    u-span and returns a lower quantile, so a straight trim band embeds into a
    jagged wall instead of floating proud of its maximum. Returns None on failure.
    """
    vs = []
    N = 40
    for k in range(N + 1):
        u = u0 + (u1 - u0) * k / float(N)
        vv = _wall_v(pts_local, u, front)
        if vv is not None:
            vs.append(vv)
    if not vs:
        return None
    vs.sort()
    idx = int(round(q * (len(vs) - 1)))
    return vs[idx]


def _set_prop(obj, lid):
    obj['landmark'] = lid
    return obj


def _box(name, lid, center, size_uvz, mat, coll, angle_deg=0.0):
    """Solid axis-rotated box. size_uvz = (extent_u, extent_v, extent_z)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, calc_uvs=False)
    M = (Matrix.Translation(center) @
         Matrix.Rotation(math.radians(angle_deg), 4, 'Z') @
         Matrix.Diagonal((size_uvz[0], size_uvz[1], size_uvz[2], 1.0)))
    bm.transform(M)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _cyl(name, lid, center, r, depth, axis, mat, coll, segments=20):
    """Solid cylinder of radius r, length `depth`, centred at `center`, along `axis`."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments,
                          radius1=r, radius2=r, depth=depth, calc_uvs=False)
    R = Vector((0, 0, 1)).rotation_difference(Vector(axis)).to_matrix().to_4x4()
    bm.transform(Matrix.Translation(center) @ R)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _cone(name, lid, center, r1, r2, depth, mat, coll, segments=4, angle_deg=0.0):
    """Solid cone/frustum (radius1 -> radius2) along +Z, optionally Z-rotated."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments,
                          radius1=r1, radius2=r2, depth=depth, calc_uvs=False)
    bm.transform(Matrix.Translation(center) @ Matrix.Rotation(math.radians(angle_deg), 4, 'Z'))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _sphere(name, lid, center, r, mat, coll):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r,
                               matrix=Matrix.Translation(center), calc_uvs=False)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _body_prism(name, lid, pts_m, z0, height, mat, coll):
    obj = poly_face_obj(name, pts_m, z0, height, mat, coll)
    return _set_prop(obj, lid) if obj is not None else None


def _hip_roof_obj(name, lid, anchor, ridge_deg, L, W, z_top, eave, ridge_k, mat, coll):
    """Standalone hip roof (open shell) over an OBB; ridge along ridge_deg."""
    obb = {'c': anchor, 'size': [L, W], 'angle': ridge_deg}
    bm = bmesh.new()
    eu = L / 2.0 + eave
    ev = W / 2.0 + eave
    ridge_half = max(L - 0.6 * W, 0.2 * L) / 2.0
    rz = z_top + ridge_k * W
    ecs = [obb_local_to_world((su * eu, sv * ev), obb)
           for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ve = [bm.verts.new((x, y, z_top)) for (x, y) in ecs]
    r0 = obb_local_to_world((-ridge_half, 0.0), obb)
    r1 = obb_local_to_world((ridge_half, 0.0), obb)
    vr0 = bm.verts.new((r0[0], r0[1], rz))
    vr1 = bm.verts.new((r1[0], r1[1], rz))
    spec_faces = [
        ((ve[0], ve[1], ve[2], ve[3]), (0, 0, -1)),  # soffit (down)
        ((ve[3], ve[2], vr1, vr0), (0, 0, 1)),       # +v long slope
        ((ve[0], ve[1], vr1, vr0), (0, 0, 1)),       # -v long slope
        ((ve[1], ve[2], vr1), (0, 0, 1)),            # +u end triangle
        ((ve[3], ve[0], vr0), (0, 0, 1)),            # -u end triangle
    ]
    bm.verts.ensure_lookup_table()
    faces = []
    for verts, want in spec_faces:
        f = bm.faces.new(tuple(verts))
        f.material_index = 0
        faces.append((f, Vector(want)))
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    for f, want in faces:
        if f.normal.dot(want) < 0.0:
            f.normal_flip()
    bm.normal_update()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _parapet_ring_obj(name, lid, pts_m, z_top, expand, height, th, mat, coll):
    """Open parapet ring (outer wall + inner wall + top cap) around a footprint."""
    pts = cleanup_poly(pts_m)
    n = len(pts)
    if n < 3:
        return None
    ccw = _poly_winding(pts) > 0.0
    bm = bmesh.new()
    faces = []
    for i in range(n):
        j = (i + 1) % n
        ox, oy = _edge_outward(pts, i, j, ccw)
        o = expand
        it = expand - th
        ztop = z_top + height

        def rv(k, off, z):
            return bm.verts.new((pts[k][0] + ox * off, pts[k][1] + oy * off, z))

        ob_i, ob_j = rv(i, o, z_top), rv(j, o, z_top)
        ot_i, ot_j = rv(i, o, ztop), rv(j, o, ztop)
        ib_i, ib_j = rv(i, it, z_top), rv(j, it, z_top)
        it_i, it_j = rv(i, it, ztop), rv(j, it, ztop)
        faces.append((bm.faces.new((ob_i, ob_j, ot_j, ot_i)), Vector((ox, oy, 0.0))))
        faces.append((bm.faces.new((ib_i, ib_j, it_j, it_i)), Vector((-ox, -oy, 0.0))))
        faces.append((bm.faces.new((ot_i, ot_j, it_j, it_i)), Vector((0.0, 0.0, 1.0))))
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    for f, _ in faces:
        f.material_index = 0
    bm.normal_update()
    for f, want in faces:
        if f.normal.dot(want) < 0.0:
            f.normal_flip()
    bm.normal_update()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _add_portico(lid, fr, front, body_h, coll):
    """Front porch seated on the real front wall face: full-height brick block
    from the ground (z0) to the block top, 4 columns from the ground to the
    same top, 2 descending steps beyond. The wall v comes from the footprint
    polygon at u=0 (obb centre), so nothing floats in front of the wall."""
    brick = get_material('LmBrick', BRICK)
    white_stone = get_material('LmWhiteStone', WHITE_STONE)
    centre, u, v, ang, ext = fr['centre'], fr['u'], fr['v'], fr['angle'], fr['ext']
    z0 = 0.5
    por_h = body_h * 0.55
    raise_z = 1.2  # two 0.6 m steps
    v_wall = _wall_v(fr['pts_local'], 0.0, front)
    if v_wall is None:
        v_wall = ext[3] if front > 0 else ext[2]
    top = z0 + raise_z + por_h
    zc = 0.5 * (z0 + top)
    objs = []
    # porch block spans the ground (z0) .. top -> no open slot underneath
    objs.append(_box('Landmark_%s_portico' % lid, lid,
                     _wp(centre, u, v, 0.0, v_wall + front * 2.0, zc),
                     (8.0, 4.0, top - z0), brick, coll, ang))
    for du in (-3.0, -1.0, 1.0, 3.0):
        objs.append(_cyl('Landmark_%s_col' % lid, lid,
                         _wp(centre, u, v, du, v_wall + front * 4.2, zc),
                         0.5, top - z0, (0, 0, 1), white_stone, coll, 12))
    # two 2.0 m deep treads (4.0 .. 8.0 from the wall) -> whole porch/steps
    # reach stays within 8 m of the wall face
    for k, step_top in enumerate((z0 + raise_z, z0 + 0.6)):
        dv = v_wall + front * (5.0 + 2.0 * k)
        objs.append(_box('Landmark_%s_step' % lid, lid,
                         _wp(centre, u, v, 0.0, dv, step_top - 0.3),
                         (12.0, 2.0, 0.6), white_stone, coll, ang))
    return objs


def _make_hall(spec, coll):
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    ridge_deg = float(spec.get('ridge_deg', 0.0))
    floors = spec.get('floors', 2)
    body_h = max(floors, 2) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, ridge_deg, (18.0, 10.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    L, W, pts, ext = fr['L'], fr['W'], fr['pts'], fr['ext']
    brick = get_material('LmBrick', BRICK)
    roof_green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    white = get_material('LmWhite', WHITE, rough=0.6)
    objs = []
    z0 = 0.5
    body = _body_prism('Landmark_%s_body' % lid, lid, pts, z0, body_h, brick, coll)
    if body is not None:
        objs.append(body)
    # roof centred on the OBB centre (not the offset anchor_m), OBB size/angle
    ridge_k = 0.26 if lid != 'xingting' else 0.32
    objs.append(_hip_roof_obj('Landmark_%s_roof' % lid, lid, centre, ang,
                              L, W, z0 + body_h, 1.2, ridge_k, roof_green, coll))
    if lid != 'xingting':
        front = _front_sign(spec, anchor, v)
        if spec.get('portico', True):
            objs.extend(_add_portico(lid, fr, front, body_h, coll))
        u_min, u_max, v_min, v_max = ext
        band_len = (u_max - u_min) - 6.0
        if band_len > 0.0:
            zc = max(1.0, body_h - 2.2)
            u_c = 0.5 * (u_min + u_max)
            u0 = u_c - band_len / 2.0
            u1 = u_c + band_len / 2.0
            for s in (front, -front):
                vq = _wall_quantile(fr['pts_local'], u0, u1, s, 0.30)
                if vq is None:
                    vq = v_max if s > 0 else v_min
                # embed the band ~0.2 m inside the quantile wall line so it reads
                # as a window trim on the wall, not a floating strip.
                vw = vq - s * 0.2
                objs.append(_box('Landmark_%s_band' % lid, lid,
                                 _wp(centre, u, v, u_c, vw, zc),
                                 (band_len, 0.15, 0.8), white, coll, ang))
    return objs


def _make_clock(spec, coll):
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    body_h = spec.get('floors', 4) * 3.2 * 0.6
    bldg = _bldg_for(spec)
    brick = get_material('LmBrick', BRICK)
    roof_green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    white = get_material('LmWhite', WHITE, rough=0.5)
    bronze = get_material('LmBronze', BRONZE, rough=0.5, metal=0.3)
    objs = []
    z0 = 0.5
    pts = bldg.get('poly', []) if bldg is not None else _obb_rect(anchor, 0.0, 22.0, 22.0)
    if len(pts) >= 3:
        body = _body_prism('Landmark_%s_body' % lid, lid, pts, z0, body_h, brick, coll)
        if body is not None:
            objs.append(body)
    z_top = z0 + body_h
    # R12: 格兰堂 (333) 传统红砖绿瓦 — 主体加绿琉璃瓦四坡屋顶 (塔楼加高, 尖顶保留)
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 168.2)), (34.0, 28.0))
    objs.append(_hip_roof_obj('Landmark_%s_roof' % lid, lid, fr['centre'], fr['angle'],
                              fr['L'], fr['W'], z_top, 0.8, 0.18, roof_green, coll))
    tower_top = z_top + 8.0
    objs.append(_box('Landmark_%s_tower' % lid, lid, (anchor[0], anchor[1], z_top + 4.0),
                     (6.5, 6.5, 8.0), brick, coll, 0.0))
    # create_cone(segments=4) puts corners ON the axes (a diamond); rotate 45
    # deg so the 8x8 base is axis-aligned around the 6.5x6.5 tower.
    objs.append(_cone('Landmark_%s_spire' % lid, lid, (anchor[0], anchor[1], tower_top + 2.5),
                      8.0 / math.sqrt(2.0), 0.0, 5.0, roof_green, coll, segments=4, angle_deg=45.0))
    dz = tower_top - 2.5
    for axis in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        objs.append(_cyl('Landmark_%s_clock' % lid, lid,
                         (anchor[0] + axis[0] * 3.3, anchor[1] + axis[1] * 3.3, dz),
                         1.4, 0.2, axis, white, coll, 24))
    objs.append(_cyl('Landmark_%s_spike' % lid, lid,
                     (anchor[0], anchor[1], tower_top + 5.0 + 1.25),
                     0.15, 2.5, (0, 0, 1), bronze, coll, 8))
    return objs


def _make_modern(spec, coll):
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    ridge_deg = float(spec.get('ridge_deg', 0.0))
    body_h = spec.get('floors', 4) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, ridge_deg, (30.0, 18.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    L, W, pts, ext = fr['L'], fr['W'], fr['pts'], fr['ext']
    # R12: 503 永芳堂为红砖建筑 (材质按名字缓存, 红砖单独起名避免命中 LmModernWhite 的白墙)
    if lid == 'yongfang':
        wall = get_material('LmYongfangBrick', BRICK, rough=0.7)
    else:
        wall = get_material('LmModernWhite', MODERN_WHITE, rough=0.7)
    parapet = get_material('LmParapet', PARAPET_COL, rough=0.7)
    roof_gray = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    white_stone = get_material('LmWhiteStone', WHITE_STONE)
    objs = []
    z0 = 0.5
    body = poly_face_obj('Landmark_%s_body' % lid, pts, z0, body_h, wall, coll, mat_top=roof_gray)
    if body is not None:
        objs.append(_set_prop(body, lid))
    z_top = z0 + body_h
    par = _parapet_ring_obj('Landmark_%s_parapet' % lid, lid, pts, z_top,
                            PARAPET_EXPAND, PARAPET_H, PARAPET_TH, parapet, coll)
    if par is not None:
        objs.append(par)
    area = fr['bldg'].get('area', 0.0) if fr['bldg'] is not None else L * W
    if area > 1800.0:
        # setback tier sized from the footprint polygon's own local extents
        # (u/v ranges) inset ~5 m per side, so it stays inside L-shaped/concave
        # bodies instead of overhanging from the OBB size.
        u_min, u_max, v_min, v_max = ext
        tL = (u_max - u_min) - 10.0
        tW = (v_max - v_min) - 10.0
        if tL >= 6.0 and tW >= 6.0:
            u_c = 0.5 * (u_min + u_max)
            v_c = 0.5 * (v_min + v_max)
            objs.append(_box('Landmark_%s_setback' % lid, lid,
                             _wp(centre, u, v, u_c, v_c, z_top + 1.3),
                             (tL, tW, 2.6), wall, coll, ang))
            # 顶层退缩体量的屋面统一为灰白色 (R13: 永芳堂 503 屋顶为白色, 不是红砖色)
            objs.append(_box('Landmark_%s_setback_roof' % lid, lid,
                             _wp(centre, u, v, u_c, v_c, z_top + 2.6 + 0.16),
                             (tL - 0.5, tW - 0.5, 0.32), roof_gray, coll, ang))
    front = _front_sign(spec, anchor, v)
    v_min, v_max = ext[2], ext[3]
    v_wall = _wall_v(fr['pts_local'], 0.0, front)
    if v_wall is None:
        v_wall = v_max if front > 0 else v_min
    objs.append(_box('Landmark_%s_canopy' % lid, lid,
                     _wp(centre, u, v, 0.0, v_wall + front * 2.0, 5.0),
                     (10.0, 4.0, 0.4), roof_gray, coll, ang))
    sw = min(0.5 * (ext[1] - ext[0]), 14.0)
    # 4 treads of 2.0 m (0 .. 8.0 from the wall) -> steps stay within 8 m
    for k in range(4):
        top_z = z0 + (4 - k) * 0.4
        dv = v_wall + front * (1.0 + 2.0 * k)
        objs.append(_box('Landmark_%s_step' % lid, lid,
                         _wp(centre, u, v, 0.0, dv, top_z - 0.2),
                         (sw, 2.0, 0.4), white_stone, coll, ang))
    return objs


def _make_statue(spec, coll):
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    stone = get_material('LmStone', STONE, rough=0.8)
    bronze = get_material('LmBronze', BRONZE, rough=0.5, metal=0.3)
    objs = []
    z = 0.5
    for (sx, sh) in ((4.0, 0.8), (3.0, 1.0), (2.2, 1.2)):
        objs.append(_box('Landmark_%s_tier' % lid, lid, (anchor[0], anchor[1], z + sh / 2.0),
                         (sx, sx, sh), stone, coll, 0.0))
        z += sh
    objs.append(_box('Landmark_%s_pillar' % lid, lid, (anchor[0], anchor[1], z + 1.1),
                     (1.4, 1.4, 2.2), stone, coll, 0.0))
    z += 2.2
    objs.append(_cone('Landmark_%s_fig' % lid, lid, (anchor[0], anchor[1], z + 1.2),
                      0.75, 0.45, 2.4, bronze, coll, segments=8, angle_deg=0.0))
    z += 2.4
    objs.append(_sphere('Landmark_%s_head' % lid, lid, (anchor[0], anchor[1], z + 0.35),
                        0.35, bronze, coll))
    return objs


def _make_paifang(spec, coll):
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    ridge_deg = float(spec.get('ridge_deg', 0.0))
    note = spec.get('note', '') or ''
    # The archway spans along its local u axis. If the data note says the bar
    # is oriented N-S but ridge_deg is 0 (u along +X = E-W), rotate u by 90 deg.
    if 'N-S' in note or 'N–S' in note or 'N—S' in note:
        ridge_deg += 90.0
    u, v = _ridge_basis(ridge_deg)
    s = 0.7 if lid == 'yichou_paifang' else 1.0
    white_stone = get_material('LmWhiteStone', WHITE_STONE)
    roof_green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    objs = []
    z0 = 0.5

    def sa(pt, du):
        return (pt[0] + du * u[0], pt[1] + du * u[1])

    for du in (-6.0, -2.5, 2.5, 6.0):
        objs.append(_box('Landmark_%s_col' % lid, lid,
                         _wp(anchor, u, v, du * s, 0.0, z0 + 3.5 * s),
                         (0.7 * s, 0.7 * s, 7.0 * s), white_stone, coll, ridge_deg))
    for zc in (5.2, 6.4):
        objs.append(_box('Landmark_%s_beam' % lid, lid,
                         _wp(anchor, u, v, 0.0, 0.0, zc * s),
                         (12.7 * s, 0.6 * s, 0.6 * s), white_stone, coll, ridge_deg))
    # seats: side roofs on the lower beam top (5.2+0.3 = 5.5), mid roof on the
    # upper beam top (6.4+0.3 = 6.7) -> no floating gaps, no roof intersection
    # (mid soffit 6.7 > side ridge 5.5+0.45*2.0 = 6.4).
    objs.append(_hip_roof_obj('Landmark_%s_roof_mid' % lid, lid, anchor, ridge_deg,
                              6.3 * s, 2.0 * s, 6.7 * s, 0.4 * s, 0.6, roof_green, coll))
    for side in (1.0, -1.0):
        ca = sa(anchor, side * 4.25 * s)
        objs.append(_hip_roof_obj('Landmark_%s_roof_side' % lid, lid, ca, ridge_deg,
                                  4.6 * s, 2.0 * s, 5.5 * s, 0.3 * s, 0.45, roof_green, coll))
    return objs


# ---- R2 palette & builders: 博物馆 / 图书馆 / 惺亭 / 八角亭 / 东南西北门 ----
PAV_TILE = '#3D4F8A'      # 惺亭 蓝紫琉璃瓦
PAV_TILE2 = '#6A4E93'     # 八角亭 紫蓝琉璃瓦
PAV_RED = '#8E4A3A'       # 亭柱朱红 (仿木)
GATE_STONE = '#D9D2C3'    # 北门牌坊花岗岩
GATE_PLAQUE = '#EFE8D8'   # 牌坊/校门匾额底色


def _make_pavilion(spec, coll):
    """惺亭: 单檐八角攒尖顶钟亭 — 石台基 + 花岗岩栏板 + 8 朱红柱 + 蓝紫琉璃瓦攒尖顶 + 宝顶钟.
    平面圆心 (38.2, 108.5) 取自平面图上环形广场圆心 (原 anchor 用了带引道的环道多边形质心, 偏北约 10 m)."""
    lid = spec['id']
    cx, cy = tuple(spec['anchor_m'])
    tile = get_material('LmPavTile', PAV_TILE, rough=0.55)
    red = get_material('LmPavRed', PAV_RED, rough=0.7)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    bronze = get_material('LmBronze', BRONZE, rough=0.5, metal=0.3)
    white = get_material('LmWhite', WHITE, rough=0.6)
    objs = []
    objs.append(_cone('Landmark_%s_base1' % lid, lid, (cx, cy, 0.5 + 0.225),
                      5.4, 5.1, 0.45, stone, coll, segments=8, angle_deg=22.5))
    objs.append(_cone('Landmark_%s_base2' % lid, lid, (cx, cy, 0.95 + 0.20),
                      4.7, 4.55, 0.40, stone, coll, segments=8, angle_deg=22.5))
    z_plat = 1.35
    for k in range(8):  # 栏板立柱
        a = math.radians(22.5 + 45.0 * k)
        objs.append(_box('Landmark_%s_post%d' % (lid, k), lid,
                         (cx + 3.95 * math.cos(a), cy + 3.95 * math.sin(a), z_plat + 0.5),
                         (0.32, 0.32, 1.0), stone, coll, 0.0))
    for k in range(8):  # 栏板 (南侧留出入口)
        a0 = math.radians(22.5 + 45.0 * k)
        mid = a0 + math.radians(22.5)
        if abs(((math.degrees(mid) - 270.0 + 180.0) % 360.0) - 180.0) < 1.0:
            continue
        objs.append(_box('Landmark_%s_rail%d' % (lid, k), lid,
                         (cx + 3.65 * math.cos(mid), cy + 3.65 * math.sin(mid), z_plat + 0.42),
                         (2.7, 0.2, 0.6), stone, coll, math.degrees(mid) + 90.0))
    top_col = 5.75
    for k in range(8):
        a = math.radians(22.5 + 45.0 * k)
        objs.append(_cyl('Landmark_%s_col%d' % (lid, k), lid,
                         (cx + 2.95 * math.cos(a), cy + 2.95 * math.sin(a), 0.5 * (z_plat + top_col)),
                         0.24, top_col - z_plat, (0, 0, 1), red, coll, 12))
    objs.append(_cone('Landmark_%s_beam' % lid, lid, (cx, cy, top_col + 0.36),
                      3.35, 3.15, 0.72, red, coll, segments=8, angle_deg=22.5))
    objs.append(_box('Landmark_%s_plaque' % lid, lid, (cx, cy - 3.25, top_col + 0.36),
                     (2.0, 0.18, 0.66), white, coll, 0.0))
    z_eave = top_col + 0.72
    roof_h = 2.9
    objs.append(_cone('Landmark_%s_eave' % lid, lid, (cx, cy, z_eave + roof_h / 2.0),
                      5.1, 0.36, roof_h, tile, coll, segments=8, angle_deg=22.5))
    for k in range(8):  # 翼角起翘小饰
        a = math.radians(22.5 + 45.0 * k)
        objs.append(_cone('Landmark_%s_eaveup%d' % (lid, k), lid,
                          (cx + 4.95 * math.cos(a), cy + 4.95 * math.sin(a), z_eave + 0.14),
                          0.22, 0.0, 0.48, tile, coll, segments=4, angle_deg=22.5 + 45.0 * k))
    objs.append(_sphere('Landmark_%s_finial' % lid, lid,
                        (cx, cy, z_eave + roof_h + 0.26), 0.36, bronze, coll))
    return objs


def _make_bagua_pool(spec, coll):
    """八卦形水池 (岭南堂南侧): 黄色八角广场 + 蓝色八角水面 + 中央八角平台."""
    lid = spec['id']
    cx, cy = tuple(spec['anchor_m'])
    plaza = get_material('LmBaguaPlaza', '#D9C58E', rough=0.85)
    deck = get_material('LmBaguaDeck', '#C9A87E', rough=0.85)
    blue = get_material('LmPoolBlue', '#6FB7C4', rough=0.1)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    objs = []
    # 八角点：旋转 22.5° 让一条边朝正南北
    for nm, r, z, mat in (('plaza', 11.6, 0.62, plaza), ('rim', 9.6, 0.66, stone),
                          ('water', 9.0, 0.70, blue), ('deck', 5.1, 0.78, deck)):
        pts = [(cx + r * math.cos(math.radians(22.5 + 45.0 * k)),
                cy + r * math.sin(math.radians(22.5 + 45.0 * k))) for k in range(8)]
        o = _flat_lm_ngon('Landmark_%s_%s' % (lid, nm), lid, pts, z, mat, coll)
        if o is not None:
            objs.append(o)
    return objs


def _make_pavilion_oct2(spec, coll):
    """八角亭: 重檐攒尖顶亭阁 (1919) — 紫蓝琉璃瓦重檐 + 朱红柱 + 两檐间通花/窗带."""
    lid = spec['id']
    cx, cy = tuple(spec['anchor_m'])
    tile = get_material('LmPavPurple', PAV_TILE2, rough=0.55)
    red = get_material('LmPavRed2', PAV_RED, rough=0.7)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    white = get_material('LmPavDrum', '#E7E1D2', rough=0.7)
    bronze = get_material('LmBronze', BRONZE, rough=0.5, metal=0.3)
    objs = []
    objs.append(_cone('Landmark_%s_base1' % lid, lid, (cx, cy, 0.5 + 0.225),
                      4.9, 4.6, 0.45, stone, coll, segments=8, angle_deg=22.5))
    objs.append(_cone('Landmark_%s_base2' % lid, lid, (cx, cy, 0.95 + 0.20),
                      4.2, 4.05, 0.40, stone, coll, segments=8, angle_deg=22.5))
    z_plat = 1.35
    for k in range(8):
        a = math.radians(22.5 + 45.0 * k)
        objs.append(_cyl('Landmark_%s_col%d' % (lid, k), lid,
                         (cx + 2.7 * math.cos(a), cy + 2.7 * math.sin(a), 0.5 * (z_plat + 4.95)),
                         0.22, 4.95 - z_plat, (0, 0, 1), red, coll, 10))
    objs.append(_cone('Landmark_%s_beam' % lid, lid, (cx, cy, 4.95 + 0.35),
                      3.05, 2.9, 0.70, red, coll, segments=8, angle_deg=22.5))
    objs.append(_cone('Landmark_%s_eave1' % lid, lid, (cx, cy, 5.65 + 0.48),
                      4.55, 2.4, 0.96, tile, coll, segments=8, angle_deg=22.5))
    objs.append(_cone('Landmark_%s_drum' % lid, lid, (cx, cy, 6.61 + 0.32),
                      2.05, 2.05, 0.64, white, coll, segments=8, angle_deg=22.5))
    objs.append(_cone('Landmark_%s_eave2' % lid, lid, (cx, cy, 7.25 + 0.72),
                      2.95, 0.30, 1.45, tile, coll, segments=8, angle_deg=22.5))
    objs.append(_sphere('Landmark_%s_finial' % lid, lid, (cx, cy, 7.25 + 1.45 + 0.30),
                        0.34, bronze, coll))
    return objs


def _wing_roofs(lid, centre, u, v, ang, z_top, wings, green, coll, eave=0.55):
    """Place hip roofs on OBB wings given in the footprint's local (u,v) frame.
    wings: [(name, du, dv, L, W, ridge_deg, ridge_k)]"""
    out = []
    for nm, du, dv, L, W, a, rk in wings:
        cx, cy, _ = _wp(centre, u, v, du, dv, 0.0)
        out.append(_hip_roof_obj('Landmark_%s_%s' % (lid, nm), lid, (cx, cy), a,
                                 L, W, z_top + 0.02, eave, rk, green, coll))
    return out


# ---- R23: 图书馆 335 / 中山楼 474 的官方 2023 总平面图实测轮廓（米制局部系） -----------
# 局部系: 原点 = LIB_ORIGIN_M / ZSL_ORIGIN_M, 角度为 OBB 长轴方位 (deg CCW from +X),
# 用 obb_local_to_world 换算；多边形坐标由官方总平面图 (out/off_metric.py 校到米制)
# 的粉红掩膜量取并简化为干净直角轮廓。
LIB_ORIGIN_M = (188.0, 120.0)
LIB_ANGLE_DEG = -11.85        # 局部 +u ≈ 东偏南 12° (板楼长轴), +v ≈ 北偏东
# 图书馆 335 外轮廓（逆时针）
LIB_OUTLINE_L = [
    (17.5, 70.3), (-22.3, 70.3), (-22.3, 46.2), (-1.0, 46.2), (-1.0, 17.5),
    (-13.8, 17.5), (-13.8, 4.0), (-42.3, 4.0), (-42.3, -60.6), (-15.1, -60.6),
    (-15.1, -49.7), (29.4, -49.7), (29.4, -39.0), (33.2, -39.0), (33.2, -17.2),
    (41.9, -17.2), (41.9, 25.1), (33.6, 25.1), (33.6, 42.5), (17.6, 42.5),
    (17.6, 46.2), (25.3, 46.2), (25.3, 62.4), (17.5, 62.4),
]
LIB_COURT_L = (-15.4, -37.0, 24.0, -9.0)   # 中庭天井 u0, v0, u1, v1 (平面图上确有的内院)
# 实体分块：中庭四周条带 + 西南外凸 + 东侧台阶块/东翼 + 北半 5 块 (R25 简化: 原 5 条碎条合并为 A1/A2/B/C)
LIB_BLOCKS_L = [
    [(-42.3, -49.7), (-15.4, -49.7), (-15.4, 4.0), (-42.3, 4.0)],     # 西条带
    [(-15.4, -49.7), (24.0, -49.7), (24.0, -37.0), (-15.4, -37.0)],   # 中庭南条
    [(-15.4, -9.0), (24.0, -9.0), (24.0, 4.0), (-15.4, 4.0)],         # 中庭北条
    [(24.0, -49.7), (29.4, -49.7), (29.4, 4.0), (24.0, 4.0)],         # 中庭东条
    [(-42.3, -60.6), (-15.1, -60.6), (-15.1, -49.7), (-42.3, -49.7)], # 西南外凸
    [(29.4, -39.0), (33.2, -39.0), (33.2, -17.2), (29.4, -17.2)],     # 东侧台阶块
    [(29.4, -17.2), (41.9, -17.2), (41.9, 4.0), (29.4, 4.0)],         # 东翼南段
    [(-13.8, 4.0), (41.9, 4.0), (41.9, 17.5), (-13.8, 17.5)],         # 北半 A1 下部大块
    [(-1.0, 17.5), (41.9, 17.5), (41.9, 25.1), (-1.0, 25.1)],         # 北半 A2 横条
    [(-1.0, 25.1), (33.6, 25.1), (33.6, 42.5), (-1.0, 42.5)],         # 北半 B 上部大块
    [(-1.0, 42.5), (17.6, 42.5), (17.6, 46.2), (-1.0, 46.2)],         # 北半 C 连接条
    [(-22.3, 46.2), (17.5, 46.2), (17.5, 70.3), (-22.3, 70.3)],       # 北翼 D
    [(17.5, 46.2), (25.3, 46.2), (25.3, 62.4), (17.5, 62.4)],         # 东北附楼 E
]


def _outline_trim_boxes(prefix, lid, pts_w, z, h, th, mat, coll, inset=0.0):
    """沿外轮廓铺一圈细条盒（檐口压顶/腰线）。inset>0 向内收，<0 向外凸。
    内法线按多边形绕向自动判定 (CCW: 左法线; CW: 右法线)。"""
    objs = []
    n = len(pts_w)
    ccw = _poly_winding(pts_w) > 0.0
    for i in range(n):
        (x1, y1), (x2, y2) = pts_w[i], pts_w[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        seg = math.hypot(dx, dy)
        if seg < 0.05:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        nx, ny = (-dy / seg, dx / seg) if ccw else (dy / seg, -dx / seg)
        cx = 0.5 * (x1 + x2) + nx * (th * 0.5 + inset)
        cy = 0.5 * (y1 + y2) + ny * (th * 0.5 + inset)
        objs.append(_box('%s_%d' % (prefix, i), lid, (cx, cy, z), (seg + th, th, h), mat, coll, ang))
    return objs


def _poly_with_holes_solid(name, lid, outer_pts, hole_polys, z0, h, wall_mat, roof_mat, coll,
                           floor_mat=None, inner_mat=None):
    """R27: 挤出带洞多边形楼体 —— 外墙 + 屋顶三角化 (带洞, mathutils tessellate_polygon) +
    洞内壁 (朝洞心) + 洞底绿地 (z0+0.03)。洞须完全位于外轮廓内。"""
    from mathutils.geometry import tessellate_polygon
    outer = cleanup_poly(outer_pts)
    holes = [cleanup_poly(hp) for hp in hole_polys if len(hp) >= 3]
    bm = bmesh.new()
    slot_mats = []

    def use(m):
        if m not in slot_mats:
            slot_mats.append(m)
        return slot_mats.index(m)

    hints = []

    def face(vs, mat, want):
        f = bm.faces.new(tuple(vs))
        f.material_index = use(mat)
        hints.append((f, want))
        return f

    ccw = _poly_winding(outer) > 0.0
    zt = z0 + h
    n = len(outer)
    ob = [bm.verts.new((x, y, z0)) for (x, y) in outer]
    ot = [bm.verts.new((x, y, zt)) for (x, y) in outer]
    for i in range(n):
        j = (i + 1) % n
        ox, oy = _edge_outward(outer, i, j, ccw)
        face((ob[i], ob[j], ot[j], ot[i]), wall_mat, (ox, oy, 0.0))
    # 洞: 内壁 + 洞底; 洞环绕向取与外轮廓相反 (供 tessellate 作洞)
    holes_t = []
    for hp in holes:
        hb = [bm.verts.new((x, y, z0)) for (x, y) in hp]
        ht = [bm.verts.new((x, y, zt)) for (x, y) in hp]
        cxm = sum(p[0] for p in hp) / len(hp)
        cym = sum(p[1] for p in hp) / len(hp)
        nh = len(hp)
        for i in range(nh):
            j = (i + 1) % nh
            mxx = 0.5 * (hp[i][0] + hp[j][0])
            myy = 0.5 * (hp[i][1] + hp[j][1])
            face((hb[i], hb[j], ht[j], ht[i]), inner_mat or wall_mat, (cxm - mxx, cym - myy, 0.0))
        if floor_mat is not None:
            fb = [bm.verts.new((x, y, z0 + 0.14)) for (x, y) in hp]   # R29: 0.64 (原 0.53 贴地闪烁)
            face(fb, floor_mat, (0.0, 0.0, 1.0))
        hcw = _poly_winding(hp) > 0.0
        holes_t.append(list(reversed(hp)) if hcw == ccw else list(hp))
    # 屋顶: 三角化 (外环 + 各洞环)
    loops = [[Vector((x, y, 0.0)) for (x, y) in outer]]
    for hp in holes_t:
        loops.append([Vector((x, y, 0.0)) for (x, y) in hp])
    tris = tessellate_polygon(loops)
    allp = [p for loop in loops for p in loop]
    rv = {}
    for tri in tris:
        vs = []
        for idx in tri:
            if idx not in rv:
                rv[idx] = bm.verts.new((allp[idx].x, allp[idx].y, zt))
            vs.append(rv[idx])
        try:
            face(vs, roof_mat, (0.0, 0.0, 1.0))
        except ValueError:
            pass
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    for f, want in hints:
        if f.normal.dot(Vector(want)) < 0.0:
            f.normal_flip()
    bm.normal_update()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for m in slot_mats:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _make_library(spec, coll):
    """图书馆总馆 (335): 红砖 + 白色线脚 + 绿琉璃瓦坡屋顶的岭南红楼 (1982 现馆舍, 2004 扩建).
    R23 (调研 + 官方 2023 总平面图): 按实测轮廓重建:
      - 轮廓 LIB_OUTLINE_L，含南侧中庭天井（四块条带围合 + 北翼/连接体/东翼多边形）;
      - 红砖墙 + 每层白色腰线 + 白色檐口线 + 绿琉璃瓦四坡屋顶 (R24: 图书馆为绿瓦屋顶,
        各翼/条带逐块起四坡绿瓦顶; 早期 R23 误设为平屋面已改回);
      - 西立面主入口: 石质平台 + 宽台阶 + 玻璃门 + 出挑雨篷，入口上方为 2004 扩建的
        通高蓝绿玻璃幕墙中庭（白色竖梃/横档分格，高出屋面）;
      - 中庭内院: 绿地 + 十字步道。"""
    lid = spec['id']
    floors = spec.get('floors', 5)
    H = max(floors, 3) * 3.2 * 0.6
    z0 = 0.5
    z_top = z0 + H
    brick = get_material('LmBrick', BRICK)
    green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    white = get_material('LmWhite', WHITE, rough=0.6)
    cream = get_material('LmCream', LN_CREAM, rough=0.7)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    grass = get_material('LmCourtGrass', '#8FBF6B', rough=0.9)
    path = get_material('LmPathBeige', '#E8E0CC', rough=0.9)
    FR = {'c': LIB_ORIGIN_M, 'angle': LIB_ANGLE_DEG}

    def W(p):
        return obb_local_to_world(p, FR)

    objs = []

    def lbox(nm, u0, v0, u1, v1, zc, h, mat):
        cx, cy = W((0.5 * (u0 + u1), 0.5 * (v0 + v1)))
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid, (cx, cy, zc),
                         (abs(u1 - u0), abs(v1 - v0), h), mat, coll, LIB_ANGLE_DEG))

    for k, blk in enumerate(LIB_BLOCKS_L):
        o = poly_face_obj('Landmark_%s_body%d' % (lid, k), [W(p) for p in blk],
                          z0, H, brick, coll, mat_top=green)
        if o is not None:
            objs.append(_set_prop(o, lid))

    # ---- 绿琉璃瓦四坡屋顶 (R24; R25 北半简化为 6 块) ----
    # (name, 中心u, 中心v, L, W, 脊沿u?, ridge_k, eave)
    roof_specs = [
        ('roof_Wstrip', -28.85, -22.85, 53.7, 26.9, False, 0.14, 0.55),   # 西条带 (主块西翼)
        ('roof_Sstrip', 4.3, -43.35, 39.4, 12.7, True, 0.28, 0.45),       # 中庭南条
        ('roof_Nstrip', 4.3, -2.5, 39.4, 13.0, True, 0.28, 0.45),         # 中庭北条
        ('roof_Estrip', 26.7, -22.85, 53.7, 5.4, False, 0.45, 0.40),      # 中庭东条
        ('roof_SWext', -28.7, -55.15, 27.2, 10.9, True, 0.32, 0.50),      # 西南外凸
        ('roof_Estep', 31.3, -28.1, 21.8, 3.8, False, 0.45, 0.35),        # 东侧台阶块
        ('roof_Ewing', 35.65, -6.6, 21.2, 12.5, False, 0.30, 0.50),       # 东翼南段
        ('roof_A1', 14.05, 10.75, 55.7, 13.5, True, 0.26, 0.50),          # 北半 A1 下部大块
        ('roof_A2', 20.45, 21.3, 42.9, 7.6, True, 0.36, 0.40),            # 北半 A2 横条
        ('roof_B', 16.3, 33.8, 34.6, 17.4, True, 0.22, 0.50),             # 北半 B 上部大块
        ('roof_C', 8.3, 44.35, 18.6, 3.7, True, 0.45, 0.35),              # 北半 C 连接条
        ('roof_north', -2.4, 58.25, 39.8, 24.1, True, 0.16, 0.60),        # 北翼大屋顶
        ('roof_neannex', 21.4, 54.3, 16.2, 7.8, False, 0.35, 0.40),       # 东北附楼
    ]
    for nm, cu, cv, Lw, Ww, along_u, rk, ev in roof_specs:
        cx, cy = W((cu, cv))
        rd = LIB_ANGLE_DEG if along_u else LIB_ANGLE_DEG + 90.0
        objs.append(_hip_roof_obj('Landmark_%s_%s' % (lid, nm), lid, (cx, cy), rd,
                                  Lw, Ww, z_top + 0.02, ev, rk, green, coll))

    outline_w = [W(p) for p in LIB_OUTLINE_L]
    # 白色檐口压顶 + 首层上方米白腰带 + 各层白色窗台线
    objs += _outline_trim_boxes('Landmark_%s_cornice' % lid, lid, outline_w,
                                z_top + 0.12, 0.42, 0.44, white, coll, inset=-0.05)
    objs += _outline_trim_boxes('Landmark_%s_belt' % lid, lid, outline_w,
                                z0 + 2.15, 0.30, 0.30, cream, coll, inset=-0.06)
    for k in range(1, int(floors)):
        objs += _outline_trim_boxes('Landmark_%s_fl%d' % (lid, k), lid, outline_w,
                                    z0 + k * 1.92, 0.16, 0.20, white, coll, inset=-0.04)

    # ---- 西立面主入口 (位于主楼西墙 u=-42.3, v=-49..-33) ----
    vu0, vu1 = -49.0, -33.0
    lbox('plinth', -44.8, vu0, -42.3, vu1, z0 + 0.8, 1.6, stone)          # 入口平台 (顶 2.1)
    for k in range(3):                                                    # 3 级宽台阶
        top = 1.7 - 0.4 * k
        lbox('step%d' % k, -44.8 - 2.4 * (k + 1), vu0, -44.8 - 2.4 * k, vu1,
             0.5 * (z0 + top), top - z0, stone)
    lbox('door', -42.45, vu0 + 1.0, -42.15, vu1 - 1.0, 3.4, 2.6, glass)   # 入口玻璃门
    lbox('canopy', -45.6, vu0 - 0.5, -42.3, vu1 + 0.5, 4.75, 0.28, cream) # 出挑雨篷
    # 入口上方通高玻璃幕墙中庭 (高出屋面 1.3 m) + 白色竖梃/横档
    z_at0, z_at1 = 4.9, z_top + 1.3
    lbox('atrium', -42.42, vu0, -42.20, vu1, 0.5 * (z_at0 + z_at1), z_at1 - z_at0, glass)
    for j in range(5):
        vv = vu0 + (vu1 - vu0) * j / 4.0
        lbox('atrium_mul%d' % j, -42.58, vv - 0.18, -42.10, vv + 0.18,
             0.5 * (z_at0 + z_at1), z_at1 - z_at0 + 0.2, white)
    for j, zz in enumerate((6.4, 8.2, 10.0)):
        lbox('atrium_rail%d' % j, -42.56, vu0, -42.10, vu1, zz, 0.22, white)

    # ---- 中庭内院: 绿地 + 十字步道 ----
    cu0, cv0, cu1, cv1 = LIB_COURT_L
    court = [W((cu0, cv0)), W((cu1, cv0)), W((cu1, cv1)), W((cu0, cv1))]
    g = flat_ngon('Landmark_%s_court' % lid, court, z0 + 0.14, grass, coll)   # R29: 0.52->0.64
    if g is not None:
        objs.append(_set_prop(g, lid))
    muc, mvc = 0.5 * (cu0 + cu1), 0.5 * (cv0 + cv1)
    lbox('cpath_u', cu0, mvc - 0.9, cu1, mvc + 0.9, z0 + 0.15, 0.04, path)
    lbox('cpath_v', muc - 0.9, cv0, muc + 0.9, cv1, z0 + 0.15, 0.04, path)
    return objs


ZSL_ORIGIN_M = (-110.0, -265.0)
ZSL_ANGLE_DEG = -12.0         # 局部 +u ≈ 东偏南 12° (两翼长轴), +v ≈ 北偏东
# 中山楼 474 "E" 形平面 (开口朝西)，官方 2023 总平面图实测: (u0, v0, u1, v1)
ZSL_BARS_L = {
    'north': (-35.0, 16.5, 24.0, 29.3),    # 北翼 "中山楼" 59 x 12.8
    'spine': (6.5, -33.5, 24.0, 16.5),     # 东侧连接体 "474" 17.5 x 50
    'south': (-35.0, -33.0, 6.5, -12.0),   # 南翼 "USC" 41.5 x 21
    'bay': (24.0, -9.5, 29.3, 6.0),        # 东侧入口门厅凸出
}
ZSL_TOWER_L = (10.5, -2.75, 20.0, 6.75)    # 中轴钟塔 (9.5 x 9.5)，位于两翼之间的中轴


def _make_zhongshanlou(spec, coll):
    """中山楼 (474): 2002 年落成的行政办公楼 (曾宪梓捐建 1200 万, 1999 动工).
    外观据实拍: 橙红砖 + 白色层间腰线/竖向白梃窗格 + 白色压顶, 平屋顶;
    东侧连接体中部 (两翼中轴) 升起方形钟塔, 仿原中山大学大钟楼: 红砖塔身带白色腰线、
    顶部开口段四面白色钟面, 上置白色格栅圆筒冠。平面 "E" 形, 东侧门厅带台阶。"""
    lid = spec['id']
    floors = spec.get('floors', 5)
    H = max(floors, 3) * 3.2 * 0.6
    z0 = 0.5
    z_top = z0 + H
    wall = get_material('LmXuerenWall', XUEREN_RED, rough=0.75)
    white = get_material('LmWhite', WHITE, rough=0.6)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    dark = get_material('LmClockRim', '#4A4A48', rough=0.6)
    roof = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    FR = {'c': ZSL_ORIGIN_M, 'angle': ZSL_ANGLE_DEG}
    u_ax = (math.cos(math.radians(ZSL_ANGLE_DEG)),
            math.sin(math.radians(ZSL_ANGLE_DEG)), 0.0)
    v_ax = (-u_ax[1], u_ax[0], 0.0)

    def W(u, v):
        return obb_local_to_world((u, v), FR)

    objs = []

    def lbox(nm, u0, v0, u1, v1, zc, h, mat):
        cx, cy = W(0.5 * (u0 + u1), 0.5 * (v0 + v1))
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid, (cx, cy, zc),
                         (abs(u1 - u0), abs(v1 - v0), h), mat, coll, ZSL_ANGLE_DEG))

    # ---- 三段翼楼 + 东侧门厅: 红砖墙 + 平屋面 ----
    for nm, (u0, v0, u1, v1) in ZSL_BARS_L.items():
        pts = [W(u0, v0), W(u1, v0), W(u1, v1), W(u0, v1)]
        o = poly_face_obj('Landmark_%s_%s' % (lid, nm), pts, z0, H, wall, coll, mat_top=roof)
        if o is not None:
            objs.append(_set_prop(o, lid))
    # ---- 每层连续窗带 + 层间白色腰线 + 顶部白色压顶 + 竖向白梃 ----
    for nm, (u0, v0, u1, v1) in ZSL_BARS_L.items():
        for k in range(int(floors)):
            lbox('%s_win%d' % (nm, k), u0, v0, u1, v1, z0 + (k + 0.5) * 1.92, 1.00, glass)
        for k in range(1, int(floors)):
            lbox('%s_band%d' % (nm, k), u0, v0, u1, v1, z0 + k * 1.92, 0.30, white)
        lbox('%s_cap' % nm, u0 - 0.16, v0 - 0.16, u1 + 0.16, v1 + 0.16,
             z_top + 0.10, 0.44, white)
        # 竖向白梃 (两条长边每 ~4.6 m 一根)
        zm, hm = z0 + H / 2.0, H - 0.25
        if (u1 - u0) >= (v1 - v0):
            n = max(2, int(round((u1 - u0) / 4.6)))
            for j in range(1, n):
                uu = u0 + (u1 - u0) * j / n
                lbox('%s_mS%d' % (nm, j), uu - 0.15, v0 - 0.14, uu + 0.15, v0 + 0.04, zm, hm, white)
                lbox('%s_mN%d' % (nm, j), uu - 0.15, v1 - 0.04, uu + 0.15, v1 + 0.14, zm, hm, white)
        else:
            n = max(2, int(round((v1 - v0) / 4.6)))
            for j in range(1, n):
                vv = v0 + (v1 - v0) * j / n
                lbox('%s_mW%d' % (nm, j), u0 - 0.14, vv - 0.15, u0 + 0.04, vv + 0.15, zm, hm, white)
                lbox('%s_mE%d' % (nm, j), u1 - 0.04, vv - 0.15, u1 + 0.14, vv + 0.15, zm, hm, white)

    # ---- 东侧门厅台阶 (向东下行) ----
    bu0, bv0, bu1, bv1 = ZSL_BARS_L['bay']
    for k in range(4):
        top = 2.3 - 0.45 * k
        lbox('estep%d' % k, bu1 + 1.7 * k, bv0, bu1 + 1.7 * (k + 1), bv1,
             0.5 * (z0 + top), top - z0, stone)

    # ---- 中轴钟塔 ----
    tu0, tv0, tu1, tv1 = ZSL_TOWER_L
    tcx, tcy = W(0.5 * (tu0 + tu1), 0.5 * (tv0 + tv1))
    z_shaft = z0 + 8 * 1.92                 # 塔身顶 (8 层, 高出翼楼屋面 3 层)
    z_head = z_shaft + 3.0                  # 钟楼开口段顶
    z_clock = z_shaft + 1.85
    tpts = [W(tu0, tv0), W(tu1, tv0), W(tu1, tv1), W(tu0, tv1)]
    o = poly_face_obj('Landmark_%s_tower' % lid, tpts, z0, z_shaft - z0, wall, coll, mat_top=roof)
    if o is not None:
        objs.append(_set_prop(o, lid))
    for k in range(1, 9):                   # 塔身白色腰线
        lbox('tower_band%d' % k, tu0 - 0.12, tv0 - 0.12, tu1 + 0.12, tv1 + 0.12,
             z0 + k * 1.92, 0.28, white)
    # 塔身四面竖向白框长窗 (仿实拍: 每面中间一条通高窗带)
    tuc, tvc = 0.5 * (tu0 + tu1), 0.5 * (tv0 + tv1)
    zw0, zw1 = z0 + 0.9, z_shaft - 0.9
    zwc, zwh = 0.5 * (zw0 + zw1), zw1 - zw0
    lbox('tower_slotW_w', tu0 - 0.12, tvc - 1.05, tu0 + 0.04, tvc + 1.05, zwc, zwh, white)
    lbox('tower_slotW_g', tu0 - 0.17, tvc - 0.60, tu0 + 0.06, tvc + 0.60, zwc, zwh - 0.2, glass)
    lbox('tower_slotE_w', tu1 - 0.04, tvc - 1.05, tu1 + 0.12, tvc + 1.05, zwc, zwh, white)
    lbox('tower_slotE_g', tu1 - 0.06, tvc - 0.60, tu1 + 0.17, tvc + 0.60, zwc, zwh - 0.2, glass)
    lbox('tower_slotS_w', tuc - 1.05, tv0 - 0.12, tuc + 1.05, tv0 + 0.04, zwc, zwh, white)
    lbox('tower_slotS_g', tuc - 0.60, tv0 - 0.17, tuc + 0.60, tv0 + 0.06, zwc, zwh - 0.2, glass)
    lbox('tower_slotN_w', tuc - 1.05, tv1 - 0.04, tuc + 1.05, tv1 + 0.12, zwc, zwh, white)
    lbox('tower_slotN_g', tuc - 0.60, tv1 - 0.06, tuc + 0.60, tv1 + 0.17, zwc, zwh - 0.2, glass)
    # 顶部开口段: 四角砖墩 + 内缩玻璃核心 + 白色压顶
    cp = 1.6
    zc_h = 0.5 * (z_shaft + z_head)
    hh = z_head - z_shaft
    for iu, (a, b) in enumerate(((tu0, tu0 + cp), (tu1 - cp, tu1))):
        for iv, (c_, d_) in enumerate(((tv0, tv0 + cp), (tv1 - cp, tv1))):
            lbox('tower_pier%d%d' % (iu, iv), a, c_, b, d_, zc_h, hh, wall)
    lbox('tower_core', tu0 + cp, tv0 + cp, tu1 - cp, tv1 - cp, zc_h - 0.15, hh - 0.3, glass)
    lbox('tower_cap', tu0 - 0.25, tv0 - 0.25, tu1 + 0.25, tv1 + 0.25, z_head + 0.21, 0.42, white)
    # 四面白色钟面 (深色圈 + 白盘)
    faces = [
        ((tu0 + cp - 0.06, 0.5 * (tv0 + tv1)), u_ax, (-1.0, 0.0, 0.0)),
        ((tu1 - cp + 0.06, 0.5 * (tv0 + tv1)), u_ax, (1.0, 0.0, 0.0)),
        ((0.5 * (tu0 + tu1), tv0 + cp - 0.06), v_ax, (0.0, -1.0, 0.0)),
        ((0.5 * (tu0 + tu1), tv1 - cp + 0.06), v_ax, (0.0, 1.0, 0.0)),
    ]
    for k, ((uu, vv), ax, _sg) in enumerate(faces):
        wx, wy = W(uu, vv)
        objs.append(_cyl('Landmark_%s_clockrim%d' % (lid, k), lid, (wx, wy, z_clock),
                         1.55, 0.16, ax, dark, coll, 16))
        objs.append(_cyl('Landmark_%s_clock%d' % (lid, k), lid, (wx, wy, z_clock),
                         1.30, 0.26, ax, white, coll, 16))
    # 顶部白色格栅圆筒冠 (两级圆筒 + 小顶盖)
    z_c0 = z_head + 0.42
    objs.append(_cyl('Landmark_%s_crown0' % lid, lid, (tcx, tcy, z_c0 + 0.75),
                     3.45, 1.50, (0, 0, 1), white, coll, 16))
    objs.append(_cyl('Landmark_%s_crown1' % lid, lid, (tcx, tcy, z_c0 + 1.50 + 0.55),
                     2.55, 1.10, (0, 0, 1), white, coll, 16))
    objs.append(_cyl('Landmark_%s_crowncap' % lid, lid, (tcx, tcy, z_c0 + 2.60 + 0.09),
                     2.80, 0.18, (0, 0, 1), white, coll, 16))
    return objs


# R26: 博物馆 543 干净分块 (局部系 du=方位 168.09°≈W, dv=+90°≈S; 官方 2023 总平面图实测轮廓),
# 六块环绕矩形中庭 (官方图 I 形天井简化); 东翼长条面向八角亭广场.
MUS_LOCAL_BLOCKS = [   # (name, du0, du1, dv0, dv1)
    ('eastBar', 0.5, 21.6, -44.0, 57.2),    # 东翼长条 (面向八角亭广场, 入口在这面)
    ('northA', 21.6, 46.6, -33.7, -10.6),   # 北翼 (中庭北)
    ('northB', 21.6, 36.5, -44.0, -33.7),   # 北翼西端 (沿西北斜边收进)
    ('south', 21.6, 46.6, 20.8, 57.2),      # 南翼 (中庭南)
    ('westN', 46.6, 60.5, -10.6, 6.0),      # 西翼北段
    ('west', 46.6, 71.5, 6.0, 57.2),        # 西翼
]
MUS_COURT_L = (21.6, 46.6, -10.6, 20.8)     # 中庭 (du0, du1, dv0, dv1)


def _make_museum(spec, coll):
    """博物馆 (543) + 物理学院 (551), 两栋分开的红砖建筑.
    R26 (调研 + 官方 2023 总平面图): 543 博物馆/校史馆 (2019 动工, 2022 落成, 2024 年百年校庆开馆;
    地上 3 层 / 地下 2 层, 约 3.3 万 m²) 实拍为红砖绿瓦 + 底层拱券的康乐园风格:
      - 按官方实测轮廓分 6 块 (MUS_LOCAL_BLOCKS) 环绕矩形中庭 (原 I 形天井简化);
      - 每块起绿琉璃瓦四坡顶, 东翼分北/入口厅(略高)/南三段屋脊;
      - 红砖墙 + 白色檐口线/首层白腰带 + 东立面底层白柱廊 (拱券廊示意) + 东入口门楼
        (拱门、白框、匾额、独立绿瓦顶、门前台阶);
      - 原 R20 屋面上"贴"的假绿地/假天井去掉 (西侧小天井实为图面文字噪点); 不再做玻璃假幕墙.
    R20 的 551 物理学院 H 形红砖 + 绿瓦四坡顶保持不变."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 3)
    body_h = max(floors, 2) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 168.1)), (143.0, 112.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    brick = get_material('LmBrick', BRICK)
    green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    grass = get_material('LmCourtGrass', '#8FBF6B', rough=0.9)
    white = get_material('LmWhite', WHITE, rough=0.6)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    roof_gray = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    sign = get_material('LmMuseumSign', '#2E2A22', rough=0.5)
    polys = spec.get('polys') or {}
    arm_poly = polys.get('arm551')
    objs = []
    z0 = 0.5
    z_top = z0 + body_h

    def W(du, dv):
        return _fc(centre, u, v, du, dv, 0.0)[:2]

    def lbox(nm, du0, dv0, du1, dv1, zc, h, mat):
        cx, cy, _ = _fc(centre, u, v, 0.5 * (du0 + du1), 0.5 * (dv0 + dv1), zc)
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid, (cx, cy, zc),
                         (abs(du1 - du0), abs(dv1 - dv0), h), mat, coll, ang))

    # ---- 543 博物馆本体: 6 块红砖体量 + 白色线脚 ----
    for nm, du0, du1, dv0, dv1 in MUS_LOCAL_BLOCKS:
        pts = [W(du0, dv0), W(du1, dv0), W(du1, dv1), W(du0, dv1)]
        o = poly_face_obj('Landmark_%s_%s' % (lid, nm), pts, z0, body_h, brick, coll, mat_top=roof_gray)
        if o is not None:
            objs.append(_set_prop(o, lid))
        lbox(nm + '_corn', du0 - 0.16, dv0 - 0.16, du1 + 0.16, dv1 + 0.16, z_top + 0.02, 0.34, white)
        lbox(nm + '_belt', du0 - 0.10, dv0 - 0.10, du1 + 0.10, dv1 + 0.10, z0 + 2.35, 0.26, white)
    # ---- 绿琉璃瓦四坡屋顶 (东翼分三段, 中段入口厅略高) ----
    roof_specs = [
        # (name, cu, cv, L 沿脊, W, 脊沿u?, ridge_k, eave)
        ('roof_eN', 11.05, -27.3, 33.4, 21.1, False, 0.15, 0.55),
        ('roof_eC', 11.05, 5.1, 31.4, 21.1, False, 0.17, 0.55),
        ('roof_eS', 11.05, 39.0, 36.4, 21.1, False, 0.15, 0.55),
        ('roof_nA', 34.1, -22.15, 25.0, 23.1, True, 0.14, 0.55),
        ('roof_nB', 29.05, -38.85, 14.9, 10.3, True, 0.30, 0.45),
        ('roof_S', 34.1, 39.0, 36.4, 25.0, False, 0.13, 0.55),
        ('roof_wN', 53.55, -2.3, 16.6, 13.9, False, 0.22, 0.45),
        ('roof_W', 59.05, 31.6, 51.2, 24.9, False, 0.12, 0.55),
    ]
    for nm, cu, cv, Lw, Ww, along_u, rk, ev in roof_specs:
        cx, cy = W(cu, cv)
        rd = ang if along_u else ang + 90.0
        objs.append(_hip_roof_obj('Landmark_%s_%s' % (lid, nm), lid, (cx, cy), rd,
                                  Lw, Ww, z_top + 0.26, ev, rk, green, coll))

    # ---- 东立面 (du=0.5 面): 底层白柱廊 (拱券廊示意) ----
    # 深色窗洞带 (门楼两侧) + 白色壁柱
    lbox('arc_glassN', 0.40, -43.4, 0.57, -1.6, z0 + 1.5, 2.4, glass)
    lbox('arc_glassS', 0.40, 12.6, 0.57, 56.6, z0 + 1.5, 2.4, glass)
    for k in range(12):
        vv = -40.8 + 5.0 * k
        if -2.4 < vv < 14.0:
            continue
        lbox('arc_col%d' % k, 0.06, vv - 0.45, 0.56, vv + 0.45, z0 + 2.3, 4.6, white)
    # ---- 东入口门楼 (中轴 dv 0..11, 朝八角亭广场) ----
    z_gate = z_top + 0.75
    lbox('gate_body', -2.2, -1.0, 0.5, 12.0, 0.5 * (z0 + z_gate), z_gate - z0, brick)
    lbox('gate_glass', -2.34, 1.2, -2.12, 9.8, z0 + 2.1, 3.2, glass)
    lbox('gate_band', -2.40, 0.2, -2.02, 10.8, z0 + 4.0, 0.45, white)
    lbox('gate_plaque', -2.46, 3.2, -2.20, 8.0, z0 + 4.9, 0.95, sign)
    lbox('gate_colW', -2.42, 0.2, -2.05, 1.2, z0 + 1.9, 3.8, white)
    lbox('gate_colE', -2.42, 9.8, -2.05, 10.8, z0 + 1.9, 3.8, white)
    lbox('gstep0', -3.4, 0.2, -2.2, 10.8, z0 + 0.4, 0.8, stone)
    lbox('gstep1', -4.6, 0.2, -3.4, 10.8, z0 + 0.2, 0.4, stone)
    gx, gy = W(-0.85, 5.5)
    objs.append(_hip_roof_obj('Landmark_%s_roof_gate' % lid, lid, (gx, gy), ang + 90.0,
                              13.0, 6.7, z_gate + 0.08, 0.45, 0.40, green, coll))

    # ---- 中庭: 绿地 ----
    cu0, cu1, cv0, cv1 = MUS_COURT_L
    g = _flat_lm_ngon('Landmark_%s_court' % lid, lid,
                      [W(cu0, cv0), W(cu1, cv0), W(cu1, cv1), W(cu0, cv1)],
                      z0 + 0.14, grass, coll)   # R29: 0.52->0.64
    if g is not None:
        objs.append(g)

    # ---- 551 物理学院: 红砖 + 绿瓦四坡屋顶 (保持不变) ----
    if arm_poly:
        arm = poly_face_obj('Landmark_%s_arm551' % lid, arm_poly, z0, body_h, brick, coll, mat_top=roof_gray)
        if arm is not None:
            objs.append(_set_prop(arm, lid))
        deg, Lw, Ww, acx, acy = _metric_min_area_rect(arm_poly)
        objs.append(_hip_roof_obj('Landmark_%s_arm551' % lid + '_roof', lid, (acx, acy), deg,
                                  Lw, Ww, z_top, 0.5, 0.26, green, coll))
    return objs


def _make_gate_main(spec, coll):
    """南门 (正门): 三间四柱红砖绿瓦牌楼 + 白石匾额 + 两侧门房翼墙."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    ang = float(spec.get('ridge_deg', 0.0))
    u, v = _ridge_basis(ang)
    brick = get_material('LmBrick', BRICK)
    green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    white = get_material('LmWhite', WHITE, rough=0.6)
    plaque = get_material('LmGatePlaque', GATE_PLAQUE, rough=0.6)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    objs = []
    z0 = 0.5
    piers = [(-9.2, 6.1), (-3.5, 7.5), (3.5, 7.5), (9.2, 6.1)]
    for k, (du, h) in enumerate(piers):
        objs.append(_box('Landmark_%s_pier%d' % (lid, k), lid,
                         _wp(anchor, u, v, du, 0.0, z0 + h / 2.0), (1.5, 1.5, h), brick, coll, ang))
        objs.append(_box('Landmark_%s_piercap%d' % (lid, k), lid,
                         _wp(anchor, u, v, du, 0.0, z0 + h + 0.12), (1.8, 1.8, 0.24), stone, coll, ang))
    # 中央额枋 + 匾额 (南北两面) + 绿瓦歇山
    zb = 6.55
    objs.append(_box('Landmark_%s_beamC' % lid, lid, _wp(anchor, u, v, 0.0, 0.0, zb + 0.55),
                     (8.4, 1.7, 1.1), brick, coll, ang))
    objs.append(_box('Landmark_%s_plaque' % lid, lid, _wp(anchor, u, v, 0.0, 0.0, zb + 0.55),
                     (4.4, 1.95, 1.0), plaque, coll, ang))
    cx, cy, _ = _wp(anchor, u, v, 0.0, 0.0, 0.0)
    objs.append(_hip_roof_obj('Landmark_%s_roofC' % lid, lid, (cx, cy), ang,
                              9.6, 3.4, zb + 1.12, 0.9, 0.52, green, coll))
    # 两侧次间: 额枋 + 绿瓦顶
    for sgn, nm in ((1.0, 'R'), (-1.0, 'L')):
        du = sgn * 6.35
        zs = 5.05
        objs.append(_box('Landmark_%s_beam%s' % (lid, nm), lid, _wp(anchor, u, v, du, 0.0, zs + 0.45),
                         (5.6, 1.5, 0.9), brick, coll, ang))
        cx2, cy2, _ = _wp(anchor, u, v, du, 0.0, 0.0)
        objs.append(_hip_roof_obj('Landmark_%s_roof%s' % (lid, nm), lid, (cx2, cy2), ang,
                                  6.2, 3.0, zs + 0.92, 0.8, 0.5, green, coll))
    # 两侧门房翼墙
    for sgn, nm in ((1.0, 'WR'), (-1.0, 'WL')):
        du = sgn * 14.3
        objs.append(_box('Landmark_%s_wing%s' % (lid, nm), lid, _wp(anchor, u, v, du, 0.0, z0 + 1.05),
                         (4.6, 2.0, 2.1), brick, coll, ang))
        cx3, cy3, _ = _wp(anchor, u, v, du, 0.0, 0.0)
        objs.append(_hip_roof_obj('Landmark_%s_wingroof%s' % (lid, nm), lid, (cx3, cy3), ang,
                                  5.4, 2.7, z0 + 2.12, 0.45, 0.45, green, coll))
    return objs


def _make_gate_side(spec, coll):
    """东门 / 西门: 紧凑型三间红砖绿瓦校门 + 白石匾额 + 两侧翼墙."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    ang = float(spec.get('ridge_deg', 0.0))
    u, v = _ridge_basis(ang)
    brick = get_material('LmBrick', BRICK)
    green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    plaque = get_material('LmGatePlaque', GATE_PLAQUE, rough=0.6)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    objs = []
    z0 = 0.5
    piers = [(-6.6, 5.3), (-2.6, 6.3), (2.6, 6.3), (6.6, 5.3)]
    for k, (du, h) in enumerate(piers):
        objs.append(_box('Landmark_%s_pier%d' % (lid, k), lid,
                         _wp(anchor, u, v, du, 0.0, z0 + h / 2.0), (1.3, 1.3, h), brick, coll, ang))
        objs.append(_box('Landmark_%s_piercap%d' % (lid, k), lid,
                         _wp(anchor, u, v, du, 0.0, z0 + h + 0.10), (1.55, 1.55, 0.2), stone, coll, ang))
    zb = 5.45
    objs.append(_box('Landmark_%s_beamC' % lid, lid, _wp(anchor, u, v, 0.0, 0.0, zb + 0.45),
                     (6.2, 1.5, 0.9), brick, coll, ang))
    objs.append(_box('Landmark_%s_plaque' % lid, lid, _wp(anchor, u, v, 0.0, 0.0, zb + 0.45),
                     (3.4, 1.72, 0.82), plaque, coll, ang))
    cx, cy, _ = _wp(anchor, u, v, 0.0, 0.0, 0.0)
    objs.append(_hip_roof_obj('Landmark_%s_roofC' % lid, lid, (cx, cy), ang,
                              7.6, 3.0, zb + 0.92, 0.75, 0.5, green, coll))
    for sgn, nm in ((1.0, 'R'), (-1.0, 'L')):
        du = sgn * 4.6
        zs = 4.4
        objs.append(_box('Landmark_%s_beam%s' % (lid, nm), lid, _wp(anchor, u, v, du, 0.0, zs + 0.36),
                         (3.6, 1.3, 0.72), brick, coll, ang))
        cx2, cy2, _ = _wp(anchor, u, v, du, 0.0, 0.0)
        objs.append(_hip_roof_obj('Landmark_%s_roof%s' % (lid, nm), lid, (cx2, cy2), ang,
                                  4.6, 2.6, zs + 0.74, 0.65, 0.48, green, coll))
    for sgn, nm in ((1.0, 'WR'), (-1.0, 'WL')):
        du = sgn * 9.2
        objs.append(_box('Landmark_%s_wing%s' % (lid, nm), lid, _wp(anchor, u, v, du, 0.0, z0 + 0.9),
                         (3.8, 1.8, 1.8), brick, coll, ang))
        cx3, cy3, _ = _wp(anchor, u, v, du, 0.0, 0.0)
        objs.append(_hip_roof_obj('Landmark_%s_wingroof%s' % (lid, nm), lid, (cx3, cy3), ang,
                                  4.6, 2.4, z0 + 1.82, 0.4, 0.45, green, coll))
    return objs


def _make_north_gate(spec, coll):
    """北门牌坊: 2001 年仿石牌老牌坊的花岗岩六柱五间冲天式牌坊 (两排柱, 无瓦顶)."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    ang = float(spec.get('ridge_deg', 0.0))
    u, v = _ridge_basis(ang)
    stone = get_material('LmGateStone', GATE_STONE, rough=0.8)
    plaque = get_material('LmGatePlaque', GATE_PLAQUE, rough=0.6)
    objs = []
    z0 = 0.5
    col_h = 10.2
    cols_u = (-11.4, -7.2, -3.0, 3.0, 7.2, 11.4)
    for side, dv in (('F', 1.55), ('B', -1.55)):
        for k, du in enumerate(cols_u):
            objs.append(_box('Landmark_%s_col_%s%d' % (lid, side, k), lid,
                             _wp(anchor, u, v, du, dv, z0 + col_h / 2.0),
                             (1.15, 1.15, col_h), stone, coll, ang))
            p = _wp(anchor, u, v, du, dv, z0 + col_h + 0.42)
            objs.append(_sphere('Landmark_%s_bud_%s%d' % (lid, side, k), lid,
                                (p[0], p[1], p[2]), 0.5, stone, coll))
            objs.append(_cone('Landmark_%s_cap_%s%d' % (lid, side, k), lid,
                              (p[0], p[1], z0 + col_h + 0.12), 0.66, 0.36, 0.3,
                              stone, coll, segments=8, angle_deg=ang))
    # 横向额枋: 顶部通长石梁 + 两翼较低石梁 + 中央匾额
    objs.append(_box('Landmark_%s_beam_top' % lid, lid, _wp(anchor, u, v, 0.0, 0.0, z0 + 7.85),
                     (25.9, 2.2, 1.5), stone, coll, ang))
    objs.append(_box('Landmark_%s_plaque' % lid, lid, _wp(anchor, u, v, 0.0, 0.0, z0 + 7.85),
                     (4.6, 2.46, 1.15), plaque, coll, ang))
    for sgn, nm in ((1.0, 'R'), (-1.0, 'L')):
        objs.append(_box('Landmark_%s_beam_%s' % (lid, nm), lid,
                         _wp(anchor, u, v, sgn * 7.2, 0.0, z0 + 6.35),
                         (9.4, 1.9, 1.05), stone, coll, ang))
    return objs


# ---- R4 builders: 岭南学院建筑群（北门）与生命科学楼群 -------------------------
LN_CREAM = '#EDE4D3'      # 岭南学院综合体 浅色石材墙
LN_GLASS = '#3E7F92'      # 蓝绿玻璃幕墙
XUEREN_RED = '#BE5A41'    # 学人馆 橙红外墙
WSD_WALL = '#F1EADB'      # 伍舜德图书馆 米白墙
CREAM_BAND = '#EADFC8'    # 生命科学楼 浅色腰线


def _fc(centre, u, v, du, dv, z):
    return (centre[0] + du * u[0] + dv * v[0],
            centre[1] + du * u[1] + dv * v[1], z)


def _circle_pts(cx, cy, r, seg=20):
    return [(cx + r * math.cos(2.0 * math.pi * k / seg),
             cy + r * math.sin(2.0 * math.pi * k / seg)) for k in range(seg)]


def _flat_lm_ngon(name, lid, pts, z, mat, coll):
    obj = flat_ngon(name, pts, z, mat, coll)
    if obj is not None:
        _set_prop(obj, lid)
    return obj


# R25: 岭南学院综合体 (394 叶葆定堂 / 392 黄铭衍堂 / 林护堂 / 黄传经堂) —
# 官方 2023 总平面图实测的干净分块 (局部系 du=+W, dv=+S)，环绕 L 形中庭内院。
LN_BLOCKS_L = [   # (name, du0, du1, dv0, dv1)
    ('wingN', -13.2, 23.4, -34.9, -18.2),   # 394 叶葆定堂 (北翼, 北面通高玻璃幕墙)
    ('nband', -43.8, -13.2, -25.8, -10.3),  # 黄传经堂北段
    ('nring', -13.2, 44.5, -18.2, -10.3),   # 北侧连接条
    ('eWing', -43.8, -25.3, -10.3, 6.8),    # 黄传经堂主体 (东翼)
    ('midE', -28.4, 6.0, 6.8, 25.8),        # 392 黄铭衍堂 (中南块)
    ('wWing', 30.0, 44.5, -10.3, 35.0),     # 林护堂 (西长翼, 西面红砖门楼)
    ('sWing', -8.0, 30.0, 25.8, 35.0),      # 392 黄铭衍堂 (南翼)
]
LN_COURT_L = [(-25.3, 6.0, -10.3, 6.8), (6.0, 30.0, -10.3, 25.8)]  # 中庭内院 L 形 (两块)
LN_POOL_L = (17.2, 6.7)   # 内院圆形水池圆心 (官方图校正)


def _make_ln_complex(spec, coll):
    """岭南学院综合体 (394 叶葆定堂 / 392 黄铭衍堂 / 林护堂 / 黄传经堂):
    浅色石材/白瓷砖墙 + 蓝绿玻璃窗带, 5 层; 中庭 L 形内院 + 圆形水池.
    R25 (调研 + 官方 2023 总平面图):
      - 按实测轮廓分为 7 块 (LN_BLOCKS_L) 环绕 L 形内院;
      - 394 叶葆定堂北立面: 通高蓝玻璃幕墙 (白色竖梃/横档) + 两侧白色阶梯墩 + 北入口台阶雨篷;
      - 林护堂西立面: 红砖门楼 + 深红匾额;
      - 每层蓝绿玻璃窗带 + 竖向白梃 + 白色压顶, 平屋面; 内院水池圆心校正为 (17.2, 6.7)."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 168.6)), (88.0, 70.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    wall = get_material('LmLnWall', LN_CREAM, rough=0.7)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    roof = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    white = get_material('LmWhite', WHITE, rough=0.6)
    brick = get_material('LmBrick', BRICK)
    sign = get_material('LmSignRed', '#8E3B32', rough=0.6)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    blue = get_material('LmPoolBlue', '#6FB7C4', rough=0.1)
    green = get_material('LmCourtGrass', '#8FBF6B', rough=0.9)
    floors = spec.get('floors', 5)
    H = max(floors, 3) * 3.2 * 0.6
    z0 = 0.5
    z_top = z0 + H
    objs = []

    def W(du, dv):
        return _fc(centre, u, v, du, dv, 0.0)[:2]

    def lbox(nm, du0, dv0, du1, dv1, zc, h, mat):
        cx, cy, _ = _fc(centre, u, v, 0.5 * (du0 + du1), 0.5 * (dv0 + dv1), zc)
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid, (cx, cy, zc),
                         (abs(du1 - du0), abs(dv1 - dv0), h), mat, coll, ang))

    for nm, du0, du1, dv0, dv1 in LN_BLOCKS_L:
        pts = [W(du0, dv0), W(du1, dv0), W(du1, dv1), W(du0, dv1)]
        o = poly_face_obj('Landmark_%s_%s' % (lid, nm), pts, z0, H, wall, coll, mat_top=roof)
        if o is not None:
            objs.append(_set_prop(o, lid))
        # 白色压顶 + 每层蓝绿玻璃窗带 + 竖向白梃
        lbox(nm + '_cap', du0 - 0.18, dv0 - 0.18, du1 + 0.18, dv1 + 0.18, z_top + 0.14, 0.34, white)
        for k in range(int(floors)):
            lbox('%s_win%d' % (nm, k), du0 - 0.06, dv0 - 0.06, du1 + 0.06, dv1 + 0.06,
                 z0 + (k + 0.5) * 1.92, 0.95, glass)
        zm, hm = z0 + H / 2.0, H - 0.3
        if (du1 - du0) >= (dv1 - dv0):
            n = max(2, int(round((du1 - du0) / 5.0)))
            for j in range(1, n):
                uu = du0 + (du1 - du0) * j / n
                lbox('%s_mS%d' % (nm, j), uu - 0.16, dv0 - 0.16, uu + 0.16, dv0, zm, hm, white)
                lbox('%s_mN%d' % (nm, j), uu - 0.16, dv1, uu + 0.16, dv1 + 0.16, zm, hm, white)
        else:
            n = max(2, int(round((dv1 - dv0) / 5.0)))
            for j in range(1, n):
                vv = dv0 + (dv1 - dv0) * j / n
                lbox('%s_mE%d' % (nm, j), du0 - 0.16, vv - 0.16, du0, vv + 0.16, zm, hm, white)
                lbox('%s_mW%d' % (nm, j), du1, vv - 0.16, du1 + 0.16, vv + 0.16, zm, hm, white)

    # ---- 394 叶葆定堂北立面: 通高玻璃幕墙 + 白色阶梯墩 + 北入口 ----
    cu0, cu1 = -8.0, 18.5                     # 幕墙 (du 范围), 北面 dv=-34.9
    cz0, cz1 = z0 + 1.7, z_top + 0.55
    lbox('curt_glass', cu0, -35.14, cu1, -34.84, 0.5 * (cz0 + cz1), cz1 - cz0, glass)
    for j in range(7):                         # 白色竖梃
        uu = cu0 + (cu1 - cu0) * j / 6.0
        lbox('curt_mul%d' % j, uu - 0.18, -35.30, uu + 0.18, -34.80,
             0.5 * (cz0 + cz1), cz1 - cz0 + 0.2, white)
    for j, zz in enumerate((z0 + 3.84, z0 + 5.76, z0 + 7.68)):   # 横档
        lbox('curt_rail%d' % j, cu0, -35.28, cu1, -34.80, zz, 0.22, white)
    lbox('curt_pierW', -13.2, -35.20, -8.0, -34.75, 0.5 * (z0 + z_top + 0.85), z_top + 0.85 - z0, white)
    lbox('curt_pierE', 18.5, -35.20, 23.4, -34.75, 0.5 * (z0 + z_top + 0.85), z_top + 0.85 - z0, white)
    # 北入口: 平台 + 2 级台阶 + 玻璃门 + 雨篷
    lbox('ent_plat', -0.5, -37.0, 12.0, -34.9, z0 + 0.5, 1.0, stone)
    lbox('ent_step0', -0.5, -39.2, 12.0, -37.0, z0 + 0.3, 0.6, stone)
    lbox('ent_step1', -0.5, -41.4, 12.0, -39.2, z0 + 0.1, 0.2, stone)
    lbox('ent_door', 0.8, -35.05, 10.5, -34.83, 2.55, 2.1, glass)
    lbox('ent_canopy', -0.6, -36.8, 12.1, -34.8, 3.85, 0.3, white)

    # ---- 林护堂西立面红砖门楼 (西面 du=44.5, dv 1.5..10.5) ----
    lbox('port_p1', 44.5, 1.5, 45.1, 3.2, z0 + 2.8, 5.6, brick)
    lbox('port_p2', 44.5, 8.8, 45.1, 10.5, z0 + 2.8, 5.6, brick)
    lbox('port_lint', 44.5, 1.5, 45.15, 10.5, z0 + 6.3, 1.6, brick)
    lbox('port_sign', 45.15, 2.6, 45.30, 9.4, z0 + 6.35, 1.0, sign)
    lbox('port_door', 44.55, 3.4, 44.75, 8.6, z0 + 2.2, 4.4, glass)

    # ---- 中庭内院: 绿地 (L 形两块) + 圆形水池 ----
    for k, (du0, du1, dv0, dv1) in enumerate(LN_COURT_L):
        g = _flat_lm_ngon('Landmark_%s_court%d' % (lid, k), lid,
                          [W(du0, dv0), W(du1, dv0), W(du1, dv1), W(du0, dv1)],
                          z0 + 0.14, green, coll)   # R29: 0.52->0.64
        if g is not None:
            objs.append(g)
    px, py = W(*LN_POOL_L)
    _flat_lm_ngon('Landmark_%s_poolrim' % lid, lid, _circle_pts(px, py, 4.2), 0.66, stone, coll)
    _flat_lm_ngon('Landmark_%s_pool' % lid, lid, _circle_pts(px, py, 3.2), 0.70, blue, coll)
    return objs


def _make_ln_brick(spec, coll):
    """伍沾德堂 / 岭南行政中心 (586): 红砖墙 + 浅色石腰线 + 白石柱廊入口 的 4 层红楼."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 4)
    H = max(floors, 3) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 78.5)), (40.0, 27.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    brick = get_material('LmBrick', BRICK)
    cream = get_material('LmCreamBand', CREAM_BAND, rough=0.7)
    roof = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    parapet = get_material('LmParapet', PARAPET_COL, rough=0.7)
    objs = []
    z0 = 0.5
    z_top = z0 + H
    body = poly_face_obj('Landmark_%s_body' % lid, fr['pts'], z0, H, brick, coll, mat_top=roof)
    if body is not None:
        objs.append(_set_prop(body, lid))
    par = _parapet_ring_obj('Landmark_%s_parapet' % lid, lid, fr['pts'], z_top,
                            PARAPET_EXPAND, PARAPET_H * 0.8, PARAPET_TH, parapet, coll)
    if par is not None:
        objs.append(par)
    L, W = fr['L'], fr['W']
    for k, zc in enumerate((z0 + H * 0.34, z0 + H * 0.68)):
        objs.append(_box('Landmark_%s_band%d' % (lid, k), lid,
                         _fc(centre, u, v, 0.0, 0.0, zc), (L + 0.5, W + 0.5, 0.42),
                         cream, coll, ang))
    front = _front_sign(spec, anchor, v)
    objs.extend(_add_portico(lid, fr, front, H, coll))
    return objs


# 学人馆 588 干净外轮廓（R22）：按平面地图粉红掩膜逐行/逐列量取的实测轮廓（米制）——
# 南窄北宽的梯形板楼 + 东侧入口门厅小凸出；原提取多边形上的锯齿凹口与"天井"并不存在。
XUEREN_FOOTPRINT_M = [
    (62.2, 636.0), (96.8, 636.3),          # 北边
    (96.2, 627.0), (102.3, 625.5),         # 东侧入口门厅凸出
    (102.3, 593.5), (95.7, 591.5),         # 回到主楼东边
    (82.7, 521.5),                         # 南端东角
    (62.2, 527.0),                         # 南端西角
]


def _make_xueren(spec, coll):
    """学人馆 / 科技文化交流中心 (588): 15 层现代高层酒店 (实高约 67 m, 压缩后 15×1.92=28.8 m).
    整栋统一为橙红砖立面 + 每两层一道水平窗带 + 一层通高玻璃门厅 + 白色压顶。
    R22: 改用平面图实测的干净梯形轮廓整体挤出，移除原提取多边形的锯齿/伪"天井"
    与北端 373 多边形凸起 —— 整栋一个体量、一种做法。"""
    lid = spec['id']
    floors = spec.get('floors', 15)
    H = max(floors, 6) * 3.2 * 0.6
    pts = XUEREN_FOOTPRINT_M
    wall = get_material('LmXuerenWall', XUEREN_RED, rough=0.75)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    roof = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    white = get_material('LmWhite', WHITE, rough=0.6)
    z0 = 0.5
    z_top = z0 + H
    objs = []

    def scaled(poly, f):
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        return [(cx + (x - cx) * f, cy + (y - cy) * f) for (x, y) in poly]

    def slab(nm, poly, zc, h, mat, f=1.016):
        o = poly_face_obj('Landmark_%s_%s' % (lid, nm), scaled(poly, f), zc - h / 2.0, h, mat, coll)
        if o is not None:
            objs.append(_set_prop(o, lid))

    def style_all(poly, tag):
        body = poly_face_obj('Landmark_%s_body%s' % (lid, tag), poly, z0, H, wall, coll, mat_top=roof)
        if body is not None:
            objs.append(_set_prop(body, lid))
        slab('lobby' + tag, poly, z0 + 1.15, 2.3, glass)
        for k, fl in enumerate((3, 5, 7, 9, 11, 13, 15)):
            slab('win%s%d' % (tag, k), poly, z0 + (fl - 0.5) * 1.92, 1.05, glass)
        slab('crown' + tag, poly, z_top - 0.10, 0.7, white, 1.022)   # R29: 顶面高出屋面 0.25, 避免与屋面共面闪烁

    style_all(pts, '')
    return objs


def _make_lingnan_hall(spec, coll):
    """岭南堂 (577): 蓝绿玻璃幕墙大厅 + 白石台基、台阶与石狮一对."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 169.0)), (24.0, 21.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    stone = get_material('LmWhiteStone', WHITE_STONE)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    roof = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    white = get_material('LmWhite', WHITE, rough=0.6)
    floors = spec.get('floors', 5)
    H = max(floors, 3) * 3.2 * 0.6
    z0 = 0.5
    objs = []
    front = _front_sign(spec, anchor, v)
    objs.append(_box('Landmark_%s_podium' % lid, lid, _fc(centre, u, v, 0.0, 0.0, z0 + 0.65),
                     (21.0, 19.5, 1.3), stone, coll, ang))
    for k, (dd, zt) in enumerate(((10.2, 1.42), (12.2, 1.0), (14.2, 0.62))):
        objs.append(_box('Landmark_%s_step%d' % (lid, k), lid,
                         _fc(centre, u, v, 0.0, front * dd, z0 + (zt - z0) / 2.0),
                         (10.0, 2.0, zt - z0), stone, coll, ang))
    zb = z0 + 1.3
    objs.append(_box('Landmark_%s_hall' % lid, lid, _fc(centre, u, v, 0.0, 0.0, zb + H / 2.0),
                     (22.0, 18.0, H), glass, coll, ang))
    for su in (-1.0, 1.0):
        for sv in (-1.0, 1.0):
            objs.append(_box('Landmark_%s_pil%.0f%.0f' % (lid, su, sv), lid,
                             _fc(centre, u, v, su * 11.4, sv * 9.4, zb + H / 2.0),
                             (1.5, 1.5, H), white, coll, ang))
    objs.append(_box('Landmark_%s_fascia' % lid, lid, _fc(centre, u, v, 0.0, 0.0, zb + H + 0.25),
                     (24.0, 20.0, 0.5), white, coll, ang))
    objs.append(_box('Landmark_%s_lid' % lid, lid, _fc(centre, u, v, 0.0, 0.0, zb + H + 0.65),
                     (24.6, 20.6, 0.3), roof, coll, ang))
    objs.append(_box('Landmark_%s_plaque' % lid, lid,
                     _fc(centre, u, v, 0.0, front * 9.25, zb + H - 1.1),
                     (4.0, 0.3, 1.2), white, coll, ang))
    for su in (-1.0, 1.0):
        objs.append(_box('Landmark_%s_lion%.0f' % (lid, su), lid,
                         _fc(centre, u, v, su * 3.8, front * 12.4, z0 + 0.9),
                         (1.1, 0.9, 1.8), stone, coll, ang))
    return objs


def _make_wsd_library(spec, coll):
    """伍舜德图书馆 (576): 米白色现代馆舍, 通高竖窗."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 5)
    H = max(floors, 3) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 78.7)), (43.0, 34.5))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    wall = get_material('LmWsdWall', WSD_WALL, rough=0.75)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    roof = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    parapet = get_material('LmParapet', PARAPET_COL, rough=0.7)
    objs = []
    z0 = 0.5
    z_top = z0 + H
    body = poly_face_obj('Landmark_%s_body' % lid, fr['pts'], z0, H, wall, coll, mat_top=roof)
    if body is not None:
        objs.append(_set_prop(body, lid))
    par = _parapet_ring_obj('Landmark_%s_parapet' % lid, lid, fr['pts'], z_top,
                            PARAPET_EXPAND, PARAPET_H * 0.8, PARAPET_TH, parapet, coll)
    if par is not None:
        objs.append(par)
    L, W = fr['L'], fr['W']
    front = _front_sign(spec, anchor, v)
    for k, du in enumerate((-12.0, -4.0, 4.0, 12.0)):
        objs.append(_box('Landmark_%s_win%d' % (lid, k), lid,
                         _fc(centre, u, v, du, front * (W / 2.0 + 0.12), z0 + H * 0.5),
                         (2.2, 0.3, H * 0.72), glass, coll, ang))
    for k, dv in enumerate((-8.0, 0.0, 8.0)):
        for sgn, nm in ((1.0, 'a'), (-1.0, 'b')):
            objs.append(_box('Landmark_%s_win%s%d' % (lid, nm, k), lid,
                             _fc(centre, u, v, sgn * (L / 2.0 + 0.12), dv, z0 + H * 0.5),
                             (0.3, 2.2, H * 0.72), glass, coll, ang))
    return objs


def _make_lifesci_tower(spec, coll):
    """生命科学楼 2/3/4 号: 红砖高层塔楼, 浅色腰线 + 浅色平屋顶 (近年新建现代楼, 屋顶非绿瓦)."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 11)
    H = floors * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 163.5)), (65.0, 30.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    L, W = fr['L'], fr['W']
    brick = get_material('LmBrick', BRICK)
    cream = get_material('LmCreamBand', CREAM_BAND, rough=0.7)
    deck = get_material('LmRoofDeck', '#EAE5D9', rough=0.75)
    parapet = get_material('LmParapet', PARAPET_COL, rough=0.7)
    objs = []
    z0 = 0.5
    z_top = z0 + H
    body = poly_face_obj('Landmark_%s_body' % lid, fr['pts'], z0, H, brick, coll, mat_top=deck)
    if body is not None:
        objs.append(_set_prop(body, lid))
    par = _parapet_ring_obj('Landmark_%s_parapet' % lid, lid, fr['pts'], z_top,
                            PARAPET_EXPAND, PARAPET_H * 0.8, PARAPET_TH, parapet, coll)
    if par is not None:
        objs.append(par)
    for k, frac in enumerate((0.30, 0.62, 0.94)):
        objs.append(_box('Landmark_%s_band%d' % (lid, k), lid,
                         _fc(centre, u, v, 0.0, 0.0, z0 + H * frac),
                         (L + 0.45, W + 0.45, 0.5), cream, coll, ang))
    # 屋顶设备间示意
    objs.append(_box('Landmark_%s_penthouse' % lid, lid, _fc(centre, u, v, 0.0, 0.0, z_top + 0.75),
                     (L * 0.30, W * 0.42, 1.5), deck, coll, ang))
    return objs


def _make_lifesci_court(spec, coll):
    """生命科学楼 1 号 (408, A栋 4~5 层): 红砖绿瓦 回字形院落, 沿街拱廊柱列."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 5)
    H = floors * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 74.5)), (92.0, 79.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    brick = get_material('LmBrick', BRICK)
    cream = get_material('LmCreamBand', CREAM_BAND, rough=0.7)
    deck = get_material('LmRoofDeck', '#EAE5D9', rough=0.75)
    parapet = get_material('LmParapet', PARAPET_COL, rough=0.7)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    z0 = 0.5
    z_top = z0 + H
    objs = []

    def add_box(nm, du, dv, su, sv, z_c, h, mat):
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid,
                         _fc(centre, u, v, du, dv, z_c), (su, sv, h), mat, coll, ang))

    # local: +u ≈ N, +v ≈ W; outer 92 x 79; courtyard 28 (u) x 30 (v)
    # R9: 近年新建现代楼 (生命科学楼1号), 屋顶为浅色平顶, 非绿瓦
    wings = [('N', 30.0, 0.0, 32.0, 79.0), ('S', -30.0, 0.0, 32.0, 79.0),
             ('W', 0.0, 27.25, 28.0, 24.5), ('E', 0.0, -27.25, 28.0, 24.5)]
    for nm, du, dv, su, sv in wings:
        add_box('wall' + nm, du, dv, su, sv, z0 + H / 2.0, H, brick)
        add_box('band' + nm, du, dv, su + 0.4, sv + 0.4, z0 + H * 0.55, 0.45, cream)
        add_box('lid' + nm, du, dv, su - 0.4, sv - 0.4, z_top + 0.15, 0.3, deck)
        add_box('parapet' + nm, du, dv, su + 0.3, sv + 0.3, z_top + 0.55, 0.9, parapet)
    for k in range(7):
        dv = -30.0 + 10.0 * k
        cx, cy, _ = _fc(centre, u, v, -46.6, dv, 0.0)
        objs.append(_cyl('Landmark_%s_arcade%d' % (lid, k), lid,
                         (cx, cy, z0 + 1.6), 0.3, 3.2, (0, 0, 1), stone, coll, 10))
    return objs


# ---- R6 builders: 怀士堂精模 / 第二教学楼 / 文科楼 / 中文堂 / 体育馆369 -------------
SW_DARK = '#243A30'      # 怀士堂 深色门窗洞
SW_TRIM = '#EDE2CB'      # 怀士堂 米白石材饰带
GYM_WHITE = '#F2EFE9'    # 体育馆 白色金属屋面


def _gable_roof_obj(name, lid, centre, ridge_deg, L, W, z_top, eave, ridge_k, mat, coll):
    """Open gable roof: ridge along ridge_deg (length L), slopes over W/2+eave,
    vertical gable triangles at the ±L/2 ends (gables face along the ridge axis)."""
    obb = {'c': centre, 'size': [L, W], 'angle': ridge_deg}
    a = math.radians(ridge_deg)
    ux, uy = math.cos(a), math.sin(a)
    bm = bmesh.new()
    eu = L / 2.0
    ev = W / 2.0 + eave
    rz = z_top + ridge_k * W
    ecs = [obb_local_to_world((su * eu, sv * ev), obb)
           for (su, sv) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ve = [bm.verts.new((x, y, z_top)) for (x, y) in ecs]
    r0 = obb_local_to_world((-eu, 0.0), obb)
    r1 = obb_local_to_world((eu, 0.0), obb)
    vr0 = bm.verts.new((r0[0], r0[1], rz))
    vr1 = bm.verts.new((r1[0], r1[1], rz))
    spec_faces = [
        ((ve[0], ve[1], ve[2], ve[3]), (0, 0, -1)),   # soffit
        ((ve[3], ve[2], vr1, vr0), (0, 0, 1)),        # +v slope
        ((ve[0], ve[1], vr1, vr0), (0, 0, 1)),        # -v slope
        ((ve[1], ve[2], vr1), (ux, uy, 0.0)),         # +u gable triangle
        ((ve[3], ve[0], vr0), (-ux, -uy, 0.0)),       # -u gable triangle
    ]
    bm.verts.ensure_lookup_table()
    faces = []
    for verts, want in spec_faces:
        f = bm.faces.new(tuple(verts))
        f.material_index = 0
        faces.append((f, Vector(want)))
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    for f, want in faces:
        if f.normal.dot(want) < 0.0:
            f.normal_flip()
    bm.normal_update()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return _set_prop(obj, lid)


def _make_swasey(spec, coll):
    """怀士堂(1924, Swasey Hall) 精模: 红砖墙 + 米白石饰带 + 绿琉璃瓦大屋顶;
    正面(朝大草坪)为两根前凸方塔(红边山花顶)夹中央凹廊(4 根砖方柱 + 二层拱券游廊),
    六级石阶登临; 两侧三组拱窗."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 168.9)), (30.0, 30.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    fd = _front_sign(spec, anchor, v)          # front 朝 -v (北, 面向大草坪)
    brick = get_material('LmBrick', BRICK)
    trim = get_material('LmSwTrim', SW_TRIM, rough=0.7)
    dark = get_material('LmSwDark', SW_DARK, rough=0.5)
    green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    tile = get_material('LmSwTile', '#3F7B74', rough=0.55)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    z0 = 0.5
    objs = []

    def ab(nm, du, dv, su, sv, zc, h, mat):
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid,
                         _fc(centre, u, v, du, dv, zc), (su, sv, h), mat, coll, ang))

    # 石台基
    ab('plinth', 0.0, 1.2, 28.8, 27.0, z0 + 0.35, 0.7, stone)
    H = 5.4
    # 主体 (后移, 正面留出前廊与两塔)
    ab('body', 0.0, 1.5, 28.0, 24.0, z0 + 0.7 + H / 2.0 - 0.35, H, brick)
    # 主体米白饰带
    for k, zc in enumerate((z0 + 1.9, z0 + 4.1)):
        ab('band%d' % k, 0.0, 1.5, 28.35, 24.35, zc, 0.34, trim)
    # 两侧拱窗 (东西立面, 每侧 3 樘)
    for sgn, nm in ((1.0, 'E'), (-1.0, 'W')):
        for k, dv in enumerate((-4.5, 2.5, 9.5)):
            ab('win%s%d' % (nm, k), sgn * 14.1, dv, 0.25, 1.5, z0 + 2.9, 2.1, dark)
    # 两座前凸方塔 (角楼)
    TW_H = 8.4
    TW_DV = fd * 11.8
    for sgn, nm in ((1.0, 'R'), (-1.0, 'L')):
        du = sgn * 10.6
        ab('tower%s' % nm, du, TW_DV, 6.0, 6.6, z0 + 0.7 + TW_H / 2.0 - 0.35, TW_H, brick)
        for k, zc in enumerate((z0 + 2.4, z0 + 4.7)):
            ab('twband%s%d' % (nm, k), du, TW_DV, 6.3, 6.9, zc, 0.32, trim)
        # 塔正立面窗 (两层)
        ab('twwin1%s' % nm, du, TW_DV + fd * 3.42, 1.5, 0.25, z0 + 2.6, 2.0, dark)
        ab('twwin2%s' % nm, du, TW_DV + fd * 3.42, 1.2, 0.25, z0 + 5.1, 1.7, dark)
        # 塔两侧绿色琉璃竖带
        for e in (-2.6, 2.6):
            ab('twstrip%s%.0f' % (nm, e), du + e, TW_DV + fd * 3.42, 0.36, 0.22,
               z0 + 0.7 + 3.4, 6.2, tile)
        # 塔顶山花坡顶 (山面朝前), 红棕封檐板 + 山花白饰
        tx, ty, _ = _fc(centre, u, v, du, TW_DV, 0.0)
        objs.append(_gable_roof_obj('Landmark_%s_towerroof%s' % (lid, nm), lid, (tx, ty),
                                    ang + 90.0, 6.6, 6.2, z0 + 0.7 + TW_H, 0.55, 0.42,
                                    green, coll))
        ab('twbarge%s' % nm, du, TW_DV + fd * 3.45, 6.4, 0.18, z0 + 0.7 + TW_H + 0.05, 0.3,
           get_material('LmBrickRedDark', '#8E3B2C', rough=0.7))
        ab('twmedal%s' % nm, du, TW_DV + fd * 3.5, 0.95, 0.16, z0 + 0.7 + TW_H + 1.15,
           0.95, trim)
    # 中央凹廊: 4 根砖方柱 (底层) + 二层游廊
    for k, du in enumerate((-6.9, -2.3, 2.3, 6.9)):
        ab('pier%d' % k, du, fd * 12.2, 1.15, 1.15, z0 + 0.7 + 2.15, 4.3, brick)
    # 廊后深色门窗带 (一层门 + 两侧窗, 二层游廊)
    ab('backwall', 0.0, fd * 10.55, 11.6, 0.3, z0 + 0.7 + 1.85, 3.7, brick)
    ab('door', 0.0, fd * 10.30, 2.0, 0.25, z0 + 0.7 + 1.35, 2.5, dark)
    ab('doorlintel', 0.0, fd * 10.28, 2.5, 0.22, z0 + 0.7 + 2.78, 0.32, trim)
    for sgn in (-1.0, 1.0):
        ab('porchwin%.0f' % sgn, sgn * 3.9, fd * 10.30, 1.5, 0.25, z0 + 0.7 + 1.7, 2.2, dark)
        ab('veranda%.0f' % sgn, sgn * 4.55, fd * 10.9, 2.9, 0.25, z0 + 0.7 + 4.0, 1.7, dark)
    ab('verandaM', 0.0, fd * 10.9, 2.2, 0.25, z0 + 0.7 + 4.0, 1.7, dark)
    # 廊部檐口 + 绿瓦小坡顶
    ab('porchbeam', 0.0, fd * 12.0, 16.4, 6.9, z0 + 0.7 + 4.75, 0.6, trim)
    px, py, _ = _fc(centre, u, v, 0.0, fd * 11.9, 0.0)
    objs.append(_hip_roof_obj('Landmark_%s_porchroof' % lid, lid, (px, py), ang,
                              14.6, 6.2, z0 + 0.7 + 5.05, 0.6, 0.36, green, coll))
    # 主体大屋顶 (绿琉璃瓦四坡歇山)
    rx, ry, _ = _fc(centre, u, v, 0.0, 1.5, 0.0)
    objs.append(_hip_roof_obj('Landmark_%s_mainroof' % lid, lid, (rx, ry), ang,
                              27.8, 21.0, z0 + 0.7 + H, 0.85, 0.24, green, coll))
    # 正面六级石阶
    for k in range(4):
        top = 1.2 - 0.17 * (k + 1)
        ab('step%d' % k, 0.0, fd * (16.0 + 1.5 * k), 12.5, 1.5,
           z0 + (top - z0) / 2.0, top - z0, stone)
    return objs


# R27: 389 第二教学楼 / 583 丰盛堂 中庭天井 (官方 2023 总平面图实测, 局部系 du≈W, dv≈S)
SECOND_TEACHING_COURT_L = [[    # 389 中庭 (单一洞口: 主院 + 东北角 + 东侧小院, 约 26x20 m)
    (-19.6, -12.4), (14.0, -12.4), (14.0, -6.7), (6.7, -6.7),
    (6.7, 11.6), (0.7, 11.6), (0.7, 7.4), (-19.6, 7.4),
]]
FENGSHENG_COURT_L = [[          # 583 中庭 (南北向长院, 一端为弧形凹边, 官方图实测)
    (9.0, 30.5), (9.0, 3.4), (11.6, 1.5), (11.6, -9.8), (-11.8, -10.3), (-12.2, 34.0),
    (-10.5, 34.3), (-8.6, 30.4), (-5.8, 27.6), (-1.3, 26.0), (4.6, 27.2),
]]


def _make_second_teaching(spec, coll):
    """第二教学楼 (388/389): 红砖 + 米白腰线 + 浅色平屋顶的现代院落式教学楼.
    R27 (官方 2023 总平面图): 中庭改为真实开洞 (原为屋面贴假绿地贴块) —— 主院 + 东北角 +
    东侧小院 (SECOND_TEACHING_COURT_L), 洞内壁红砖 + 洞底绿地; 外轮廓沿用官方多边形,
    米白腰线改为沿轮廓贴边 (不再横穿中庭)."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 4)
    H = max(floors, 3) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 168.9)), (78.8, 59.7))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    brick = get_material('LmBrick', BRICK)
    cream = get_material('LmCreamBand', CREAM_BAND, rough=0.7)
    deck = get_material('LmRoofDeck', '#EAE5D9', rough=0.75)
    parapet = get_material('LmParapet', PARAPET_COL, rough=0.7)
    grass = get_material('LmCourtGrass', '#8FBF6B', rough=0.9)
    z0 = 0.5
    z_top = z0 + H
    objs = []

    def W(du, dv):
        return _fc(centre, u, v, du, dv, 0.0)[:2]

    holes_w = [[W(du, dv) for (du, dv) in hp] for hp in SECOND_TEACHING_COURT_L]
    objs.append(_poly_with_holes_solid('Landmark_%s_body' % lid, lid, fr['pts'], holes_w,
                                       z0, H, brick, deck, coll, floor_mat=grass))
    par = _parapet_ring_obj('Landmark_%s_parapet' % lid, lid, fr['pts'], z_top,
                            PARAPET_EXPAND, PARAPET_H * 0.8, PARAPET_TH, parapet, coll)
    if par is not None:
        objs.append(par)
    for k, zc in enumerate((z0 + H * 0.36, z0 + H * 0.68)):
        objs += _outline_trim_boxes('Landmark_%s_band%d' % (lid, k), lid, fr['pts'],
                                    zc, 0.42, 0.34, cream, coll, inset=-0.04)
    return objs


def _make_wenke(spec, coll):
    """文科楼 (275): 红砖 + 绿瓦的双中庭院落式教学楼 (两道庭院开洞)."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 4)
    H = max(floors, 3) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 171.0)), (69.8, 42.6))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    brick = get_material('LmBrick', BRICK)
    deck = get_material('LmRoofDeck', '#EAE5D9', rough=0.75)
    cream = get_material('LmCreamBand', CREAM_BAND, rough=0.7)
    roof_gray = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    z0 = 0.5
    z_top = z0 + H
    objs = []

    def ab(nm, du, dv, su, sv, zc, h, mat):
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid,
                         _fc(centre, u, v, du, dv, zc), (su, sv, h), mat, coll, ang))

    # two courtyards: C1 u 8.5..23.5 v -7.5..7.5 ; C2 u -16.5..-1.5 v -11.5..3.5
    bars = [
        ('A', 0.0, 13.75, 68.0, 12.5),     # north bar
        ('B', -25.25, -6.25, 17.5, 27.5),   # west end
        ('F', -9.0, -15.75, 15.0, 8.5),     # south of C2
        ('H', -9.0, 5.5, 15.0, 4.0),        # north of C2
        ('C', 3.5, 0.0, 10.0, 15.0),        # pier between C2 and C1
        ('D', 28.75, 0.0, 10.5, 15.0),      # east end
        ('G', 16.25, -13.75, 35.5, 12.5),   # south of C1
    ]
    for nm, du, dv, su, sv in bars:
        ab('wall' + nm, du, dv, su, sv, z0 + H / 2.0, H, brick)
        ab('band' + nm, du, dv, su + 0.4, sv + 0.4, z0 + H * 0.62, 0.42, cream)
        ab('lid' + nm, du, dv, su - 0.4, sv - 0.4, z_top + 0.15, 0.3, deck)
    # R10: 文科楼为现代楼, 浅色平屋顶 (非绿瓦)
    return objs


def _make_zhongwen(spec, coll):
    """中文堂 (274): 方形红砖绿瓦院落式教学楼 (中庭开洞)."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 4)
    H = max(floors, 3) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 94.8)), (42.8, 42.5))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    brick = get_material('LmBrick', BRICK)
    deck = get_material('LmRoofDeck', '#EAE5D9', rough=0.75)
    cream = get_material('LmCreamBand', CREAM_BAND, rough=0.7)
    roof_gray = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    z0 = 0.5
    z_top = z0 + H
    objs = []

    def ab(nm, du, dv, su, sv, zc, h, mat):
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid,
                         _fc(centre, u, v, du, dv, zc), (su, sv, h), mat, coll, ang))

    # courtyard hole u -14..3, v -3..13.5
    bars = [('N', 12.2, 0.0, 18.4, 42.5), ('S', -17.7, 0.0, 7.4, 42.5),
            ('W', -5.5, 17.4, 17.0, 7.75), ('E', -5.5, -12.1, 17.0, 18.25)]
    for nm, du, dv, su, sv in bars:
        ab('wall' + nm, du, dv, su, sv, z0 + H / 2.0, H, brick)
        ab('band' + nm, du, dv, su + 0.4, sv + 0.4, z0 + H * 0.62, 0.42, cream)
        ab('lid' + nm, du, dv, su - 0.4, sv - 0.4, z_top + 0.15, 0.3, deck)
    # R10: 中文堂为现代楼, 浅色平屋顶 (非绿瓦)
    return objs


def _make_fengsheng(spec, coll):
    """丰盛堂 (583): 回字形中空现代楼 —— 官方多边形挤出 + 浅色平屋顶.
    R27 (官方 2023 总平面图): 中庭改为真实开洞 (原为屋面贴假绿地) —— 南北向长院,
    一端为弧形凹边 (FENGSHENG_COURT_L), 洞内壁红砖 + 洞底绿地; 外轮廓沿用官方多边形,
    米白腰线沿轮廓贴边."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    floors = spec.get('floors', 5)
    H = max(floors, 3) * 3.2 * 0.6
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 78.2)), (82.0, 79.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    brick = get_material('LmBrick', BRICK)
    cream = get_material('LmCreamBand', CREAM_BAND, rough=0.7)
    deck = get_material('LmRoofDeck', '#EAE5D9', rough=0.75)
    parapet = get_material('LmParapet', PARAPET_COL, rough=0.7)
    grass = get_material('LmCourtGrass', '#8FBF6B', rough=0.9)
    z0 = 0.5
    z_top = z0 + H
    objs = []

    def W(du, dv):
        return _fc(centre, u, v, du, dv, 0.0)[:2]

    holes_w = [[W(du, dv) for (du, dv) in hp] for hp in FENGSHENG_COURT_L]
    objs.append(_poly_with_holes_solid('Landmark_%s_body' % lid, lid, fr['pts'], holes_w,
                                       z0, H, brick, deck, coll, floor_mat=grass))
    par = _parapet_ring_obj('Landmark_%s_parapet' % lid, lid, fr['pts'], z_top,
                            PARAPET_EXPAND, PARAPET_H * 0.8, PARAPET_TH, parapet, coll)
    if par is not None:
        objs.append(par)
    for k, zc in enumerate((z0 + H * 0.36, z0 + H * 0.68)):
        objs += _outline_trim_boxes('Landmark_%s_band%d' % (lid, k), lid, fr['pts'],
                                    zc, 0.42, 0.34, cream, coll, inset=-0.04)
    return objs


def _make_gym369(spec, coll):
    """体育馆 (369, 新馆): 红砖基座 + 成排竖向长窗 + 白色出挑大屋面 +
    阶梯状白色采光高窗体量; 南侧大台阶与入口雨篷."""
    lid = spec['id']
    anchor = tuple(spec['anchor_m'])
    fr = _lm_frame(spec, anchor, float(spec.get('ridge_deg', 84.1)), (92.5, 83.0))
    centre, u, v, ang = fr['centre'], fr['u'], fr['v'], fr['angle']
    L, W = fr['L'], fr['W']
    brick = get_material('LmBrick', BRICK)
    white = get_material('LmGymWhite', GYM_WHITE, rough=0.6)
    roof_gray = get_material('LmRoofGray', ROOF_GRAY, rough=0.8)
    glass = get_material('LmGlass', LN_GLASS, rough=0.15, metal=0.2)
    stone = get_material('LmWhiteStone', WHITE_STONE)
    z0 = 0.5
    H = 6.4
    z_top = z0 + H
    objs = []

    def ab(nm, du, dv, su, sv, zc, h, mat):
        objs.append(_box('Landmark_%s_%s' % (lid, nm), lid,
                         _fc(centre, u, v, du, dv, zc), (su, sv, h), mat, coll, ang))

    body = poly_face_obj('Landmark_%s_body' % lid, fr['pts'], z0, H, brick, coll, mat_top=roof_gray)
    if body is not None:
        objs.append(_set_prop(body, lid))
    # 四条立面的竖向长窗 (暗色玻璃条)
    n_ew = 9
    for k in range(n_ew):
        du = -36.0 + 9.0 * k
        for sgn in (1.0, -1.0):
            objs.append(_box('Landmark_%s_winv%.0f%d' % (lid, sgn, k), lid,
                             _fc(centre, u, v, du, sgn * (W / 2.0 + 0.08), z0 + H * 0.58),
                             (1.8, 0.3, H * 0.70), glass, coll, ang))
    n_ns = 8
    for k in range(n_ns):
        dv = -31.5 + 9.0 * k
        for sgn in (1.0, -1.0):
            objs.append(_box('Landmark_%s_winh%.0f%d' % (lid, sgn, k), lid,
                             _fc(centre, u, v, sgn * (L / 2.0 + 0.08), dv, z0 + H * 0.58),
                             (0.3, 1.8, H * 0.70), glass, coll, ang))
    # R12: 新体育馆为绿瓦建筑 — 白色出挑檐口 + 绿琉璃瓦四坡大屋顶 + 屋脊通风天窗
    green = get_material('LmRoofGreen', GREEN_ROOF, rough=0.8)
    ab('eave', 0.0, 0.0, L + 2.8, W + 2.8, z_top + 0.3, 0.6, white)
    objs.append(_hip_roof_obj('Landmark_%s_roof' % lid, lid, centre, ang,
                              L + 2.2, W + 2.2, z_top + 0.6, 0.6, 0.10, green, coll))
    rz = z_top + 0.6 + 0.10 * (W + 2.2)
    sky = get_material('LmSkyDark', '#4A6B73', rough=0.2, metal=0.2)
    ab('ridgevent', 0.0, 0.0, L * 0.42, 2.6, rz + 0.25, 0.5, white)
    ab('skylight', 0.0, 0.0, L * 0.30, 1.6, rz + 0.55, 0.25, sky)
    # 南侧台阶 + 入口雨篷 (front = -u 方向)
    for k in range(4):
        top = z0 + 0.62 - 0.16 * (k + 1) + 0.16
        ab('step%d' % k, -(L / 2.0) - 1.4 - 1.6 * k, 0.0, 1.6, 30.0,
           z0 + (top - z0) / 2.0, top - z0, stone)
    ab('canopy', -(L / 2.0) - 2.0, 0.0, 4.6, 34.0, z0 + 5.0, 0.35, white)
    for dv in (-14.5, 14.5):
        cx, cy, _ = _fc(centre, u, v, -(L / 2.0) - 4.0, dv, 0.0)
        objs.append(_cyl('Landmark_%s_ccol%.0f' % (lid, abs(dv)), lid,
                         (cx, cy, z0 + 2.05), 0.32, 4.1, (0, 0, 1), white, coll, 10))
    return objs


def make_landmark(spec, coll):
    """Build one parametric landmark; returns the list of created objects."""
    kind = spec.get('kind', 'hall')
    builders = {
        'hall': _make_hall,
        'clock': _make_clock,
        'modern': _make_modern,
        'statue': _make_statue,
        'paifang': _make_paifang,
        'lawn': lambda s, c: [],
        'pavilion': _make_pavilion,
        'pavilion_oct2': _make_pavilion_oct2,
        'library': _make_library,
        'zhongshanlou': _make_zhongshanlou,
        'museum': _make_museum,
        'gate_main': _make_gate_main,
        'gate_side': _make_gate_side,
        'north_gate': _make_north_gate,
        'ln_complex': _make_ln_complex,
        'ln_brick': _make_ln_brick,
        'xueren': _make_xueren,
        'lingnan_hall': _make_lingnan_hall,
        'wsd_library': _make_wsd_library,
        'second_teaching': _make_second_teaching,
        'lifesci_tower': _make_lifesci_tower,
        'lifesci_court': _make_lifesci_court,
        'bagua_pool': _make_bagua_pool,
        'swasey': _make_swasey,
        'wenke': _make_wenke,
        'zhongwen': _make_zhongwen,
        'gym369': _make_gym369,
        'fengsheng': _make_fengsheng,
    }
    return builders.get(kind, lambda s, c: [])(spec, coll)


def _pt_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _pt_in_poly(x, y, pts):
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _poly_wall_gap(rect, poly):
    """Min distance (m) from an axis-aligned rect (u0,u1,v0,v1) in the local
    frame to the footprint polygon; 0.0 if they touch/overlap."""
    cu, cv = 0.5 * (rect[0] + rect[1]), 0.5 * (rect[2] + rect[3])
    if _pt_in_poly(cu, cv, poly):
        return 0.0
    for (x, y) in poly:
        if rect[0] <= x <= rect[1] and rect[2] <= y <= rect[3]:
            return 0.0
    corners = [(rect[0], rect[2]), (rect[1], rect[2]), (rect[1], rect[3]), (rect[0], rect[3])]
    best = float('inf')
    for k in range(4):
        ax, ay = corners[k]
        bx, by = corners[(k + 1) % 4]
        ns = max(2, int(math.hypot(bx - ax, by - ay) / 0.5) + 1)
        for si in range(ns):
            s = si / float(ns - 1)
            px, py = ax + s * (bx - ax), ay + s * (by - ay)
            if _pt_in_poly(px, py, poly):
                return 0.0
            for i in range(len(poly)):
                qx, qy = poly[i]
                rx, ry = poly[(i + 1) % len(poly)]
                d = _pt_seg_dist(px, py, qx, qy, rx, ry)
                if d < best:
                    best = d
    return best


def _qa_landmark_geometry(specs, coll):
    """Programmatic geometry QA (fix wave 1): front/setback features must sit
    on the real building geometry (OBB centre + footprint poly), not on the
    offset anchor_m. For each landmark with a building OBB prints:
      other_max_stickout  max overshoot (m) of non-front parts beyond the poly
                          bbox (expect <= ~1.2 roof eave / 0.4 parapet)
      front_gap           min wall distance (m) of portico/canopy footprints to
                          the poly (0 = attached to the wall)
      front_stickout      max overshoot (m) of portico/canopy/steps/cols beyond
                          the poly bbox in the front direction
      setback_in_body     True if the setback slab bbox lies inside the poly bbox
      portico_zmin        z-min of the portico block (expect 0.50 = ground)
      roof_centre_off     hip-roof bbox centre offset from obb.c (expect 0.00)
    """
    FRONT_PARTS = ('portico', 'col', 'step', 'canopy')
    for spec in specs:
        lid = spec['id']
        bldg = _bldg_for(spec)
        if bldg is None or not bldg.get('obb'):
            continue
        fr = _lm_frame(spec, tuple(spec['anchor_m']), float(spec.get('ridge_deg', 0.0)), (0.0, 0.0))
        centre, u, v, ext = fr['centre'], fr['u'], fr['v'], fr['ext']
        poly = fr['pts_local']
        objs = [o for o in coll.objects
                if o.name == 'Landmark_%s' % lid or o.name.startswith('Landmark_%s_' % lid)]

        def local_box(o):
            # exact mesh vertices in the local (u, v) frame (o.bound_box is the
            # world-axis AABB of already-rotated meshes -> not usable here)
            lus, lvs, zs = [], [], []
            for vt in o.data.vertices:
                wco = o.matrix_world @ vt.co
                pu, pv = wco[0] - centre[0], wco[1] - centre[1]
                lus.append(pu * u[0] + pv * u[1])
                lvs.append(pu * v[0] + pv * v[1])
                zs.append(wco[2])
            return (min(lus), max(lus), min(lvs), max(lvs)), min(zs), max(zs)

        other_stick = 0.0
        front_stick = 0.0
        front_gap = None
        portico_zmin = None
        setback_in = None
        setback_cont = None
        roof_off = 0.0
        for o in objs:
            box, zmin, zmax = local_box(o)
            stick = max(ext[0] - box[0], box[1] - ext[1], ext[2] - box[2], box[3] - ext[3])
            if any(p in o.name for p in FRONT_PARTS):
                front_stick = max(front_stick, stick)
                if 'portico' in o.name or 'canopy' in o.name:
                    g = _poly_wall_gap(box, poly)
                    front_gap = g if front_gap is None else min(front_gap, g)
                if 'portico' in o.name:
                    portico_zmin = zmin
            else:
                other_stick = max(other_stick, stick)
            if 'setback' in o.name:
                inside = (box[0] >= ext[0] - 0.05 and box[1] <= ext[1] + 0.05 and
                          box[2] >= ext[2] - 0.05 and box[3] <= ext[3] + 0.05)
                setback_in = inside
                # containment of the slab footprint inside the real polygon
                # (11x11 grid sample in the local u/v frame)
                n_in = n_tot = 0
                for gi in range(11):
                    for gj in range(11):
                        uu = box[0] + (box[1] - box[0]) * gi / 10.0
                        vv = box[2] + (box[3] - box[2]) * gj / 10.0
                        n_tot += 1
                        if _pt_in_poly(uu, vv, poly):
                            n_in += 1
                setback_cont = n_in / float(n_tot) if n_tot else 0.0
            if o.name.endswith('_roof'):
                roof_off = max(roof_off, abs(0.5 * (box[0] + box[1])), abs(0.5 * (box[2] + box[3])))
        print('LM_QA_GEOM %s objs=%d other_max_stickout=%.2f front_stickout=%.2f '
              'front_gap=%s setback_in_body=%s setback_contain=%s portico_zmin=%s roof_centre_off=%.2f'
              % (lid, len(objs), other_stick, front_stick,
                 ('%.2f' % front_gap) if front_gap is not None else '-',
                 setback_in,
                 ('%.2f' % setback_cont) if setback_cont is not None else '-',
                 ('%.2f' % portico_zmin) if portico_zmin is not None else '-',
                 roof_off))


def _qa_landmarks(specs, coll, skip_ids):
    """Programmatic QA: per-object name/prop + bbox height, skip-ids absent from Bldg_*."""
    kind_count = {}
    for s in specs:
        kind_count[s['kind']] = kind_count.get(s['kind'], 0) + 1
    print('LANDMARKS specs=%d objects=%d' % (len(specs), len(coll.objects)))
    for k in sorted(kind_count):
        print('LANDMARK_KIND %s=%d' % (k, kind_count[k]))
    for obj in coll.objects:
        zmax = max(v[2] for v in obj.bound_box)
        zmin = min(v[2] for v in obj.bound_box)
        print('LM_OBJ name=%s prop=%s zmin=%.2f zmax=%.2f'
              % (obj.name, obj.get('landmark') is not None, zmin, zmax))
    bad = [o.name for o in coll.objects if o.get('landmark') is None]
    if bad:
        print('LM_QA_WARN missing landmark prop on: %s' % ', '.join(bad))
    # skipped building ids must not appear as Bldg_* in the Buildings collection
    build_coll = None
    for c in bpy.data.collections:
        if c.name == 'Buildings':
            build_coll = c
            break
    if build_coll is not None:
        leftover = [o.name for o in build_coll.objects
                    if o.name.startswith('Bldg_') and any(o.name.endswith('_%d' % i) for i in skip_ids)]
        print('LM_QA_SKIP_IDS=%s leftover_in_buildings=%d'
              % (sorted(skip_ids), len(leftover)))
        if leftover:
            print('LM_QA_WARN leftover Bldg_ objects: %s' % ', '.join(leftover))
    _qa_landmark_geometry(specs, coll)


# ----------------------------------------------------------------------------
# Lights & cameras (preview only)
# ----------------------------------------------------------------------------

def setup_lights_and_cameras(meta):
    scene = bpy.context.scene
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1000

    # --- tone mapping: crisp, warm, saturated diorama (AgX + exposure) ---
    try:
        scene.view_settings.view_transform = 'AgX'
        scene.view_settings.look = 'AgX - Medium High Contrast'
    except Exception:
        try:
            scene.view_settings.view_transform = 'AgX'
            scene.view_settings.look = 'Standard'
        except Exception:
            scene.view_settings.view_transform = 'Standard'
            scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.25
    print('VIEW_TRANSFORM=%s LOOK=%s' % (scene.view_settings.view_transform,
                                         scene.view_settings.look))

    # World background (warm near-white sky, gentle strength)
    world = bpy.data.worlds.new('DioramaWorld')
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    if bg is None:
        bg = world.node_tree.nodes.new('ShaderNodeBackground')
    bg.inputs['Color'].default_value = (*srgb_to_linear(hex_rgb('#F2EAD6')), 1.0)
    bg.inputs['Strength'].default_value = 0.35
    scene.world = world

    # Sun: warm, shine from the south-east above
    sun_data = bpy.data.lights.new('SunData', 'SUN')
    sun_data.energy = 4.0
    sun_data.angle = 0.09
    sun_data.color = srgb_to_linear(hex_rgb('#FFE8C0'))
    sun = bpy.data.objects.new('Sun', sun_data)
    scene.collection.objects.link(sun)
    d = Vector((1.0, -1.0, 1.6)).normalized()
    sun.rotation_mode = 'QUATERNION'
    sun.rotation_quaternion = d.to_track_quat('Z', 'Y')

    # Area fill light from the north-west above
    area_data = bpy.data.lights.new('AreaFillData', 'AREA')
    area_data.energy = 60.0
    area_data.size = 800.0
    area = bpy.data.objects.new('AreaFill', area_data)
    scene.collection.objects.link(area)
    area.location = (-400, 500, 600)
    area.rotation_mode = 'QUATERNION'
    area.rotation_quaternion = (Vector((0, 0, 0)) - area.location).to_track_quat('-Z', 'Z')

    # --- hero camera: frame the whole campus to ~80% width, corners inside ±0.9 ---
    from bpy_extras import object_utils
    b = meta['bounds_m']
    cxm = (b['xmin'] + b['xmax']) / 2.0
    cym = (b['ymin'] + b['ymax']) / 2.0
    Wm = b['xmax'] - b['xmin']
    Hm = b['ymax'] - b['ymin']
    diag = math.hypot(Wm, Hm)
    se = Vector((1.0, -1.0, 0.0)).normalized()  # south-east
    elev = math.radians(30.0)
    look_at = Vector((cxm, cym, -120.0))
    corners = ((b['xmin'], b['ymin']), (b['xmax'], b['ymin']),
               (b['xmax'], b['ymax']), (b['xmin'], b['ymax']))

    cam_hero_data = bpy.data.cameras.new('CamHeroData')
    cam_hero_data.lens = 50.0
    cam_hero_data.clip_start = 1.0
    cam_hero_data.clip_end = 5000.0
    cam_hero = bpy.data.objects.new('Cam_Hero', cam_hero_data)
    scene.collection.objects.link(cam_hero)
    cam_hero.rotation_mode = 'QUATERNION'

    def _place_hero(D):
        cam_pos = (Vector((cxm, cym, 0.0)) + se * (D * math.cos(elev))
                   + Vector((0.0, 0.0, 1.0)) * (D * math.sin(elev)))
        cam_hero.location = cam_pos
        cam_hero.rotation_quaternion = (look_at - cam_pos).to_track_quat('-Z', 'Y')
        return cam_pos

    def _hero_corners():
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        cobj = cam_hero.evaluated_get(deps)
        xs, ys = [], []
        for (x, y) in corners:
            v = object_utils.world_to_camera_view(scene, cobj, Vector((x, y, 0.0)))
            xs.append(v.x); ys.append(v.y)
        return min(xs), max(xs), min(ys), max(ys)

    # Scale D so the wider projected span fills ~80% of the frame (75-85%).
    D = diag * 1.5
    cam_pos = _place_hero(D)
    for _ in range(12):
        xmin, xmax, ymin, ymax = _hero_corners()
        fill = max(xmax - xmin, ymax - ymin)
        if fill <= 0.0 or abs(fill - 0.80) < 0.02:
            break
        D *= fill / 0.80
        cam_pos = _place_hero(D)
    xmin, xmax, ymin, ymax = _hero_corners()
    margin = min(xmin, 1.0 - xmax, ymin, 1.0 - ymax)
    print('CAM_HERO_FILL_W=%.3f H=%.3f MARGIN=%.3f' % (xmax - xmin, ymax - ymin, margin))

    # --- top camera: orthographic, straight down, north up, fitted to the campus boundary ---
    BW = b['xmax'] - b['xmin']
    BH = b['ymax'] - b['ymin']
    aspect = 1600.0 / 1000.0
    ortho_scale = max(BH, BW / aspect) * 1.05

    cam_top_data = bpy.data.cameras.new('CamTopData')
    cam_top_data.type = 'ORTHO'
    cam_top_data.ortho_scale = ortho_scale
    cam_top_data.sensor_fit = 'VERTICAL'  # ortho_scale = vertical FOV
    cam_top_data.clip_start = 1.0
    cam_top_data.clip_end = 5000.0
    cam_top = bpy.data.objects.new('Cam_Top', cam_top_data)
    scene.collection.objects.link(cam_top)
    cam_top.location = ((b['xmin'] + b['xmax']) / 2.0, (b['ymin'] + b['ymax']) / 2.0, 1500.0)
    cam_top.rotation_mode = 'QUATERNION'
    cam_top.rotation_quaternion = Vector((0, 0, -1)).to_track_quat('-Z', 'Y')

    # --- lawn camera: south of 大草坪 looking north along the axis ---
    lawn_x, lawn_y = BIG_LAWN
    cam_lawn_pos = Vector((30.0, lawn_y - 253.0, 197.0))
    cam_lawn_look = Vector((30.0, lawn_y - 18.0, 15.0))
    cam_lawn_data = bpy.data.cameras.new('CamLawnData')
    cam_lawn_data.lens = 35.0
    cam_lawn_data.clip_start = 1.0
    cam_lawn_data.clip_end = 5000.0
    cam_lawn = bpy.data.objects.new('Cam_Lawn', cam_lawn_data)
    scene.collection.objects.link(cam_lawn)
    cam_lawn.location = cam_lawn_pos
    cam_lawn.rotation_mode = 'QUATERNION'
    cam_lawn.rotation_quaternion = (cam_lawn_look - cam_lawn_pos).to_track_quat('-Z', 'Y')
    print('CAM_LAWN_POS=(%.1f, %.1f, %.1f) LOOK=(%.1f, %.1f, %.1f)'
          % (cam_lawn_pos.x, cam_lawn_pos.y, cam_lawn_pos.z,
             cam_lawn_look.x, cam_lawn_look.y, cam_lawn_look.z))

    print('CAM_HERO_POS=(%.1f, %.1f, %.1f) LOOK=(%.1f, %.1f, %.1f) D=%.1f'
          % (cam_pos.x, cam_pos.y, cam_pos.z, look_at.x, look_at.y, look_at.z, D))
    print('CAM_TOP_ORTHO_SCALE=%.1f (boundary %.0f x %.0f m)' % (ortho_scale, BW, BH))

    _report_framing(scene, 'Cam_Hero', b)
    _report_framing(scene, 'Cam_Top', b)
    # key landmarks around 大草坪 (怀士堂/孙中山像/马丁堂) should be in Cam_Lawn frame
    _report_framing(scene, 'Cam_Lawn',
                    {'xmin': -15.0, 'xmax': 95.0, 'ymin': -125.0, 'ymax': 60.0})


def _report_framing(scene, cam_name, b):
    """Project the corners of a bounds box and print their NDC extents (for QA)."""
    from bpy_extras import object_utils
    deps = bpy.context.evaluated_depsgraph_get()
    cam = bpy.data.objects[cam_name].evaluated_get(deps)
    xmin, ymin = b['xmin'], b['ymin']
    xmax, ymax = b['xmax'], b['ymax']
    xs, ys = [], []
    for (x, y) in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
        v = object_utils.world_to_camera_view(scene, cam, Vector((x, y, 0.0)))
        xs.append(v.x); ys.append(v.y)
    print('FRAMING %s x=[%.3f, %.3f] y=[%.3f, %.3f]'
          % (cam_name, min(xs), max(xs), min(ys), max(ys)))


# ----------------------------------------------------------------------------
# Render previews
# ----------------------------------------------------------------------------

def render_previews(out_dir):
    scene = bpy.context.scene
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1000
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'PNG'
    preview_dir = os.path.join(out_dir, 'previews')
    os.makedirs(preview_dir, exist_ok=True)
    jobs = [('Cam_Hero', '01_hero.png'), ('Cam_Top', '02_top.png'),
            ('Cam_Lawn', '03_lawn.png')]

    def render_all():
        for cam_name, fname in jobs:
            scene.camera = bpy.data.objects[cam_name]
            scene.render.filepath = os.path.join(preview_dir, fname)
            bpy.ops.render.render(write_still=True)

    scene.render.engine = 'BLENDER_EEVEE_NEXT'
    engine_used = 'BLENDER_EEVEE_NEXT'
    try:
        render_all()
    except Exception as e:
        print('EEVEE render failed (%s); falling back to CYCLES' % e)
        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 32
        scene.cycles.use_denoising = True
        render_all()
        engine_used = 'CYCLES'
    return engine_used


# ----------------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------------

def run(data_dir, out_dir, render=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Load data (Windows default GBK -> always utf-8).
    def load(name):
        with open(os.path.join(data_dir, name), encoding='utf-8') as fh:
            return json.load(fh)

    meta = load('meta.json')
    boundary = load('boundary.json')
    buildings = load('buildings.json')
    water = load('water.json')
    landmarks = load('landmarks.json')['landmarks']
    tex_path = os.path.join(data_dir, 'ground_texture.png')
    roi = meta['roi_bounds_m']

    # Landmark building ids replace their ordinary Bldg_* counterparts.
    global _BLDG_BY_ID
    _BLDG_BY_ID = {b['id']: b for b in buildings}
    skip_bldg_ids = {lm['bldg_id'] for lm in landmarks if lm.get('bldg_id') is not None}
    for lm in landmarks:
        skip_bldg_ids |= set(lm.get('extra_bldg_ids') or [])

    # Collections (create all seven now; later tasks add to them).
    colls = {}
    for name in ['Base', 'Ground', 'Water', 'Buildings', 'Landmarks', 'Sports', 'Trees', 'Props']:
        c = bpy.data.collections.new(name)
        scene.collection.children.link(c)
        colls[name] = c

    # Materials (created once, shared across buildings; cached by name).
    def m(name, hex_col, rough=0.85, metal=0.0):
        return get_material(name, hex_col, rough, metal)

    mats = {
        'dorm_wall': m('DormWall', '#EAD9A0'),
        'dorm_plinth': m('DormPlinth', shade('#EAD9A0', PLINTH_FADE)),
        'dorm_gable': m('DormGable', '#E9D9B8'),
        'teach_wall': m('TeachWall', '#B4573F'),
        'teach_plinth': m('TeachPlinth', shade('#B4573F', PLINTH_FADE)),
        'teach_white': m('TeachWhite', '#F2EFE9'),
        'teach_white_plinth': m('TeachWhitePlinth', shade('#F2EFE9', PLINTH_FADE)),
        'public_wall': m('PublicWall', '#D8D2DF'),
        'public_plinth': m('PublicPlinth', shade('#D8D2DF', PLINTH_FADE)),
        'roof_green': m('RoofGreen', '#2F6B4F'),
        'roof_gray': m('RoofGray', '#CFC8BA'),
        'trim': m('ParapetTrim', '#D8CFC0'),
        'water': m('Water', '#6FB7C4', rough=0.08),
        'slab_top': m('SlabTop', '#F4EFE4'),
        'slab_side': m('SlabSide', '#E6DCC8'),
    }

    # Base slab: boundary polygon extruded 30 m down from z=0.
    poly_face_obj('BaseSlab', boundary['poly'], -30.0, 30.0, mats['slab_side'],
                  colls['Base'], mat_top=mats['slab_top'])

    # Ground plane (opaque texture; boundary-shaped, covers the slab top).
    make_ground_plane(boundary['poly'], roi, tex_path, colls['Ground'])
    garea = abs(_poly_winding(boundary['poly'])) / 2.0
    print('GROUND_AREA=%.1f boundary_area_m2=%.1f delta=%.4f%%'
          % (garea, boundary['area_m2'],
             abs(garea - boundary['area_m2']) / max(boundary['area_m2'], 1e-6) * 100.0))

    # Water surfaces (raised above the ground plane so they read as glossy water).
    for i, lake in enumerate(water['lakes']):
        flat_ngon('Water_%02d' % i, lake.get('poly', []), 0.72, mats['water'], colls['Water'])

    # Buildings (stylized body + roof, one mesh object each); skip ids replaced
    # by a detailed landmark model (Task 9).
    try:
        style_over = load('building_style_overrides.json')
    except Exception:
        style_over = {}
    n_bld = 0
    n_skip = 0
    for b in buildings:
        if b['id'] in skip_bldg_ids:
            n_skip += 1
            continue
        ov = style_over.get(str(b['id']))
        if ov:
            b = dict(b, _style=ov)
        if add_roof_and_style(b, mats, colls['Buildings']) is not None:
            n_bld += 1

    # Landmarks (parametric detailed models).
    n_lm = 0
    for spec in landmarks:
        n_lm += len(make_landmark(spec, colls['Landmarks']))

    # Trees (shared mesh instances) + running tracks.
    n_trees = scatter_trees(load('trees.json')['trees'], colls['Trees'])
    n_tracks = build_tracks(load('tracks.json'), colls['Sports'])
    n_courts = 0
    try:
        n_courts = build_courts(load('courts.json'), colls['Sports'])
    except FileNotFoundError:
        print('WARNING: data/courts.json missing -> no sports courts built')
    print('trees=%d tracks=%d courts=%d' % (n_trees, n_tracks, n_courts))

    # Lights & cameras (preview only).
    setup_lights_and_cameras(meta)

    # Save & export.
    os.makedirs(out_dir, exist_ok=True)
    blend_path = os.path.join(out_dir, 'sysu-south-campus.blend')
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    glb_path = os.path.join(out_dir, 'sysu-south-campus.glb')
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format='GLB',
        export_apply=True,
        export_yup=True,
        export_cameras=False,
        export_lights=False,
        export_extras=True,
    )
    glb_mb = os.path.getsize(glb_path) / (1024.0 * 1024.0)

    # Triangle budget: sum loop triangles over every mesh object (shared
    # instanced meshes counted once per instance, cached per unique mesh).
    tri_cache = {}
    tris = 0
    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob.data is None:
            continue
        me = ob.data
        key = me.name_full
        if key not in tri_cache:
            me.calc_loop_triangles()
            tri_cache[key] = len(me.loop_triangles)
        tris += tri_cache[key]

    engine = 'skipped'
    if render:
        engine = render_previews(out_dir)

    # Counts
    counts = {c.name: len(c.objects) for c in colls.values()}

    print('BUILD_OK buildings=%d skipped=%d landmarks=%d trees=%d tracks=%d'
          % (n_bld, n_skip, n_lm, n_trees, n_tracks))
    print('GLB_MB=%.2f' % glb_mb)
    print('TRIS=%d' % tris)
    budget_ok = (tris <= 600000 and glb_mb <= 25.0)
    print('BUDGET tris=%d/%d glb_mb=%.2f/25.00 -> %s'
          % (tris, 600000, glb_mb, 'OK' if budget_ok else 'OVER'))
    print('RENDER_ENGINE=%s' % engine)
    print('OBJECTS=%d' % len(bpy.data.objects))
    for cname in ['Base', 'Ground', 'Water', 'Buildings', 'Landmarks', 'Sports', 'Trees', 'Props']:
        print('COLLECTION %s=%d' % (cname, counts[cname]))

    # Landmark QA (programmatic — renders are inspected separately).
    _qa_landmarks(landmarks, colls['Landmarks'], skip_bldg_ids)

    return {'buildings': n_bld, 'skipped': n_skip, 'landmarks': n_lm,
            'trees': n_trees, 'tracks': n_tracks,
            'glb_mb': glb_mb, 'tris': tris, 'budget_ok': budget_ok,
            'engine': engine}


def parse_args():
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description='Build SYSU South Campus Blender scene')
    parser.add_argument('--data', default=None)
    parser.add_argument('--out', default=None)
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args(argv)
    data_dir = os.path.abspath(args.data or os.path.join(ROOT, 'data'))
    out_dir = os.path.abspath(args.out or os.path.join(ROOT, 'out'))
    return data_dir, out_dir, (not args.no_render)


def main():
    data_dir, out_dir, render = parse_args()
    run(data_dir, out_dir, render=render)


if __name__ == '__main__':
    main()
