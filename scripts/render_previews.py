# -*- coding: utf-8 -*-
"""Render the 3 preview PNGs from an ALREADY BUILT .blend (fast iteration on
camera/lighting without rebuilding the whole scene).

Run (from repo root):
  tools/blender-4.5.9-windows-x64/blender.exe -b out/sysu-south-campus.blend -P scripts/render_previews.py
Writes out/previews/{01_hero,02_top,03_lawn}.png
"""
import os

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREVIEW_DIR = os.path.join(ROOT, 'out', 'previews')
JOBS = [('Cam_Hero', '01_hero.png'), ('Cam_Top', '02_top.png'), ('Cam_Lawn', '03_lawn.png')]


def main():
    scene = bpy.context.scene
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1000
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'PNG'
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    scene.render.engine = 'BLENDER_EEVEE_NEXT'
    for cam_name, fname in JOBS:
        cam = bpy.data.objects.get(cam_name)
        if cam is None:
            print('PREVIEW_SKIP missing camera', cam_name)
            continue
        scene.camera = cam
        scene.render.filepath = os.path.join(PREVIEW_DIR, fname)
        bpy.ops.render.render(write_still=True)
        print('PREVIEW_OK', fname)
    print('PREVIEWS_DONE')


if __name__ == '__main__':
    main()
