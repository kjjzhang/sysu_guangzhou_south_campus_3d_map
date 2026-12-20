# -*- coding: utf-8 -*-
"""One-command staged rebuild for sysu-map.

Usage (from repo root):
  python scripts/rebuild.py --stage all          # extract -> landmarks -> scene -> preview -> web -> verify
  python scripts/rebuild.py --stage scene        # Blender build only (no renders, ~30 s)
  python scripts/rebuild.py --stage preview      # re-render previews from the saved .blend (~1 min)
  python scripts/rebuild.py --stage web          # copy glb to web/, rebuild single-file HTML
  python scripts/rebuild.py --stage extract|landmarks|verify
Stages:
  extract    scripts/extract_map.py            (flat map -> data/*.json + QA overlays)
  landmarks  scripts/build_landmarks.py        (data/landmarks.json + web/landmarks.json + web/buildings.json)
  scene      Blender headless build + glb export (no previews)
  preview    render out/previews/*.png from the saved .blend + copy to docs/images/
  web        cp glb -> web/model.glb, build dist/<single html>
  verify     pytest + budget/artifact checks
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER = os.path.join(ROOT, 'tools', 'blender-4.5.9-windows-x64', 'blender.exe')
PY = sys.executable


def run(name, cmd, cwd=ROOT):
    print('\n== [%s] %s' % (name, ' '.join('"%s"' % c if ' ' in c else c for c in cmd)), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd)
    print('== [%s] exit=%d  %.1fs' % (name, r.returncode, time.time() - t0), flush=True)
    if r.returncode != 0:
        raise SystemExit('stage %s failed (exit %d)' % (name, r.returncode))


def stage_extract():
    run('extract', [PY, os.path.join('scripts', 'extract_map.py')])


def stage_landmarks():
    run('landmarks', [PY, os.path.join('scripts', 'build_landmarks.py')])


def stage_scene():
    run('scene', [BLENDER, '-b', '-P', os.path.join('scripts', 'build_scene.py'),
                  '--', '--data', 'data', '--out', 'out', '--no-render'])


def stage_preview():
    blend = os.path.join('out', 'sysu-south-campus.blend')
    if not os.path.exists(os.path.join(ROOT, blend)):
        raise SystemExit('missing %s: run --stage scene first' % blend)
    run('preview', [BLENDER, '-b', blend, '-P', os.path.join('scripts', 'render_previews.py')])
    for src, dst in (('01_hero.png', 'hero.png'), ('02_top.png', 'top.png'), ('03_lawn.png', 'lawn.png')):
        s = os.path.join(ROOT, 'out', 'previews', src)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(ROOT, 'docs', 'images', dst))


def stage_web():
    glb = os.path.join(ROOT, 'out', 'sysu-south-campus.glb')
    if not os.path.exists(glb):
        raise SystemExit('missing out/sysu-south-campus.glb: run --stage scene first')
    shutil.copyfile(glb, os.path.join(ROOT, 'web', 'model.glb'))
    run('web', [PY, os.path.join('scripts', 'build_single_html.py')])


def stage_verify():
    run('verify', [PY, '-m', 'pytest', 'tests', '-q'])
    glb = os.path.join(ROOT, 'out', 'sysu-south-campus.glb')
    if os.path.exists(glb):
        mb = os.path.getsize(glb) / 1024.0 / 1024.0
        print('GLB %.2f MB %s' % (mb, 'OK' if mb <= 25.0 else 'OVER BUDGET'))
    dist = os.path.join(ROOT, 'dist', '中山大学南校区3D沙盘.html')
    if os.path.exists(dist):
        print('DIST %.2f MB' % (os.path.getsize(dist) / 1e6))


STAGES = {
    'extract': stage_extract,
    'landmarks': stage_landmarks,
    'scene': stage_scene,
    'preview': stage_preview,
    'web': stage_web,
    'verify': stage_verify,
}
ALL_ORDER = ['extract', 'landmarks', 'scene', 'preview', 'web', 'verify']


def main():
    ap = argparse.ArgumentParser(description='Staged rebuild for sysu-map')
    ap.add_argument('--stage', default='all',
                    choices=['all'] + list(STAGES))
    a = ap.parse_args()
    for name in (ALL_ORDER if a.stage == 'all' else [a.stage]):
        STAGES[name]()
    print('\nREBUILD_DONE stage=%s' % a.stage)


if __name__ == '__main__':
    main()
