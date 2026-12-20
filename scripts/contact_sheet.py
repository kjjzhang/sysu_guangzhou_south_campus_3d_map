# -*- coding: utf-8 -*-
"""Build one small contact sheet (<= ~1 MB jpg) from the key preview / QA images,
so a full visual check takes a single Read.

Usage:
  python scripts/contact_sheet.py                 # default: previews + web checks if present
  python scripts/contact_sheet.py img1.png img2.png ... [--out out/contact_sheet.jpg] [--cols 3]
"""
import argparse
import os
import sys

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUTS = [
    os.path.join(ROOT, 'out', 'previews', '01_hero.png'),
    os.path.join(ROOT, 'out', 'previews', '02_top.png'),
    os.path.join(ROOT, 'out', 'previews', '03_lawn.png'),
    os.path.join(ROOT, 'out', 'single_check.png'),
    os.path.join(ROOT, 'out', 'single_check_top.png'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='*')
    ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'contact_sheet.jpg'))
    ap.add_argument('--cols', type=int, default=3)
    ap.add_argument('--cell', type=int, default=480)
    a = ap.parse_args()
    paths = a.images or [p for p in DEFAULT_INPUTS if os.path.exists(p)]
    if a.images:
        paths = [p if os.path.isabs(p) else os.path.join(ROOT, p) for p in paths]
    if not paths:
        raise SystemExit('no images found')
    cw = a.cell
    ch = int(cw * 0.65)
    cols = a.cols
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * cw, rows * ch), '#222')
    dr = ImageDraw.Draw(sheet)
    for k, p in enumerate(paths):
        try:
            im = Image.open(p).convert('RGB')
        except Exception as e:
            print('skip', p, e)
            continue
        im.thumbnail((cw, ch - 20))
        x = (k % cols) * cw
        y = (k // cols) * ch
        sheet.paste(im, (x + (cw - im.width) // 2, y + 20))
        dr.rectangle([x, y, x + cw, y + 18], fill=(0, 0, 0))
        dr.text((x + 6, y + 4), os.path.basename(p), fill=(255, 255, 255))
    q = 88
    for _ in range(6):
        sheet.save(a.out, quality=q)
        if os.path.getsize(a.out) <= 1_000_000 or q <= 55:
            break
        q -= 8
    print('contact sheet: %s  %dx%d  %.0f KB (q=%d)' % (
        a.out, sheet.width, sheet.height, os.path.getsize(a.out) / 1024.0, q))


if __name__ == '__main__':
    main()
