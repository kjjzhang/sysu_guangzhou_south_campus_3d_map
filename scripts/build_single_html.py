"""把网页查看器打包成单个可双击打开的 HTML（three.js + 模型 + 地标数据全部内联）。

用法: /c/Python314/python scripts/build_single_html.py
产物:
  dist/中山大学南校区3D沙盘.html （file:// 直接打开，无需服务器/网络）
  docs/index.html               （与 dist 同内容，供 GitHub Pages 在线演示）

步骤:
1. esbuild 打包 web_single/entry.js（依赖 web/vendor/ 下已下载的 three r170）→ web_single/bundle.js
2. 以 web/index.html 为模板，去掉 importmap 与 module 脚本，注入：
   - window.__LANDMARKS__  (web/landmarks.json)
   - <script id="glb-b64" type="text/plain"> (web/model.glb → base64)
   - 打包后的 bundle（IIFE）
"""
import base64
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, 'web')
SINGLE = os.path.join(ROOT, 'web_single')
DIST = os.path.join(ROOT, 'dist')
OUT_NAME = '中山大学南校区3D沙盘.html'


def run_esbuild():
    bundle = os.path.join(SINGLE, 'bundle.js')
    cmd = [
        'npx', '--yes', 'esbuild@0.25.0',
        os.path.join(SINGLE, 'entry.js'),
        '--bundle', '--minify', '--format=iife', '--legal-comments=none',
        '--alias:three=./web/vendor/three.module.js',
        '--outfile=' + bundle,
    ]
    # npx is a .cmd on Windows -> call through the shell
    r = subprocess.run(' '.join('"%s"' % c if ' ' in c else c for c in cmd),
                       cwd=ROOT, shell=True, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit('esbuild failed')
    return bundle


def main():
    os.makedirs(DIST, exist_ok=True)
    bundle = run_esbuild()
    with open(bundle, 'r', encoding='utf-8') as f:
        js = f.read()
    # 防止 JS 里出现 </script> 提前闭合内联脚本（base64 无 '<'，JSON 由 json.dumps 转义）
    js_safe = js.replace('</script', '<\\/script')

    with open(os.path.join(WEB, 'index.html'), 'r', encoding='utf-8') as f:
        html = f.read()
    # 去掉 importmap
    html = re.sub(r'<script type="importmap">.*?</script>\s*', '', html, flags=re.S)
    # 用内联脚本替换 module 脚本
    m = re.search(r'<script type="module">.*?</script>', html, flags=re.S)
    if not m:
        raise SystemExit('module script block not found in web/index.html')

    with open(os.path.join(WEB, 'landmarks.json'), 'r', encoding='utf-8') as f:
        landmarks = json.load(f)
    with open(os.path.join(WEB, 'model.glb'), 'rb') as f:
        glb_b64 = base64.b64encode(f.read()).decode('ascii')
    bldgs_path = os.path.join(WEB, 'buildings.json')
    buildings = {}
    if os.path.exists(bldgs_path):
        with open(bldgs_path, 'r', encoding='utf-8') as f:
            buildings = json.load(f)

    replacement = (
        '<script>window.__LANDMARKS__ = %s;</script>\n'
        '<script>window.__BUILDINGS__ = %s;</script>\n'
        '<script id="glb-b64" type="text/plain">%s</script>\n'
        '<script>%s</script>'
    ) % (json.dumps(landmarks, ensure_ascii=False), json.dumps(buildings, ensure_ascii=False),
         glb_b64, js_safe)
    html = html[:m.start()] + replacement + html[m.end():]

    out = os.path.join(DIST, OUT_NAME)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(html)
    print('wrote', out)
    # 同步到 docs/index.html：GitHub Pages 在线演示（main 分支 /docs 目录发布）
    pages_out = os.path.join(ROOT, 'docs', 'index.html')
    os.makedirs(os.path.dirname(pages_out), exist_ok=True)
    with open(pages_out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(html)
    print('wrote', pages_out, '(GitHub Pages)')
    print('size MB: %.2f' % (os.path.getsize(out) / 1e6))
    print('bundle KB: %.0f' % (len(js) / 1024))


if __name__ == '__main__':
    main()
