# 第三方组件与许可声明 · Third-Party Notices

本项目（中山大学 · 广州校区南校园 3D 沙盘地图）的源码与发布产物包含以下第三方开源组件。
各组件的版权与许可声明如下；本项目代码本身的许可见 [LICENSE](./LICENSE)。

## 随仓库或发布产物分发的组件

### three.js r170

- **组件**：three.js r170 核心库及其 addons：`OrbitControls`、`GLTFLoader`、`BufferGeometryUtils`
- **用途**：网页查看器（`web/index.html`、`web/viewer.js`）与单文件离线产物
  （`dist/中山大学南校区3D沙盘.html`、GitHub Release `v1.0.0` 的 `sysu-south-campus-3d-map.html`）
- **获取方式**：`scripts/fetch_vendor.sh` 从 jsDelivr 拉取 `three@0.170.0` 到 `web/vendor/`
  （该目录被 `.gitignore` 忽略，不随仓库分发）；打包单文件时 three.js 被内联进 HTML
- **许可证**：MIT
- **版权声明**：Copyright © 2010-2024 three.js authors
- **项目主页**：<https://threejs.org/> · <https://github.com/mrdoob/three.js>

```text
The MIT License

Copyright © 2010-2024 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## 构建与运行依赖（不随仓库或发布产物分发）

以下工具仅用于生成或验证本项目，其代码与许可不包含在本仓库及发布产物中，在此仅作说明：

| 工具 | 用途 | 许可证 |
|---|---|---|
| esbuild 0.25.0 | `scripts/build_single_html.py` 打包单文件 HTML（经 `npx` 调用） | MIT |
| Blender 4.5 LTS | `scripts/build_scene.py` 程序化建模、导出 GLB 与渲染预览 | GPL-3.0-or-later |
| Python 3 / numpy / opencv-python / shapely / pytest | 地图数据提取与测试 | PSF / BSD-3-Clause / Apache-2.0 / BSD-3-Clause / MIT |

## 说明

- three.js 采用 MIT 许可，要求版权与许可声明随副本或重要部分一同保留。
  若单独分发单文件 HTML 产物（`dist/` 或 Release 附件），请一并附带本文件或等效声明。
- 校园官方地图、新闻报道与照片等参考资料的权利声明见 README 的
  「[参考资料](./README.md#参考资料)」与「[许可与声明](./README.md#许可与声明)」两节；
  本项目不随仓库分发这些原始资料。
