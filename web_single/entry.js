// 单文件版入口：three.js 由 esbuild 打包进来，模型（base64）与地标数据内联在 HTML 中。
// 查看器逻辑与 web 版共用 web/viewer.js（检测到 #glb-b64 / window.__LANDMARKS__ 时走内联数据）。
import '../web/viewer.js';
