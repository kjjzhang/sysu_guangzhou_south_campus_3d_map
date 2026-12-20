// 中山大学南校园 3D 沙盘 · 共享查看器逻辑
// web/index.html（本地服务）与单文件版 web_single/entry.js（esbuild 打包）共用本文件。
import * as THREE from 'three';
import { OrbitControls } from './vendor/addons/controls/OrbitControls.js';
import { GLTFLoader } from './vendor/addons/loaders/GLTFLoader.js';

const app = document.getElementById('app');
// 触屏设备（手机/平板）：降低像素比与阴影贴图尺寸，减轻移动端 GPU 负担
const IS_COARSE = (typeof matchMedia === 'function') &&
  (matchMedia('(pointer: coarse)').matches || matchMedia('(hover: none)').matches);
// logarithmicDepthBuffer: 大场景 (近远 5..9000 m) 下保持深度精度，避免近共面贴片/屋面闪烁
const renderer = new THREE.WebGLRenderer({antialias:true, alpha:true, logarithmicDepthBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio, IS_COARSE ? 1.5 : 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.02;
app.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0xF1E9D8, 2600, 5200);
const camera = new THREE.PerspectiveCamera(42, innerWidth/innerHeight, 5, 9000);

// 灯光：暖阳光 + 天空/地面半球光
const hemi = new THREE.HemisphereLight(0xFFF8E8, 0xB9C2CC, 1.15); scene.add(hemi);
const sun = new THREE.DirectionalLight(0xFFF0D8, 2.4);
sun.position.set(700, 1000, 550); sun.castShadow = true;
const shadowSize = IS_COARSE ? 2048 : 4096;
sun.shadow.mapSize.set(shadowSize, shadowSize);
// Campus spans ~1790 x 1305 m centred near (-92, 0, -32) in three coords (three z = -blender y).
const sc = sun.shadow.camera;
sc.left=-1150; sc.right=1150; sc.top=1150; sc.bottom=-1150; sc.near=100; sc.far=3200;
sc.updateProjectionMatrix();
sun.shadow.bias = -0.0003; scene.add(sun);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI*0.47; controls.minDistance = 90; controls.maxDistance = 4600;
controls.autoRotate = true; controls.autoRotateSpeed = 0.45;
controls.target.set(-92, 10, -32);

// 触屏操作提示：首次触摸画面或 12 秒后自动淡出
const hintEl = document.getElementById('hint');
if(hintEl){
  const hideHint = ()=>hintEl.classList.add('gone');
  renderer.domElement.addEventListener('pointerdown', hideHint, {once:true});
  setTimeout(hideHint, 12000);
}

// ---- 相机预设 -----------------------------------------------------------------
// hero / top 根据模型包围盒自动取景（任意窗口比例下都把全校装进画面）；
// axis / lake 是手工近景机位。
const VIEWS = {
  hero: {pos:[620, 560, 760],   tgt:[-92, 0, -32], fit:true,  dir:[712, 560, 792], ty:10,
         pdir:[1065, 1300, 0]},  // 竖屏：东西向俯视约 50°，校园长轴竖放，画面更大
  top:  {pos:[-92, 2000, -30],  tgt:[-92, 0, -32], fit:true,  dir:[0, 1, 0.002],    ty:0,
         pdir:[0.002, 1, 0]},    // 竖屏：俯视图旋转 90°，长轴竖放
  axis: {pos:[12, 120, 330],    tgt:[12, 10, -80]},
  lake: {pos:[660.3, 150, 253.8], tgt:[480.3, 0, 73.8]},
};
let modelBox = null;
let sceneBoundary = null;   // 校界轮廓 [[x,y],...] 米制 (Blender 坐标)
let currentView = 'hero';

// 屏幕安全区（NDC 半幅）：左右 0.92、上下 0.80（顶部还有标题/按钮，靠居中留白）
const FIT_LIMITS = {x: 0.92, y: 0.80};

// 解析求相机距离：对每个包围盒角点求“刚好进入安全区”的最近距离，取最大；
// 再把瞄准点上下微调，使内容在安全区内垂直居中。
function computeFit(view){
  if(!modelBox) return null;
  const box = modelBox;
  const c = box.getCenter(new THREE.Vector3());
  const target = new THREE.Vector3(c.x, view.ty, c.z);
  const dir = new THREE.Vector3(...((innerHeight > innerWidth && view.pdir) ? view.pdir : view.dir)).normalize();
  const th = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const aspect = camera.aspect;
  const X = FIT_LIMITS.x, Y = FIT_LIMITS.y;
  // 只用地面以上（底板顶面 0）到最高点的角点：底板底 (-30 m) 在画面里被底板自身挡住，不该参与取景
  let corners = [];
  if(sceneBoundary && sceneBoundary.length >= 3){
    // 校界轮廓（柱状挤出：地面 y=0 与最高点两层）：比包围盒四角贴合得多
    const yTop = Math.max(box.max.y, 10);
    for(const [bx, by] of sceneBoundary){
      corners.push(new THREE.Vector3(bx, 0, -by));
      corners.push(new THREE.Vector3(bx, yTop, -by));
    }
  } else {
    const yLo = Math.max(box.min.y, 0);
    for(const x of [box.min.x, box.max.x])
      for(const y of [yLo, box.max.y])
        for(const z of [box.min.z, box.max.z])
          corners.push(new THREE.Vector3(x, y, z));
  }
  const right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), dir);
  if(right.lengthSq() < 1e-8) right.set(1, 0, 0);
  right.normalize();
  const upv = new THREE.Vector3().crossVectors(dir, right).normalize();
  const _fitCam = new THREE.PerspectiveCamera(camera.fov, aspect, 5, 9000);

  let pos = null, D = 0;
  for(let k = 0; k < 10; k++){
    D = 0;
    for(const p of corners){
      const v = p.clone().sub(target);
      const vx = v.dot(right), vy = v.dot(upv), q = v.dot(dir);
      D = Math.max(D,
        q + Math.abs(vx) / (X * th * aspect),
        q + Math.abs(vy) / (Y * th));
    }
    pos = target.clone().addScaledVector(dir, D);
    _fitCam.position.copy(pos); _fitCam.lookAt(target);
    _fitCam.updateMatrixWorld(true); _fitCam.updateProjectionMatrix();
    let ymin = 1e9, ymax = -1e9;
    for(const p of corners){
      const yy = p.clone().project(_fitCam).y;
      ymin = Math.min(ymin, yy); ymax = Math.max(ymax, yy);
    }
    const cy = (ymin + ymax) / 2;
    if(Math.abs(cy) < 0.01 || Math.abs(dir.y) > 0.97) break;  // 俯视时平移瞄准点不改变投影
    const dy = Math.max(-60, Math.min(60, cy * D * th * 0.6));
    target.y = Math.max(-160, target.y + dy);
  }
  return {pos, target};
}

function setView(name){
  const v = VIEWS[name]; if(!v) return;
  currentView = name;
  if(v.fit){
    const f = computeFit(v);
    if(f){ camera.position.copy(f.pos); controls.target.copy(f.target); }
    else { camera.position.set(...v.pos); controls.target.set(...v.tgt); }
  } else {
    camera.position.set(...v.pos); controls.target.set(...v.tgt);
  }
  controls.update(); renderer.render(scene, camera);
  document.querySelectorAll('#bar [data-view]').forEach(b=>b.classList.toggle('on', b.dataset.view===name));
}
document.querySelectorAll('#bar [data-view]').forEach(b=>b.onclick=()=>setView(b.dataset.view));
window.__setView = setView;
window.__cam = ()=>JSON.stringify({cam:camera.position.toArray().map(v=>Math.round(v)), tgt:controls.target.toArray().map(v=>Math.round(v))});

const btnRotate = document.getElementById('btnRotate');
btnRotate.onclick = ()=>{ controls.autoRotate = !controls.autoRotate; btnRotate.classList.toggle('on', controls.autoRotate);
  btnRotate.setAttribute('aria-pressed', String(controls.autoRotate)); };
const btnLabels = document.getElementById('btnLabels');
let labelsOn = true;
btnLabels.onclick = ()=>{ labelsOn = !labelsOn; btnLabels.classList.toggle('on', labelsOn);
  btnLabels.setAttribute('aria-pressed', String(labelsOn));
  labelEls.forEach(l=>l.style.display = labelsOn ? '' : 'none');
  leaderEls.forEach(l=>l.style.display = labelsOn ? '' : 'none'); };

// ---- 官方楼号图层（可开关；按屏幕尺寸阈值显示，避免远看糊成一片）-------------
let bldgEls = [];
let buildingNos = [];
let nosOn = true;
const btnNos = document.getElementById('btnNos');
btnNos.onclick = ()=>{ nosOn = !nosOn; btnNos.classList.toggle('on', nosOn);
  btnNos.setAttribute('aria-pressed', String(nosOn));
  if(!nosOn) for(const el of bldgEls) el.style.opacity = 0; };
function buildBuildingNos(list){
  buildingNos = list || [];
  const frag = document.createDocumentFragment();
  bldgEls = [];
  for(const b of buildingNos){
    const el = document.createElement('div'); el.className = 'bno';
    el.textContent = b.no;
    frag.appendChild(el); bldgEls.push(el);
  }
  document.body.appendChild(frag);
}
function updateBuildingNos(){
  if(!nosOn) return;
  if(!bldgEls.length && buildingNos.length) buildBuildingNos(buildingNos);
  if(!bldgEls.length) return;
  const th = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  for(let i = 0; i < bldgEls.length; i++){
    const b = buildingNos[i], el = bldgEls[i];
    v3.set(b.x, 10, -b.y);
    const dist = camera.position.distanceTo(v3);
    const halfpx = 14.0 / (dist * th) * (innerHeight / 2);   // 14 m 半径的屏幕像素
    if(halfpx < 10.5){ if(el.style.opacity !== '0') el.style.opacity = 0; continue; }
    v3.project(camera);
    if(v3.z >= 1){ el.style.opacity = 0; continue; }
    const x = (v3.x * 0.5 + 0.5) * innerWidth, y = (-v3.y * 0.5 + 0.5) * innerHeight;
    if(x < -20 || x > innerWidth + 20 || y < -20 || y > innerHeight + 20){ el.style.opacity = 0; continue; }
    el.style.left = x.toFixed(1) + 'px'; el.style.top = y.toFixed(1) + 'px';
    // 尺寸越大编号越清晰（近大远小）
    el.style.opacity = Math.min(1, (halfpx - 9.0) / 8.0).toFixed(2);
  }
}

// ---- 地标标签（HTML overlay + SVG 引线，逐帧投影）-------------------------------
let labelEls = [], leaderEls = [], landmarkIds = [];
const leadersSvg = document.getElementById('leaders');
const v3 = new THREE.Vector3();
const _placed = [];
const _obstacles = [];
const PAD = 5;

function measureObstacles(){
  _obstacles.length = 0;
  for(const id of ['title', 'bar', 'legend']){
    const el = document.getElementById(id);
    if(!el) continue;
    const r = el.getBoundingClientRect();
    if(r.width > 0 && r.height > 0) _obstacles.push({x:r.left - 4, y:r.top - 4, w:r.width + 8, h:r.height + 8});
  }
}

function buildLabels(landmarks){
  labelEls = []; leaderEls = []; landmarkIds = [];
  for(const lm of landmarks){
    const el = document.createElement('div'); el.className = 'label';
    el.innerHTML = `<b>${lm.name_zh}</b><span>${lm.name_en||''}</span>`;
    document.body.appendChild(el);
    el._lm = lm; el._w = 0; el._h = 0;
    labelEls.push(el); landmarkIds.push(lm.id);
    const NS = 'http://www.w3.org/2000/svg';
    const line = document.createElementNS(NS, 'line');
    const dot = document.createElementNS(NS, 'circle');
    dot.setAttribute('r', '2.6');
    leadersSvg.appendChild(line); leadersSvg.appendChild(dot);
    leaderEls.push({line, dot});
  }
  // 标签尺寸是静态的（内容不变），布局后量一次缓存下来
  requestAnimationFrame(()=>{
    for(const el of labelEls){ el._w = el.offsetWidth || 60; el._h = el.offsetHeight || 22; }
    measureObstacles();
  });
}

function intersects(a, b, pad){
  return a.x < b.x + b.w + pad && a.x + a.w + pad > b.x &&
         a.y < b.y + b.h + pad && a.y + a.h + pad > b.y;
}

// 候选摆位：标签中心相对锚点 (ax, ay) 的偏移，按偏好排序
function labelCandidates(w, h){
  const up = -(h/2 + 18), side = w/2 + 14;
  const fixed = [
    [0, up], [0, up - 27], [0, up - 54], [0, up - 81],
    [-side, -8], [side, -8],
    [-side, up], [side, up],
    [0, h/2 + 18], [0, h/2 + 45],
    [-side, -h/2 - 14], [side, -h/2 - 14],
    [0, up - 108], [0, up - 135],
    [-side, 18], [side, 18],
  ];
  // 中心区标签很密：再给 2~3.6 倍标签尺寸的环形候选位
  const rings = [];
  for(const rf of [2.0, 2.8, 3.6]){
    const rx = w * rf * 0.9 + 10, ry = h * rf + 12;
    for(let a = 0; a < 16; a++){
      const ang = -Math.PI/2 + (a - 8) * (Math.PI / 8);  // 从正上方开始向两侧展开
      rings.push([Math.cos(ang) * rx, Math.sin(ang) * ry - 6]);
    }
  }
  return fixed.concat(rings);
}

function updateLabels(){
  if(!labelEls.length) return;
  if(!labelsOn){
    for(const l of leaderEls){ l.line.style.display = 'none'; l.dot.style.display = 'none'; }
    return;
  }
  _placed.length = 0;
  const anchors = [];
  for(let i = 0; i < labelEls.length; i++){
    const lm = labelEls[i]._lm;
    // Blender(x,y,z) -> three(x, z, -y)
    v3.set(lm.anchor_m[0], 22, -lm.anchor_m[1]).project(camera);
    const ax = (v3.x*0.5+0.5)*innerWidth, ay = (-v3.y*0.5+0.5)*innerHeight;
    const visible = v3.z < 1 && ax > -10 && ax < innerWidth + 10 && ay > -10 && ay < innerHeight + 10;
    anchors.push({i, ax, ay, visible, ay0: lm.anchor_m[1]});
    if(!visible){
      labelEls[i].style.opacity = 0;
      leaderEls[i].line.style.display = 'none'; leaderEls[i].dot.style.display = 'none';
    }
  }
  // 稳定顺序：靠南（anchor y 小）的标签先放，布局在旋转时不会闪烁跳动
  const order = anchors.filter(a=>a.visible).sort((a,b)=>a.ay0 - b.ay0);
  const narrow = Math.min(innerWidth, innerHeight) <= 720;  // 手机窄屏：放不下就隐藏，不硬叠
  for(const o of order){
    const el = labelEls[o.i];
    const w = el._w || 70, h = el._h || 22;
    const cands = labelCandidates(w, h);
    let best = null, bestRect = null, bestCost = Infinity;
    for(const [dx, dy] of cands){
      const rect = {x: o.ax + dx - w/2, y: o.ay + dy - h/2, w, h};
      let cost = Math.hypot(dx, dy) * 0.02;   // 同冲突等级下偏向离锚点近的位置
      if(rect.x < 4 || rect.y < 4 || rect.x + rect.w > innerWidth - 4 || rect.y + rect.h > innerHeight - 4)
        cost += 1000;
      for(const p of _placed) if(intersects(rect, p, PAD)) cost += 400;
      for(const ob of _obstacles) if(intersects(rect, ob, 0)) cost += 1500;
      if(cost < bestCost){
        bestCost = cost; best = [dx, dy]; bestRect = rect;
        if(bestCost < 0.05) break;
      }
    }
    // 窄屏（手机）：所有候选都冲突、或只能被推到离锚点很远时，隐藏该标签；
    // 放大后锚点散开、周边有空位，标签会自然出现
    if(narrow && (bestCost >= 400 || Math.hypot(best[0], best[1]) > 80)){
      el.style.opacity = 0;
      leaderEls[o.i].line.style.display = 'none'; leaderEls[o.i].dot.style.display = 'none';
      continue;
    }
    // 全部候选都冲突时兜底：夹回屏幕内
    if(bestCost >= 1000){
      const x = Math.min(Math.max(bestRect.x, 4), innerWidth - 4 - w);
      const y = Math.min(Math.max(bestRect.y, 4), innerHeight - 4 - h);
      bestRect = {x, y, w, h};
    }
    _placed.push(bestRect);
    el.style.opacity = 1;
    el.style.left = (bestRect.x + w/2) + 'px';
    el.style.top  = (bestRect.y + h/2) + 'px';
    // 引线：锚点 -> 标签矩形边缘（沿中心连线截断）
    const cx = bestRect.x + w/2, cy = bestRect.y + h/2;
    let ddx = o.ax - cx, ddy = o.ay - cy;
    let ex = cx, ey = cy;
    if(ddx !== 0 || ddy !== 0){
      const tx = ddx !== 0 ? (w/2) / Math.abs(ddx) : Infinity;
      const ty = ddy !== 0 ? (h/2) / Math.abs(ddy) : Infinity;
      const t = Math.min(tx, ty);
      ex = cx + ddx * t; ey = cy + ddy * t;
    }
    const L = leaderEls[o.i];
    L.line.style.display = '';
    L.dot.style.display = '';
    L.line.setAttribute('x1', o.ax.toFixed(1)); L.line.setAttribute('y1', o.ay.toFixed(1));
    L.line.setAttribute('x2', ex.toFixed(1));   L.line.setAttribute('y2', ey.toFixed(1));
    L.dot.setAttribute('cx', o.ax.toFixed(1));  L.dot.setAttribute('cy', o.ay.toFixed(1));
  }
}

// 点击地标构件 → 闪烁对应标签（glTF extras 里的 userData.landmark）
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let modelRoot = null, downXY = null;
renderer.domElement.addEventListener('pointerdown', e=>{ downXY = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e=>{
  if(!downXY || !modelRoot) return;
  const moved = Math.hypot(e.clientX-downXY[0], e.clientY-downXY[1]);
  downXY = null;
  if(moved > 6) return; // drag, not a click
  pointer.set((e.clientX/innerWidth)*2-1, -(e.clientY/innerHeight)*2+1);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObject(modelRoot, true);
  for(const h of hits){
    let o = h.object, lid = null;
    while(o && o !== scene){
      if(o.userData && o.userData.landmark){ const v = o.userData.landmark; lid = (typeof v === 'string') ? v : (v && v.id); break; }
      o = o.parent;
    }
    if(lid){
      const el = labelEls.find(l=>l._lm.id === lid);
      if(el){
        el.classList.add('flash');
        clearTimeout(el._flashT);
        el._flashT = setTimeout(()=>el.classList.remove('flash'), 1400);
      }
      break;
    }
  }
});

function onModelLoaded(gltf){
  const root = gltf.scene;
  root.traverse(o=>{
    if(o.isMesh){ o.castShadow = true; o.receiveShadow = true; }
  });
  modelRoot = root;
  scene.add(root);
  modelBox = new THREE.Box3().setFromObject(root);
  setView(currentView || 'hero');
  document.getElementById('loading').classList.add('hide');
  window.__loaded = true;
}

function onProgress(ev){
  if(ev.total) document.getElementById('loading').textContent =
    `正在搭建沙盘模型 … ${Math.round(ev.loaded/ev.total*100)}%`;
}
function onLoadError(err){
  window.__error = String(err);
  document.getElementById('loading').textContent = '模型加载失败：' + err;
}

addEventListener('resize', ()=>{
  camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  measureObstacles();
  // 窄屏会隐藏英文副标签，宽度变了，重测一次标签尺寸
  for(const el of labelEls){ el._w = el.offsetWidth || 60; el._h = el.offsetHeight || 22; }
});

(async function boot(){
  let landmarks = (window.__LANDMARKS__ && window.__LANDMARKS__.landmarks) || null;
  if(window.__LANDMARKS__ && window.__LANDMARKS__.boundary_m) sceneBoundary = window.__LANDMARKS__.boundary_m;
  if(!landmarks){
    try{
      const r = await fetch('./landmarks.json');
      const j = await r.json();
      landmarks = j.landmarks || [];
      sceneBoundary = j.boundary_m || null;
    }catch(err){ console.warn('landmarks.json failed', err); landmarks = []; }
  }
  buildLabels(landmarks);
  measureObstacles();
  let bldgs = (window.__BUILDINGS__ && window.__BUILDINGS__.buildings) || null;
  if(!bldgs){
    try{
      const r = await fetch('./buildings.json');
      bldgs = (await r.json()).buildings || [];
    }catch(err){ bldgs = []; }
  }
  buildingNos = bldgs;
  // 先摆好默认机位（此时还没有包围盒，用静态值），加载完成后再自动取景
  camera.position.set(...VIEWS.hero.pos); controls.target.set(...VIEWS.hero.tgt);
  controls.update();

  const loader = new GLTFLoader();
  const b64el = document.getElementById('glb-b64');
  if(b64el){
    const b64 = b64el.textContent.replace(/\s+/g, '');
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for(let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    loader.parse(bytes.buffer, '', onModelLoaded, onLoadError);
  } else {
    loader.load('./model.glb', onModelLoaded, onProgress, onLoadError);
  }

  (function tick(){
    requestAnimationFrame(tick);
    controls.update();
    // 雾随相机距离放大：竖屏/俯视视角相机拉得很远时避免整座校园被雾洗白（PC 原距离下保持 2600..5200 不变）
    const camD = camera.position.distanceTo(controls.target);
    scene.fog.near = Math.max(2600, camD * 0.85);
    scene.fog.far = scene.fog.near * 2;
    // OrbitControls 只改了 camera.position/quaternion；先刷新 matrixWorld，
    // 让本帧的标签/楼号投影与渲染用的相机完全一致（否则拖动旋转时叠加层会滞后一帧）
    camera.updateMatrixWorld(true);
    updateLabels();
    updateBuildingNos();
    renderer.render(scene, camera);
  })();
})();

window.__viewer = {THREE, scene, camera, renderer, controls, setView: (n)=>setView(n),
  getBox: ()=>modelBox && {min:modelBox.min.toArray(), max:modelBox.max.toArray()},
  fitInfo: (n)=>{const f=computeFit(VIEWS[n]); return f && {pos:f.pos.toArray().map(Math.round), tgt:f.target.toArray().map(Math.round), D: Math.round(f.pos.distanceTo(f.target))};}};
