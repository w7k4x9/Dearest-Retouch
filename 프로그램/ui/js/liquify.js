/* 포토샵 픽셀 유동화 (Liquify) — 60fps 실시간 캔버스 변형 + 원본 해상도 저장
 * 도구: 밀기(push/W), 오목/축소(pucker/S), 볼록/확대(bloat/B), 복원(restore/R)
 * 단축키: [ / ] 붓 크기 · Ctrl+Z 실행취소 · Space 누르는 동안 원본 비교 · 우클릭 드래그 이동 · 휠 확대 */
window.LIQUIFY = (() => {
  let active = false;
  let tool = 'push';      // 'push' | 'pucker' | 'bloat' | 'restore'
  let brushPct = 8;       // 가로 너비 대비 반지름 % (2 ~ 24%)
  let strength = 0.45;    // 압력 0.1 ~ 1.0
  let W = 0, H = 0;       // 캔버스 작업 해상도 (최대 1100px)
  let srcPixels = null;   // 원본 Uint8ClampedArray (W*H*4)
  let outImage = null;    // 출력 ImageData
  let dispX = null;       // Float32Array (W*H)
  let dispY = null;       // Float32Array (W*H)
  let ops = [];           // 원본 저장용 기록 [{t,x,y,dx,dy,r,s}]
  let undoStack = [];     // [{dx: Float32Array, dy: Float32Array, opsLen: number}]
  let holdOrig = false;
  let drawing = false;
  let lastPt = null;
  let repeatTimer = null;
  let curPath = null;
  let scale = 1, tx = 0, ty = 0;
  let panDrag = null;

  function init() {
    $$('#liqToolSeg button').forEach(b => {
      b.onclick = () => setTool(b.dataset.t);
    });
    $('#liqSize').oninput = e => {
      brushPct = parseFloat(e.target.value);
      $('#vLiqSize').textContent = Math.round(brushPct) + '%';
      updateCursorSize();
    };
    $('#liqStr').oninput = e => {
      strength = parseFloat(e.target.value);
      $('#vLiqStr').textContent = Math.round(strength * 100) + '%';
    };
    $('#btnLiqUndo').onclick = undo;
    $('#btnLiqReset').onclick = resetAll;
    $('#btnLiqSave').onclick = saveToOriginal;

    $('#liqZIn').onclick = () => setScale(scale * 1.25);
    $('#liqZOut').onclick = () => setScale(scale / 1.25);
    $('#liqZFit').onclick = fit;
    $('#liqZ1').onclick = () => setScale(2);

    bindCanvas();
  }

  function setTool(t) {
    tool = t;
    $$('#liqToolSeg button').forEach(x => x.classList.toggle('active', x.dataset.t === t));
  }

  function fit() { scale = 1; tx = 0; ty = 0; applyTransform(); }
  function setScale(s) {
    scale = Math.max(0.5, Math.min(6, s));
    if (scale <= 1.01) { scale = 1; tx = 0; ty = 0; }
    applyTransform();
  }
  function applyTransform() {
    const inner = $('#liqInner');
    if (inner) inner.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
    if ($('#liqZPct')) $('#liqZPct').textContent = scale <= 1.01 ? '맞춤' : Math.round(scale * 100) + '%';
    updateCursorSize();
  }

  function updateCursorSize() {
    const cv = $('#liqCanvas'), cur = $('#liqCursor');
    if (!cv || !cur || !W) return;
    const rect = cv.getBoundingClientRect();
    const d = Math.max(8, (brushPct / 100) * rect.width * 2);
    cur.style.width = d + 'px';
    cur.style.height = d + 'px';
  }

  function updateButtons() {
    $('#btnLiqUndo').disabled = undoStack.length === 0;
    $('#btnLiqReset').disabled = ops.length === 0;
    $('#btnLiqSave').disabled = ops.length === 0;
    if ($('#liqOpsInfo')) {
      $('#liqOpsInfo').textContent = ops.length ? `수정 획 ${undoStack.length}개 적용됨 (Space: 원본 비교)` : '얼굴·턱선·눈·어깨를 브러시로 드래그해 자연스럽게 밀어보세요';
    }
  }

  function pushUndoSnapshot() {
    if (!dispX || !dispY) return;
    undoStack.push({
      dx: new Float32Array(dispX),
      dy: new Float32Array(dispY),
      opsLen: ops.length,
    });
    if (undoStack.length > 25) undoStack.shift();
  }

  function undo() {
    if (!undoStack.length) return;
    const snap = undoStack.pop();
    dispX.set(snap.dx);
    dispY.set(snap.dy);
    ops.length = snap.opsLen;
    renderRegion(0, 0, W, H);
    updateButtons();
  }

  function resetAll() {
    if (!dispX || !ops.length) return;
    pushUndoSnapshot();
    dispX.fill(0);
    dispY.fill(0);
    ops = [];
    renderRegion(0, 0, W, H);
    updateButtons();
    toast('유동화 변경을 초기화했어요');
  }

  function setHoldOrig(on) {
    if (!active || !srcPixels) return;
    const next = !!on;
    if (holdOrig === next) return;
    holdOrig = next;
    const cv = $('#liqCanvas');
    const ctx = cv.getContext('2d');
    if (holdOrig) {
      ctx.putImageData(new ImageData(srcPixels, W, H), 0, 0);
    } else {
      renderRegion(0, 0, W, H);
    }
  }

  /* 핵심 60fps 변형 연산 (Python touch.liquify_apply_rgb 와 100% 동일 수식!) */
  function sampleDisp(arr, sx, sy) {
    const x0 = Math.max(0, Math.min(W - 1, sx | 0));
    const y0 = Math.max(0, Math.min(H - 1, sy | 0));
    const x1 = Math.min(W - 1, x0 + 1);
    const y1 = Math.min(H - 1, y0 + 1);
    const fx = sx - x0, fy = sy - y0;
    const r0 = y0 * W, r1 = y1 * W;
    const v00 = arr[r0 + x0], v10 = arr[r0 + x1];
    const v01 = arr[r1 + x0], v11 = arr[r1 + x1];
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
  }

  function applyOp(op) {
    if (!dispX || !W) return;
    const cx = op.x * W;
    const cy = op.y * W;
    const rad = Math.max(2, op.r * W);
    const st = op.s;
    const x0 = Math.max(0, Math.floor(cx - rad));
    const x1 = Math.min(W, Math.ceil(cx + rad) + 1);
    const y0 = Math.max(0, Math.floor(cy - rad));
    const y1 = Math.min(H, Math.ceil(cy + rad) + 1);
    const bw = x1 - x0, bh = y1 - y0;
    if (bw <= 0 || bh <= 0) return;

    const invR = 1 / rad;
    if (op.t === 'restore') {
      const kMul = 0.28 + 0.55 * st;
      for (let y = y0; y < y1; y++) {
        const ry = (y - cy) * invR;
        const ry2 = ry * ry;
        const row = y * W;
        for (let x = x0; x < x1; x++) {
          const rx = (x - cx) * invR;
          const d2 = rx * rx + ry2;
          if (d2 >= 1) continue;
          const t = 1 - d2;
          const k = Math.min(1, t * t * kMul);
          const idx = row + x;
          dispX[idx] *= (1 - k);
          dispY[idx] *= (1 - k);
        }
      }
    } else {
      const tmpX = new Float32Array(bw * bh);
      const tmpY = new Float32Array(bw * bh);
      const isPush = op.t === 'push';
      const vx = isPush ? op.dx * W * (0.35 + 0.65 * st) : 0;
      const vy = isPush ? op.dy * W * (0.35 + 0.65 * st) : 0;
      const sign = op.t === 'pucker' ? 1 : -1;
      const ampMul = sign * rad * 0.14 * st;

      for (let y = y0; y < y1; y++) {
        const ry = (y - cy) * invR;
        const ry2 = ry * ry;
        const row = y * W;
        const lrow = (y - y0) * bw;
        for (let x = x0; x < x1; x++) {
          const rx = (x - cx) * invR;
          const d2 = rx * rx + ry2;
          const lidx = lrow + (x - x0);
          if (d2 >= 1) {
            tmpX[lidx] = dispX[row + x];
            tmpY[lidx] = dispY[row + x];
            continue;
          }
          const t = 1 - d2;
          const fall = t * t;
          const stepX = isPush ? (-vx * fall) : (rx * ampMul * fall);
          const stepY = isPush ? (-vy * fall) : (ry * ampMul * fall);
          const sx = Math.max(0, Math.min(W - 1, x + stepX));
          const sy = Math.max(0, Math.min(H - 1, y + stepY));
          tmpX[lidx] = sampleDisp(dispX, sx, sy) + stepX;
          tmpY[lidx] = sampleDisp(dispY, sx, sy) + stepY;
        }
      }
      for (let y = y0; y < y1; y++) {
        const row = y * W;
        const lrow = (y - y0) * bw;
        for (let x = x0; x < x1; x++) {
          dispX[row + x] = tmpX[lrow + (x - x0)];
          dispY[row + x] = tmpY[lrow + (x - x0)];
        }
      }
    }

    ops.push(op);
    if (!holdOrig) renderRegion(x0, y0, x1, y1);
  }

  /* 변경된 브러시 사각형 영역만 빌리니어 샘플링 재렌더 (1ms 미만!) */
  function renderRegion(x0, y0, x1, y1) {
    if (!srcPixels || !outImage) return;
    const dst = outImage.data;
    const src = srcPixels;
    const wm1 = W - 1, hm1 = H - 1;
    for (let y = y0; y < y1; y++) {
      const row = y * W;
      for (let x = x0; x < x1; x++) {
        const idx = row + x;
        let sx = x + dispX[idx];
        let sy = y + dispY[idx];
        if (sx < 0) sx = 0; else if (sx > wm1) sx = wm1;
        if (sy < 0) sy = 0; else if (sy > hm1) sy = hm1;
        const ix = sx | 0, iy = sy | 0;
        const ix1 = ix < wm1 ? ix + 1 : wm1;
        const iy1 = iy < hm1 ? iy + 1 : hm1;
        const fx = sx - ix, fy = sy - iy;
        const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy, w11 = fx * fy;
        const p00 = (iy * W + ix) * 4, p10 = (iy * W + ix1) * 4;
        const p01 = (iy1 * W + ix) * 4, p11 = (iy1 * W + ix1) * 4;
        const o = idx * 4;
        dst[o]     = src[p00] * w00 + src[p10] * w10 + src[p01] * w01 + src[p11] * w11;
        dst[o + 1] = src[p00 + 1] * w00 + src[p10 + 1] * w10 + src[p01 + 1] * w01 + src[p11 + 1] * w11;
        dst[o + 2] = src[p00 + 2] * w00 + src[p10 + 2] * w10 + src[p01 + 2] * w01 + src[p11 + 2] * w11;
        dst[o + 3] = 255;
      }
    }
    const cv = $('#liqCanvas');
    cv.getContext('2d').putImageData(outImage, 0, 0, x0, y0, x1 - x0, y1 - y0);
  }

  function bindCanvas() {
    const box = $('#liqCanvasBox');
    const cv = $('#liqCanvas');
    const cur = $('#liqCursor');
    if (!box || !cv) return;

    const getNorm = e => {
      const r = cv.getBoundingClientRect();
      return {
        x: (e.clientX - r.left) / Math.max(r.width, 1),
        y: (e.clientY - r.top) / Math.max(r.width, 1),
      };
    };

    box.addEventListener('wheel', e => {
      if (e.target.closest('.zoom-bar')) return;
      e.preventDefault();
      setScale(scale * (e.deltaY < 0 ? 1.15 : 1 / 1.15));
    }, { passive: false });

    cv.oncontextmenu = e => e.preventDefault();
    cv.onpointerenter = () => { if (cur) { updateCursorSize(); cur.style.display = 'block'; } };
    cv.onpointerleave = () => { if (cur && !drawing) cur.style.display = 'none'; };

    box.onpointermove = e => {
      if (cur && cur.style.display === 'block') {
        const sr = box.getBoundingClientRect();
        cur.style.left = (e.clientX - sr.left) + 'px';
        cur.style.top = (e.clientY - sr.top) + 'px';
      }
      if (panDrag) {
        tx = panDrag.tx + (e.clientX - panDrag.x);
        ty = panDrag.ty + (e.clientY - panDrag.y);
        applyTransform();
      }
    };
    box.onpointerup = () => { panDrag = null; };

    cv.onpointerdown = e => {
      if (!srcPixels) return;
      if (e.button === 2 || e.button === 1) {
        e.preventDefault();
        panDrag = { x: e.clientX, y: e.clientY, tx, ty };
        box.setPointerCapture(e.pointerId);
        return;
      }
      if (e.button !== 0) return;
      e.preventDefault();
      cv.setPointerCapture(e.pointerId);
      pushUndoSnapshot();
      drawing = true;
      lastPt = getNorm(e);

      if (tool === 'pucker' || tool === 'bloat' || tool === 'restore') {
        const dab = () => {
          if (!drawing || !lastPt) return;
          applyOp({ t: tool, x: lastPt.x, y: lastPt.y, r: brushPct / 100, s: strength });
          updateButtons();
        };
        dab();
        clearInterval(repeatTimer);
        repeatTimer = setInterval(dab, 55);
      }
    };

    cv.onpointermove = e => {
      if (cur) {
        const sr = box.getBoundingClientRect();
        cur.style.left = (e.clientX - sr.left) + 'px';
        cur.style.top = (e.clientY - sr.top) + 'px';
        cur.style.display = 'block';
      }
      if (!drawing || !lastPt) return;
      const pt = getNorm(e);
      if (tool === 'push') {
        const dx = pt.x - lastPt.x, dy = pt.y - lastPt.y;
        const dist = Math.hypot(dx, dy);
        const stepSize = Math.max(0.002, (brushPct / 100) * 0.22);
        if (dist >= 0.0012) {
          const steps = Math.max(1, Math.ceil(dist / stepSize));
          const sx = dx / steps, sy = dy / steps;
          for (let i = 1; i <= steps; i++) {
            applyOp({
              t: 'push',
              x: lastPt.x + sx * i,
              y: lastPt.y + sy * i,
              dx: sx,
              dy: sy,
              r: brushPct / 100,
              s: strength,
            });
          }
          lastPt = pt;
          updateButtons();
        }
      } else {
        lastPt = pt;
      }
    };

    cv.onpointerup = () => {
      drawing = false;
      lastPt = null;
      clearInterval(repeatTimer);
      updateButtons();
    };
  }

  async function loadImage(path) {
    curPath = path;
    ops = [];
    undoStack = [];
    holdOrig = false;
    srcPixels = null;
    updateButtons();
    if (!path) return;

    const url = await api('raw_url', path, 1100);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (curPath !== path) return;
      W = img.naturalWidth;
      H = img.naturalHeight;
      const cv = $('#liqCanvas');
      cv.width = W;
      cv.height = H;
      const ctx = cv.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, W, H);
      const idata = ctx.getImageData(0, 0, W, H);
      srcPixels = new Uint8ClampedArray(idata.data);
      outImage = ctx.createImageData(W, H);
      outImage.data.set(srcPixels);
      dispX = new Float32Array(W * H);
      dispY = new Float32Array(W * H);
      fit();
      updateButtons();
    };
    img.src = url;
  }

  async function saveToOriginal() {
    if (!curPath || !ops.length) return;
    $('#btnLiqSave').disabled = true;
    $('#naiSpinTxt').textContent = '원본 해상도에 픽셀 유동화 적용 중…';
    $('#naiSpin').classList.add('show');
    try {
      const r = await api('liquify_apply', curPath, ops);
      if (!r.ok) {
        toast(r.why || '저장 실패', 'bad');
        return;
      }
      toast('픽셀 유동화를 원본에 저장했어요 (이전\\픽셀유동화에 자동 백업됨)', 'good');
      await loadImage(curPath);
      if (window.NAI) window.NAI.reloadImage(curPath, r.raw_url);
      await refreshFiles();
    } finally {
      $('#naiSpin').classList.remove('show');
      updateButtons();
    }
  }

  function setActive(on) {
    active = !!on;
    if (active && APP.curPath && curPath !== APP.curPath) {
      loadImage(APP.curPath);
    }
    updateCursorSize();
  }

  function onKeyDown(e) {
    if (!active) return false;
    if (e.code === 'Space') { e.preventDefault(); setHoldOrig(true); return true; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return true; }
    if (e.key === '[') {
      brushPct = Math.max(2, brushPct - 1.5);
      $('#liqSize').value = brushPct; $('#vLiqSize').textContent = Math.round(brushPct) + '%';
      if (window.syncRangeFill) window.syncRangeFill($('#liqSize'));
      updateCursorSize(); return true;
    }
    if (e.key === ']') {
      brushPct = Math.min(24, brushPct + 1.5);
      $('#liqSize').value = brushPct; $('#vLiqSize').textContent = Math.round(brushPct) + '%';
      if (window.syncRangeFill) window.syncRangeFill($('#liqSize'));
      updateCursorSize(); return true;
    }
    const k = e.key.toLowerCase();
    if (k === 'w') { setTool('push'); return true; }
    if (k === 's') { setTool('pucker'); return true; }
    if (k === 'b') { setTool('bloat'); return true; }
    if (k === 'r') { setTool('restore'); return true; }
    if (e.key === '0') { fit(); return true; }
    return false;
  }

  return { init, setActive, loadImage, setHoldOrig, onKeyDown };
})();
