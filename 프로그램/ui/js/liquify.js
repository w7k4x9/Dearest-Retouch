/* 포토샵 픽셀 유동화 (Liquify) + 고정 칠하기 + 광택 지우개 + 배경 보호 (LaMa / NAI API)
 * 도구: 밀기(W), 오목(S), 볼록(B), 고정(F), 광택지우개(E), 복원(R)
 * 단축키: [ / ] 붓 크기 · Ctrl+Z 실행취소 · Space 누르는 동안 원본 비교 · 우클릭 드래그 이동 · 휠 확대 */
window.LIQUIFY = (() => {
  let active = false;
  let tool = 'push';      // 'push' | 'pucker' | 'bloat' | 'fix' | 'erase' | 'restore'
  let brushPct = 8;       // 가로 너비 대비 반지름 % (1 ~ 24%)
  let strength = 0.45;    // 압력 0.1 ~ 1.0
  let W = 0, H = 0;       // 캔버스 작업 해상도 (최대 1100px)
  let srcPixels = null;   // 원본 Uint8ClampedArray (W*H*4)
  let outImage = null;    // 출력 ImageData
  let dispX = null;       // Float32Array (W*H)
  let dispY = null;       // Float32Array (W*H)
  let fixMask = null;     // Float32Array (W*H) 0..1 고정 보호 영역
  let eraseAlpha = null;  // Float32Array (W*H) 0..1 광택 지우개 마스크 (실시간 미리보기용)
  let eraseRgb = null;    // Uint8ClampedArray (W*H*3) 광택 지우개 채움 색
  let ops = [];           // 원본 저장용 기록 [{t,x,y,dx,dy,r,s}]
  let undoStack = [];     // [{dx, dy, fix, ea, er, opsLen}]
  let holdOrig = false;
  let drawing = false;
  let lastPt = null;
  let repeatTimer = null;
  let curPath = null;
  let scale = 1, tx = 0, ty = 0;
  let panDrag = null;
  let previewCandId = null;
  let inPreview = false;

  function init() {
    $$('#liqToolSeg button').forEach(b => {
      b.onclick = () => setTool(b.dataset.t);
    });
    $('#liqSize').oninput = e => {
      brushPct = parseFloat(e.target.value);
      $('#vLiqSize').textContent = (brushPct < 3 ? brushPct.toFixed(1) : Math.round(brushPct)) + '%';
      updateCursorSize();
    };
    $('#liqStr').oninput = e => {
      strength = parseFloat(e.target.value);
      $('#vLiqStr').textContent = Math.round(strength * 100) + '%';
    };
    $('#btnLiqUndo').onclick = undo;
    $('#btnLiqReset').onclick = resetAll;
    $('#btnLiqSave').onclick = saveToOriginal;
    if ($('#btnLiqClearFix')) $('#btnLiqClearFix').onclick = clearFixMask;
    if ($('#btnLiqPreview')) $('#btnLiqPreview').onclick = previewWithBgProtect;
    if ($('#btnLiqBackEdit')) $('#btnLiqBackEdit').onclick = exitPreview;

    if ($('#liqCharOnly')) {
      $('#liqCharOnly').onchange = () => {
        const on = $('#liqCharOnly').checked;
        if ($('#liqFillBox')) $('#liqFillBox').classList.toggle('hidden', !on);
        if ($('#liqBgTag')) {
          $('#liqBgTag').textContent = on ? '배경 보호' : '전체 변형';
          $('#liqBgTag').classList.toggle('on', on);
        }
        invalidatePreview();
        updateButtons();
      };
    }
    if ($('#liqFillMode')) {
      $('#liqFillMode').onchange = () => {
        invalidatePreview();
        updateButtons();
      };
    }

    $('#liqZIn').onclick = () => setScale(scale * 1.25);
    $('#liqZOut').onclick = () => setScale(scale / 1.25);
    $('#liqZFit').onclick = fit;
    $('#liqZ1').onclick = () => setScale(2);

    bindCanvas();
  }

  function setTool(t) {
    tool = t;
    $$('#liqToolSeg button').forEach(x => x.classList.toggle('active', x.dataset.t === t));
    const cur = $('#liqCursor');
    if (cur) {
      cur.classList.toggle('fix', t === 'fix');
      cur.classList.toggle('erase', t === 'erase');
    }
    // 광택 지우개 선택 시 브러시가 너무 크면 2.5%로 자동 축소해 바로 쓰기 편하게
    if (t === 'erase' && brushPct > 5) {
      brushPct = 2.5;
      $('#liqSize').value = brushPct;
      $('#vLiqSize').textContent = '2.5%';
      if (window.syncRangeFill) window.syncRangeFill($('#liqSize'));
      updateCursorSize();
    }
    if (inPreview) exitPreview();
  }

  function invalidatePreview() {
    previewCandId = null;
    if (inPreview) exitPreview();
  }

  function exitPreview() {
    inPreview = false;
    const im = $('#liqPrevImg');
    if (im) im.classList.add('hidden');
    if ($('#btnLiqBackEdit')) $('#btnLiqBackEdit').classList.add('hidden');
    if (srcPixels && !holdOrig) renderRegion(0, 0, W, H);
    updateButtons();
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
    const d = Math.max(6, (brushPct / 100) * rect.width * 2);
    cur.style.width = d + 'px';
    cur.style.height = d + 'px';
  }

  function hasFixPainted() {
    if (!fixMask) return false;
    for (let i = 0; i < fixMask.length; i += 7) {
      if (fixMask[i] > 0.02) return true;
    }
    return false;
  }

  function hasEffectiveOps() {
    return ops.some(o => o.t === 'push' || o.t === 'pucker' || o.t === 'bloat' || o.t === 'erase');
  }

  function updateButtons() {
    const hasOps = ops.length > 0;
    const eff = hasEffectiveOps();
    const charOn = !$('#liqCharOnly') || $('#liqCharOnly').checked;
    $('#btnLiqUndo').disabled = undoStack.length === 0;
    $('#btnLiqReset').disabled = !hasOps;
    $('#btnLiqSave').disabled = !eff && !previewCandId;
    if ($('#btnLiqPreview')) {
      $('#btnLiqPreview').disabled = !eff || !charOn;
      const fm = $('#liqFillMode') ? $('#liqFillMode').value : 'lama';
      $('#btnLiqPreview').textContent = fm === 'nai' ? 'NAI 빈 배경 메우기 미리보기' : '배경 보호 결과 미리보기';
    }
    if ($('#btnLiqClearFix')) $('#btnLiqClearFix').classList.toggle('hidden', !hasFixPainted());
    if ($('#liqOpsInfo')) {
      const nFix = ops.filter(o => o.t === 'fix').length;
      const nEr = ops.filter(o => o.t === 'erase').length;
      if (inPreview) {
        $('#liqOpsInfo').textContent = '배경 보호 적용 결과 확인 중 (Space: 원본 비교)';
      } else if (hasOps) {
        const parts = [`획 ${undoStack.length}개`];
        if (nFix) parts.push('고정 보호 ON');
        if (nEr) parts.push('광택 지우개');
        $('#liqOpsInfo').textContent = parts.join(' · ') + ' (Space: 원본 비교)';
      } else {
        $('#liqOpsInfo').textContent = '드래그해서 턱선·어깨·광택을 다듬으세요.';
      }
    }
    if ($('#btnLiqSave')) {
      $('#btnLiqSave').textContent = previewCandId ? '이 미리보기 결과 원본에 저장' : '원본에 적용 저장';
    }
  }

  function pushUndoSnapshot() {
    if (!dispX || !dispY || !fixMask || !eraseAlpha || !eraseRgb) return;
    undoStack.push({
      dx: new Float32Array(dispX),
      dy: new Float32Array(dispY),
      fix: new Float32Array(fixMask),
      ea: new Float32Array(eraseAlpha),
      er: new Uint8ClampedArray(eraseRgb),
      opsLen: ops.length,
    });
    if (undoStack.length > 20) undoStack.shift();
  }

  function undo() {
    if (!undoStack.length) return;
    invalidatePreview();
    const snap = undoStack.pop();
    dispX.set(snap.dx);
    dispY.set(snap.dy);
    fixMask.set(snap.fix);
    eraseAlpha.set(snap.ea);
    eraseRgb.set(snap.er);
    ops.length = snap.opsLen;
    renderRegion(0, 0, W, H);
    updateButtons();
  }

  function clearFixMask() {
    if (!fixMask || !hasFixPainted()) return;
    invalidatePreview();
    pushUndoSnapshot();
    fixMask.fill(0);
    ops.push({ t: 'clear_fix' });
    renderRegion(0, 0, W, H);
    updateButtons();
    toast('고정 보호 영역을 지웠어요');
  }

  function resetAll() {
    if (!dispX || !ops.length) return;
    invalidatePreview();
    pushUndoSnapshot();
    dispX.fill(0);
    dispY.fill(0);
    fixMask.fill(0);
    eraseAlpha.fill(0);
    ops = [];
    renderRegion(0, 0, W, H);
    updateButtons();
    toast('유동화·광택 지우개 변경을 초기화했어요');
  }

  function setHoldOrig(on) {
    if (!active || !srcPixels) return;
    const next = !!on;
    if (holdOrig === next) return;
    holdOrig = next;
    const cv = $('#liqCanvas');
    const ctx = cv.getContext('2d');
    const pImg = $('#liqPrevImg');
    if (holdOrig) {
      if (inPreview && pImg) pImg.classList.add('hidden');
      ctx.putImageData(new ImageData(srcPixels, W, H), 0, 0);
    } else {
      if (inPreview && pImg) pImg.classList.remove('hidden');
      else renderRegion(0, 0, W, H);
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
    if (inPreview || previewCandId) invalidatePreview();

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
    if (op.t === 'fix') {
      for (let y = y0; y < y1; y++) {
        const ry = (y - cy) * invR;
        const ry2 = ry * ry;
        const row = y * W;
        for (let x = x0; x < x1; x++) {
          const rx = (x - cx) * invR;
          const d2 = rx * rx + ry2;
          if (d2 >= 1) continue;
          const kf = Math.min(1, (1 - d2) * 2.2);
          const idx = row + x;
          if (kf > fixMask[idx]) fixMask[idx] = kf;
        }
      }
    } else if (op.t === 'erase') {
      // 원 바깥 링(1.05R ~ 1.5R)의 색 평균을 구해 안쪽 광택을 부드럽게 덮음 (저장 시엔 Telea 인페인트 정밀 적용)
      const rOut = rad * 1.5;
      const rx0 = Math.max(0, Math.floor(cx - rOut));
      const rx1 = Math.min(W, Math.ceil(cx + rOut) + 1);
      const ry0 = Math.max(0, Math.floor(cy - rOut));
      const ry1 = Math.min(H, Math.ceil(cy + rOut) + 1);
      const curData = outImage.data;
      let sr = 0, sg = 0, sb = 0, cnt = 0;
      for (let y = ry0; y < ry1; y++) {
        const dy = y - cy;
        const row = y * W;
        for (let x = rx0; x < rx1; x++) {
          const dx = x - cx;
          const d2 = (dx * dx + dy * dy) * invR * invR;
          if (d2 >= 1.05 && d2 <= 2.25) {
            const o = (row + x) * 4;
            sr += curData[o]; sg += curData[o + 1]; sb += curData[o + 2];
            cnt++;
          }
        }
      }
      if (cnt > 0) {
        const ar = sr / cnt, ag = sg / cnt, ab = sb / cnt;
        for (let y = y0; y < y1; y++) {
          const ry = (y - cy) * invR;
          const ry2 = ry * ry;
          const row = y * W;
          for (let x = x0; x < x1; x++) {
            const rx = (x - cx) * invR;
            const d2 = rx * rx + ry2;
            if (d2 >= 1) continue;
            const k = Math.min(1, (1 - d2) * 1.8);
            const idx = row + x;
            const o3 = idx * 3;
            const prevA = eraseAlpha[idx];
            if (prevA < 0.01) {
              eraseRgb[o3] = ar; eraseRgb[o3 + 1] = ag; eraseRgb[o3 + 2] = ab;
              eraseAlpha[idx] = k;
            } else {
              const na = Math.min(1, Math.max(prevA, k));
              const blend = k / Math.max(na, 0.01);
              eraseRgb[o3] = eraseRgb[o3] * (1 - blend * 0.5) + ar * (blend * 0.5);
              eraseRgb[o3 + 1] = eraseRgb[o3 + 1] * (1 - blend * 0.5) + ag * (blend * 0.5);
              eraseRgb[o3 + 2] = eraseRgb[o3 + 2] * (1 - blend * 0.5) + ab * (blend * 0.5);
              eraseAlpha[idx] = na;
            }
          }
        }
      }
    } else if (op.t === 'restore') {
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
          fixMask[idx] *= (1 - k);
          eraseAlpha[idx] *= (1 - k);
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
          const idx = row + x;
          const lidx = lrow + (x - x0);
          if (d2 >= 1) {
            tmpX[lidx] = dispX[idx];
            tmpY[lidx] = dispY[idx];
            continue;
          }
          const allow = 1 - fixMask[idx];
          if (allow <= 0.001) {
            tmpX[lidx] = dispX[idx];
            tmpY[lidx] = dispY[idx];
            continue;
          }
          const t = 1 - d2;
          const fall = t * t * allow;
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

  /* 변경된 브러시 사각형 영역만 빌리니어 샘플링 + 광택지우개 + 고정오버레이 재렌더 */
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
        let r = src[p00] * w00 + src[p10] * w10 + src[p01] * w01 + src[p11] * w11;
        let g = src[p00 + 1] * w00 + src[p10 + 1] * w10 + src[p01 + 1] * w01 + src[p11 + 1] * w11;
        let b = src[p00 + 2] * w00 + src[p10 + 2] * w10 + src[p01 + 2] * w01 + src[p11 + 2] * w11;

        const ea = eraseAlpha[idx];
        if (ea > 0.005) {
          const o3 = idx * 3;
          r = r * (1 - ea) + eraseRgb[o3] * ea;
          g = g * (1 - ea) + eraseRgb[o3 + 1] * ea;
          b = b * (1 - ea) + eraseRgb[o3 + 2] * ea;
        }
        const fm = fixMask[idx];
        if (fm > 0.02) {
          const fa = fm * 0.36;
          r = r * (1 - fa) + 59 * fa;
          g = g * (1 - fa) + 130 * fa;
          b = b * (1 - fa) + 246 * fa;
        }
        const o = idx * 4;
        dst[o] = r; dst[o + 1] = g; dst[o + 2] = b; dst[o + 3] = 255;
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
    cv.onpointerenter = () => { if (cur && !inPreview) { updateCursorSize(); cur.style.display = 'block'; } };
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
      if (inPreview) exitPreview();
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
      } else if (tool === 'fix' || tool === 'erase') {
        applyOp({ t: tool, x: lastPt.x, y: lastPt.y, r: brushPct / 100, s: strength });
        updateButtons();
      }
    };

    cv.onpointermove = e => {
      if (cur && !inPreview) {
        const sr = box.getBoundingClientRect();
        cur.style.left = (e.clientX - sr.left) + 'px';
        cur.style.top = (e.clientY - sr.top) + 'px';
        cur.style.display = 'block';
      }
      if (!drawing || !lastPt) return;
      const pt = getNorm(e);
      if (tool === 'push' || tool === 'fix' || tool === 'erase') {
        const dx = pt.x - lastPt.x, dy = pt.y - lastPt.y;
        const dist = Math.hypot(dx, dy);
        const stepSize = Math.max(0.002, (brushPct / 100) * (tool === 'push' ? 0.22 : 0.30));
        if (dist >= 0.0012) {
          const steps = Math.max(1, Math.ceil(dist / stepSize));
          const sx = dx / steps, sy = dy / steps;
          for (let i = 1; i <= steps; i++) {
            const nx = lastPt.x + sx * i, ny = lastPt.y + sy * i;
            if (tool === 'push') {
              applyOp({ t: 'push', x: nx, y: ny, dx: sx, dy: sy, r: brushPct / 100, s: strength });
            } else {
              applyOp({ t: tool, x: nx, y: ny, r: brushPct / 100, s: strength });
            }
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
    invalidatePreview();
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
      fixMask = new Float32Array(W * H);
      eraseAlpha = new Float32Array(W * H);
      eraseRgb = new Uint8ClampedArray(W * H * 3);
      fit();
      updateButtons();
    };
    img.src = url;
  }

  function getOpts() {
    return {
      char_only: $('#liqCharOnly') ? $('#liqCharOnly').checked : true,
      fill_mode: $('#liqFillMode') ? $('#liqFillMode').value : 'lama',
      nai_model: ($('#naiModel') && $('#naiModel').value) || 'nai-diffusion-4-5-full',
      cand_id: previewCandId,
    };
  }

  async function previewWithBgProtect() {
    if (!curPath || !hasEffectiveOps()) return;
    const o = getOpts();
    $('#btnLiqPreview').disabled = true;
    $('#naiSpinTxt').textContent = o.fill_mode === 'nai'
      ? '캐릭터 분리 + NAI API로 빈 배경 인페인팅 중…'
      : '캐릭터 분리 + 로컬 LaMa 배경 메우기 중…';
    $('#naiSpin').classList.add('show');
    try {
      const r = await api('liquify_preview', curPath, ops, o);
      if (!r.ok) {
        toast(r.why || '배경 보호 미리보기 실패', 'bad');
        return;
      }
      previewCandId = r.cand_id;
      inPreview = true;
      const pImg = $('#liqPrevImg');
      if (pImg) {
        pImg.src = r.url;
        pImg.classList.remove('hidden');
      }
      if ($('#btnLiqBackEdit')) $('#btnLiqBackEdit').classList.remove('hidden');
      if ($('#liqCursor')) $('#liqCursor').style.display = 'none';
      toast(
        o.fill_mode === 'nai'
          ? 'NAI 빈 배경 메우기 미리보기 완료! (Space로 원본 비교 후 저장하세요)'
          : '배경 보호 미리보기 완료! (Space로 원본 비교)',
        'good'
      );
    } finally {
      $('#naiSpin').classList.remove('show');
      updateButtons();
    }
  }

  async function saveToOriginal() {
    if (!curPath || (!hasEffectiveOps() && !previewCandId)) return;
    const o = getOpts();
    $('#btnLiqSave').disabled = true;
    $('#naiSpinTxt').textContent = previewCandId
      ? '미리보기 결과를 원본에 저장 중…'
      : (o.char_only && o.fill_mode === 'nai'
        ? '원본 해상도 + NAI 빈 배경 메우기 적용 중…'
        : '원본 해상도에 픽셀 유동화 적용 중…');
    $('#naiSpin').classList.add('show');
    try {
      const r = await api('liquify_apply', curPath, ops, o);
      if (!r.ok) {
        toast(r.why || '저장 실패', 'bad');
        return;
      }
      toast('원본에 저장했어요 (이전\\픽셀유동화에 자동 백업됨)', 'good');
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
      brushPct = Math.max(1, brushPct - (brushPct <= 4 ? 0.5 : 1.5));
      $('#liqSize').value = brushPct;
      $('#vLiqSize').textContent = (brushPct < 3 ? brushPct.toFixed(1) : Math.round(brushPct)) + '%';
      if (window.syncRangeFill) window.syncRangeFill($('#liqSize'));
      updateCursorSize(); return true;
    }
    if (e.key === ']') {
      brushPct = Math.min(24, brushPct + (brushPct < 4 ? 0.5 : 1.5));
      $('#liqSize').value = brushPct;
      $('#vLiqSize').textContent = (brushPct < 3 ? brushPct.toFixed(1) : Math.round(brushPct)) + '%';
      if (window.syncRangeFill) window.syncRangeFill($('#liqSize'));
      updateCursorSize(); return true;
    }
    const k = e.key.toLowerCase();
    if (k === 'w') { setTool('push'); return true; }
    if (k === 's') { setTool('pucker'); return true; }
    if (k === 'b') { setTool('bloat'); return true; }
    if (k === 'f') { setTool('fix'); return true; }
    if (k === 'e') { setTool('erase'); return true; }
    if (k === 'r') { setTool('restore'); return true; }
    if (e.key === '0') { fit(); return true; }
    return false;
  }

  return { init, setActive, setTool, loadImage, setHoldOrig, onKeyDown };
})();
