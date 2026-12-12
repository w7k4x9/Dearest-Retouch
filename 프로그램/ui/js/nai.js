/* ② 찐빠보정 — NAI API 부분 인페인트 / i2i */
window.NAI = (() => {
  let zoomer = null;
  let strokes = [];       // [{pts: [[x,y],...], r, erase}] (너비 W 기준 0..1 비율)
  let curStroke = null;
  let tool = 'paint';     // 'paint' | 'erase'
  let natW = 0, natH = 0;
  let cands = [];         // [{cand_id, url, seed, mode, model}]
  let activeCand = null;
  let spinTimer = null;
  let charPrompts = [];   // [{prompt, uc, x, y}]
  let lastFocusedTa = null;
  let fixMode = 'nai';    // 'nai' | 'liquify'

  function setFixMode(m) {
    fixMode = m;
    $$('#fixModeSeg button').forEach(x => x.classList.toggle('active', x.dataset.m === m));
    const isLiq = (m === 'liquify');
    const hasFile = !!APP.curPath;
    $('#naiToolsRow').classList.toggle('hidden', isLiq);
    $('#liqToolsRow').classList.toggle('hidden', !isLiq);
    $('#naiInspBody').classList.toggle('hidden', isLiq);
    $('#liqInspBody').classList.toggle('hidden', !isLiq);
    $('#btnNaiRun').classList.toggle('hidden', isLiq);
    $('#btnLiqSave').classList.toggle('hidden', !isLiq);
    $('#naiCanvasBox').classList.toggle('hidden', !hasFile || isLiq);
    $('#naiZoomBar').classList.toggle('hidden', !hasFile || isLiq);
    $('#liqCanvasBox').classList.toggle('hidden', !hasFile || !isLiq);
    $('#liqZoomBar').classList.toggle('hidden', !hasFile || !isLiq);
    if (window.LIQUIFY) window.LIQUIFY.setActive(isLiq);
    if (window.syncAllRangeFills) window.syncAllRangeFills();
  }

  function init(st) {
    const naiInfo = st.nai || {};
    updateKeyStatus(naiInfo.has_key);

    const sel = $('#naiModel');
    sel.innerHTML = (naiInfo.models || []).map(m => `<option value="${m.id}">${m.name}</option>`).join('');
    $('#naiUc').value = naiInfo.default_uc || '';

    $$('#fixModeSeg button').forEach(b => {
      b.onclick = () => setFixMode(b.dataset.m);
    });
    if (window.LIQUIFY) window.LIQUIFY.init();

    zoomer = new CompareZoomer({
      wrap: $('#naiCanvasBox'),
      inner: $('#naiInner'),
      divider: $('#naiDivider'),
      clip: $('#naiAfterClip'),
      pctEl: $('#naiZPct'),
    });
    $('#naiZIn').onclick = () => zoomer.setScale(zoomer.scale * 1.25);
    $('#naiZOut').onclick = () => zoomer.setScale(zoomer.scale / 1.25);
    $('#naiZFit').onclick = () => zoomer.fit();
    $('#naiZ1').onclick = () => zoomer.oneToOne(natW);

    $$('#naiBrushSeg button').forEach(b => {
      b.onclick = () => {
        tool = b.dataset.tool;
        $$('#naiBrushSeg button').forEach(x => x.classList.toggle('active', x === b));
      };
    });
    $('#btnNaiUndo').onclick = () => { strokes.pop(); redrawMask(); };
    $('#btnNaiClearMask').onclick = () => { strokes = []; redrawMask(); };

    $('#naiStrength').oninput = e => { $('#vNaiStr').textContent = parseFloat(e.target.value).toFixed(2); };
    $('#naiScale').oninput = e => { $('#vNaiScale').textContent = parseFloat(e.target.value).toFixed(1); };

    // 빠른 태그 추가 칩 (마지막으로 포커스한 베이스/캐릭터 프롬프트 칸에 자동 추가)
    $('#naiPrompt').addEventListener('focus', () => { lastFocusedTa = $('#naiPrompt'); });
    $$('#naiQuickTags .tag-pill').forEach(pill => {
      pill.onclick = () => {
        const ta = (lastFocusedTa && document.body.contains(lastFocusedTa)) ? lastFocusedTa : $('#naiPrompt');
        const cur = ta.value.trim();
        const add = pill.dataset.tag;
        ta.value = cur ? (cur.endsWith(',') ? cur + ' ' + add : cur + ', ' + add) : add;
        ta.dispatchEvent(new Event('input'));
      };
    });

    if ($('#btnNaiAddChar')) {
      $('#btnNaiAddChar').onclick = () => {
        charPrompts.push({ prompt: '', uc: '', x: 0.5, y: 0.5 });
        renderCharPrompts();
      };
    }

    $('#btnNaiReadMeta').onclick = () => loadMetaForCurrent(true);

    // API 토큰 저장 및 테스트
    $('#btnNaiSaveKey').onclick = async () => {
      const k = $('#naiKeyInput').value.trim();
      await api('nai_save_key', k);
      const r = await api('nai_test', k);
      if (r.ok) {
        updateKeyStatus(true, `${r.tier} · ${r.anlas.toLocaleString()} Anlas`);
        $('#naiKeyMsg').textContent = `연결 성공! (${r.tier} / 잔여 ${r.anlas.toLocaleString()} Anlas)`;
        $('#naiKeySec').open = false;
        toast('NAI API 연결 완료!', 'good');
      } else {
        updateKeyStatus(!!k);
        $('#naiKeyMsg').textContent = r.error || '연결 실패';
        toast(r.error || '연결 실패', 'bad');
      }
    };
    $('#btnNaiTestKey').onclick = async () => {
      const k = $('#naiKeyInput').value.trim() || null;
      const r = await api('nai_test', k);
      if (r.ok) {
        updateKeyStatus(true, `${r.tier} · ${r.anlas.toLocaleString()} Anlas`);
        $('#naiKeyMsg').textContent = `연결됨 (${r.tier} / 잔여 ${r.anlas.toLocaleString()} Anlas)`;
        toast(`NAI 연결 정상 (${r.tier}, ${r.anlas.toLocaleString()} Anlas)`, 'good');
      } else {
        $('#naiKeyMsg').textContent = r.error || '확인 실패';
        toast(r.error || '확인 실패', 'bad');
      }
    };

    $('#btnNaiRun').onclick = runGenerate;
    $('#btnNaiApply').onclick = applyActiveCand;
    $('#btnNaiDiscard').onclick = clearResult;

    bindMaskCanvas();
  }

  function updateKeyStatus(hasKey, extra = '') {
    const el = $('#naiKeyStatus');
    if (hasKey) {
      el.textContent = extra || '설정됨';
      el.classList.add('on');
    } else {
      el.textContent = '미설정';
      el.classList.remove('on');
      $('#naiKeySec').open = true;
    }
  }

  function bindMaskCanvas() {
    const cv = $('#naiMaskCanvas');
    const getPos = e => {
      const r = cv.getBoundingClientRect();
      return [(e.clientX - r.left) / Math.max(r.width, 1), (e.clientY - r.top) / Math.max(r.width, 1)];
    };
    cv.onpointerdown = e => {
      if (activeCand) return; // 결과 비교 중에는 마스크 그리지 않음
      if (e.button !== 0 && e.button !== 2) return;
      e.preventDefault();
      cv.setPointerCapture(e.pointerId);
      const isErase = (e.button === 2) || (tool === 'erase');
      const rPx = parseFloat($('#naiBrushSize').value);
      const rect = cv.getBoundingClientRect();
      const rNorm = rPx / Math.max(rect.width, 1);
      curStroke = { pts: [getPos(e)], r: rNorm, erase: isErase };
      strokes.push(curStroke);
      redrawMask();
    };
    cv.onpointermove = e => {
      if (!curStroke) return;
      curStroke.pts.push(getPos(e));
      redrawMask();
    };
    cv.onpointerup = () => { curStroke = null; };
    cv.oncontextmenu = e => e.preventDefault();
  }

  function redrawMask() {
    const cv = $('#naiMaskCanvas');
    const img = $('#naiBaseImg');
    if (!img.naturalWidth) return;
    const w = img.clientWidth || img.naturalWidth;
    const h = img.clientHeight || img.naturalHeight;
    if (cv.width !== Math.round(w) || cv.height !== Math.round(h)) {
      cv.width = Math.max(1, Math.round(w));
      cv.height = Math.max(1, Math.round(h));
    }
    const ctx = cv.getContext('2d');
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (activeCand) return;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    strokes.forEach(st => {
      ctx.save();
      ctx.globalCompositeOperation = st.erase ? 'destination-out' : 'source-over';
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.52)';
      ctx.fillStyle = 'rgba(239, 68, 68, 0.52)';
      const rad = Math.max(2, st.r * cv.width);
      ctx.lineWidth = rad * 2;
      if (st.pts.length === 1) {
        ctx.beginPath();
        ctx.arc(st.pts[0][0] * cv.width, st.pts[0][1] * cv.width, rad, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(st.pts[0][0] * cv.width, st.pts[0][1] * cv.width);
        for (let i = 1; i < st.pts.length; i++) {
          ctx.lineTo(st.pts[i][0] * cv.width, st.pts[i][1] * cv.width);
        }
        ctx.stroke();
      }
      ctx.restore();
    });
  }

  async function selectPath(path) {
    if (!path) {
      $('#naiEmpty').classList.remove('hidden');
      $('#naiCanvasBox').classList.add('hidden');
      $('#naiZoomBar').classList.add('hidden');
      $('#liqCanvasBox').classList.add('hidden');
      $('#liqZoomBar').classList.add('hidden');
      $('#naiFileName').textContent = '이미지 선택 없음';
      $('#naiCounter').textContent = '';
      if (window.LIQUIFY) window.LIQUIFY.loadImage(null);
      return;
    }
    APP.curPath = path;
    syncStripActive();
    strokes = [];
    cands = [];
    clearResult();

    const idx = APP.files.findIndex(f => f.path === path);
    $('#naiFileName').textContent = path.split(/[\\/]/).pop();
    $('#naiCounter').textContent = idx >= 0 ? `${idx + 1} / ${APP.files.length}` : '';
    $('#naiEmpty').classList.add('hidden');
    setFixMode(fixMode);

    const url = await api('raw_url', path, 1600);
    const img = $('#naiBaseImg');
    img.onload = () => {
      natW = img.naturalWidth; natH = img.naturalHeight;
      zoomer.fit();
      redrawMask();
    };
    img.src = url;
    loadMetaForCurrent(false);
    if (window.LIQUIFY && fixMode === 'liquify') window.LIQUIFY.loadImage(path);
  }

  function renderCharPrompts() {
    const box = $('#naiCharList');
    if (!box) return;
    if (!charPrompts.length) {
      box.innerHTML = '<div class="muted" style="font-size:11.5px;">원본 태그를 불러오거나 [+ 캐릭터 추가]로 V4/V4.5 캐릭터 프롬프트를 입력할 수 있습니다.</div>';
      return;
    }
    box.innerHTML = '';
    charPrompts.forEach((ch, idx) => {
      const card = document.createElement('div');
      card.className = 'nai-char-card';
      card.innerHTML = `
        <div class="row-between" style="margin-bottom:4px;">
          <strong style="font-size:11.5px;">캐릭터 ${idx + 1}</strong>
          <button type="button" class="iconbtn" style="width:20px;height:20px;" title="삭제">
            <svg width="10" height="10" viewBox="0 0 12 12"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>
          </button>
        </div>
        <textarea class="nc-p" rows="3" placeholder="캐릭터 ${idx + 1} 외모·표정·자세 태그"></textarea>
        <details class="mt-6" ${ch.uc ? 'open' : ''}>
          <summary class="muted" style="cursor:pointer;font-size:11px;">캐릭터 ${idx + 1} UC</summary>
          <textarea class="nc-uc mt-6" rows="2" placeholder="이 캐릭터만 제외할 태그 (선택)"></textarea>
        </details>
      `;
      const taP = card.querySelector('.nc-p');
      const taU = card.querySelector('.nc-uc');
      taP.value = ch.prompt || '';
      taU.value = ch.uc || '';
      taP.oninput = () => { ch.prompt = taP.value; };
      taU.oninput = () => { ch.uc = taU.value; };
      taP.onfocus = () => { lastFocusedTa = taP; };
      card.querySelector('button').onclick = () => {
        charPrompts.splice(idx, 1);
        renderCharPrompts();
      };
      box.appendChild(card);
    });
  }

  async function loadMetaForCurrent(notify) {
    if (!APP.curPath) return;
    const m = await api('nai_meta', APP.curPath);
    if (m && (m.prompt || m.uc || (m.chars && m.chars.length))) {
      if (m.prompt) $('#naiPrompt').value = m.prompt;
      if (m.uc) $('#naiUc').value = m.uc;
      charPrompts = (m.chars || []).map(c => ({ prompt: c.prompt || '', uc: c.uc || '', x: c.x ?? 0.5, y: c.y ?? 0.5 }));
      renderCharPrompts();
      if (m.steps) $('#naiSteps').value = Math.max(10, Math.min(50, m.steps));
      if (m.scale) {
        const sc = Math.max(1, Math.min(10, Math.round(m.scale * 2) / 2));
        $('#naiScale').value = sc;
        $('#vNaiScale').textContent = sc.toFixed(1);
        if (window.syncRangeFill) window.syncRangeFill($('#naiScale'));
      }
      if (notify) toast(`원본 NAI 태그를 불러왔어요 (캐릭터 ${charPrompts.length}명)`, 'good');
    } else if (notify) {
      toast('이 이미지엔 저장된 NAI 메타데이터가 없어요');
    }
  }

  async function runGenerate() {
    if (!APP.curPath) { toast('먼저 수정할 이미지를 선택해 주세요', 'bad'); return; }
    const prompt = $('#naiPrompt').value.trim();
    const req = {
      path: APP.curPath,
      prompt,
      uc: $('#naiUc').value.trim(),
      char_prompts: charPrompts.filter(c => (c.prompt && c.prompt.trim()) || (c.uc && c.uc.trim())),
      strokes,
      model_id: $('#naiModel').value,
      strength: parseFloat($('#naiStrength').value),
      scale: parseFloat($('#naiScale').value),
      steps: parseInt($('#naiSteps').value, 10) || 28,
      seed: $('#naiSeed').value.trim() || null,
      crop_mode: $('#naiCropMode').checked,
    };
    const r = await api('nai_generate', req);
    if (!r.ok) { toast(r.why || '요청 실패', 'bad'); return; }

    $('#btnNaiRun').disabled = true;
    $('#naiSpin').classList.add('show');
    const t0 = Date.now();
    clearInterval(spinTimer);
    spinTimer = setInterval(() => {
      $('#naiSpinTxt').textContent = `NAI 생성 중… ${((Date.now() - t0) / 1000).toFixed(1)}초`;
    }, 200);
  }

  window.onNaiDone = res => {
    clearInterval(spinTimer);
    $('#naiSpin').classList.remove('show');
    $('#btnNaiRun').disabled = false;
    if (!res.ok) {
      toast(res.error || 'NAI 생성 실패', 'bad');
      return;
    }
    cands.push(res);
    showCandidate(res);
    toast(`수정 완료! (${res.mode === 'infill' ? '부분 인페인트' : '전체 i2i'}, 시드 ${res.seed})`, 'good');
  };

  function showCandidate(c) {
    activeCand = c;
    $('#naiResultSec').classList.remove('hidden');
    $('#naiResInfo').textContent = `${c.size[0]}×${c.size[1]} · 시드 ${c.seed}`;
    // 분할 비교 표시 (왼쪽=수정본, 오른쪽=원본 또는 반대로 직관적: Before/After)
    // compare-inner: base=수정본, before-clip=원본!
    $('#naiAfterImg').src = $('#naiBaseImg').src;  // 왼쪽 클립 = 원본
    $('#naiBaseImg').dataset.origSrc = $('#naiBaseImg').dataset.origSrc || $('#naiBaseImg').src;
    $('#naiBaseImg').src = c.url;                  // 오른쪽 베이스 = 수정본
    $('#naiAfterClip').classList.remove('hidden');
    $('#naiDivider').classList.remove('hidden');
    $('#naiMaskCanvas').style.pointerEvents = 'none';
    redrawMask();
    zoomer.setSplit(0.5);

    const bar = $('#naiCandBar');
    bar.innerHTML = '';
    cands.forEach((item, i) => {
      const b = document.createElement('button');
      b.className = 'btn btn-sm' + (item.cand_id === c.cand_id ? ' btn-primary' : '');
      b.textContent = `후보 ${i + 1}`;
      b.onclick = () => showCandidate(item);
      bar.appendChild(b);
    });
  }

  function clearResult() {
    if (activeCand && $('#naiBaseImg').dataset.origSrc) {
      $('#naiBaseImg').src = $('#naiBaseImg').dataset.origSrc;
      delete $('#naiBaseImg').dataset.origSrc;
    }
    activeCand = null;
    $('#naiResultSec').classList.add('hidden');
    $('#naiAfterClip').classList.add('hidden');
    $('#naiDivider').classList.add('hidden');
    $('#naiMaskCanvas').style.pointerEvents = 'auto';
    redrawMask();
  }

  async function applyActiveCand() {
    if (!activeCand) return;
    const r = await api('nai_apply', activeCand.cand_id);
    if (!r.ok) { toast(r.why || '저장 실패', 'bad'); return; }
    delete $('#naiBaseImg').dataset.origSrc;
    activeCand = null;
    cands = [];
    strokes = [];
    $('#naiResultSec').classList.add('hidden');
    $('#naiAfterClip').classList.add('hidden');
    $('#naiDivider').classList.add('hidden');
    $('#naiMaskCanvas').style.pointerEvents = 'auto';
    $('#naiBaseImg').src = r.raw_url;
    redrawMask();
    await refreshFiles();
    toast('원본에 수정본을 저장했어요 (원본은 이전\\찐빠보정에 백업됨)', 'good');
  }

  function onKeyDown(e) {
    if (fixMode === 'liquify' && window.LIQUIFY && window.LIQUIFY.onKeyDown(e)) return;
    if (e.code === 'Space' && activeCand) { e.preventDefault(); zoomer.setHoldOrig(true); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); strokes.pop(); redrawMask(); return; }
    if (e.key === '[') { $('#naiBrushSize').value = Math.max(8, parseInt($('#naiBrushSize').value, 10) - 6); if (window.syncRangeFill) window.syncRangeFill($('#naiBrushSize')); return; }
    if (e.key === ']') { $('#naiBrushSize').value = Math.min(120, parseInt($('#naiBrushSize').value, 10) + 6); if (window.syncRangeFill) window.syncRangeFill($('#naiBrushSize')); return; }
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      const idx = APP.files.findIndex(f => f.path === APP.curPath);
      if (idx < 0) return;
      const nxt = APP.files[(idx + (e.key === 'ArrowRight' ? 1 : -1) + APP.files.length) % APP.files.length];
      if (nxt) selectPath(nxt.path);
    }
  }

  function reloadImage(path, rawUrl) {
    if (APP.curPath === path && rawUrl) {
      $('#naiBaseImg').src = rawUrl;
    }
  }

  return {
    init,
    setFixMode,
    onEnter: () => selectPath(APP.curPath),
    onFilesChanged: () => { if (APP.tab === 'nai') selectPath(APP.curPath); },
    selectPath,
    reloadImage,
    setHoldOrig: on => {
      if (fixMode === 'liquify' && window.LIQUIFY) window.LIQUIFY.setHoldOrig(on);
      else if (zoomer) zoomer.setHoldOrig(on);
    },
    onKeyDown,
  };
})();
