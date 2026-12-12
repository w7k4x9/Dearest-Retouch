/* 보정 작업실 v2.0 — 공통 상태, API 브릿지, 모달/토스트, 창/단축키, 파일 목록 */
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];

window.APP = {
  tab: 'cull',
  state: null,
  sources: [],
  activeSid: null,
  files: [],        // 현재 켜진 소스(또는 선택 소스)의 파일 객체 배열
  curPath: null,    // 현재 선택된 이미지 경로 (탭 간 동기화!)
  excluded: new Set(),
  perKeys: new Set(),
  cropOv: {},
  recursive: true,
  useGpu: true,
};

function api(fn, ...args) {
  return window.pywebview.api[fn](...args);
}

function toast(msg, kind = '', action = null) {
  const wrap = $('#toastWrap');
  const el = document.createElement('div');
  el.className = 'toast' + (kind ? ' ' + kind : '');
  const span = document.createElement('span');
  span.textContent = msg;
  el.appendChild(span);
  let alive = true;
  const dismiss = () => {
    if (!alive) return;
    alive = false;
    el.style.opacity = '0';
    el.style.transition = 'opacity 0.25s';
    setTimeout(() => el.remove(), 260);
  };
  if (action && action.label && typeof action.run === 'function') {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'toast-act';
    btn.textContent = action.label;
    btn.onclick = () => { action.run(); dismiss(); };
    el.appendChild(btn);
  }
  wrap.appendChild(el);
  setTimeout(dismiss, action ? 5200 : 2800);
}

/* 공통 다이얼로그 (z-index 최상단, Esc/Enter 완벽 지원) */
let _askResolve = null;
function ask(title, msg, { input = false, def = '', okText = '확인', cancelText = '취소', alertOnly = false } = {}) {
  return new Promise(resolve => {
    _askResolve = resolve;
    $('#askTitle').textContent = title;
    $('#askMsg').textContent = msg || '';
    const inp = $('#askInput');
    inp.classList.toggle('hidden', !input);
    inp.value = def;
    $('#askOk').textContent = okText;
    $('#askCancel').textContent = cancelText;
    $('#askCancel').classList.toggle('hidden', alertOnly);
    $('#askScrim').classList.add('show');
    if (input) setTimeout(() => { inp.focus(); inp.select(); }, 30);
  });
}
function _closeAsk(ok) {
  if (!_askResolve) return;
  const r = _askResolve; _askResolve = null;
  $('#askScrim').classList.remove('show');
  const inp = $('#askInput');
  if (!inp.classList.contains('hidden')) r(ok ? inp.value : null);
  else r(ok);
}
$('#askOk').onclick = () => _closeAsk(true);
$('#askCancel').onclick = () => _closeAsk(false);
$('#askScrim').onclick = e => { if (e.target === $('#askScrim')) _closeAsk(false); };

/* 라이트박스 (원본 크게 보기 — 썸네일 즉시 표시 후 고해상도 업그레이드 + 오류 폴백) */
let _lbItem = null;
let _lbSeq = 0;
function openLightbox(item) {
  _lbItem = item;
  const seq = ++_lbSeq;
  const img = $('#lbImg');
  const fastSrc = item.thumb_url || item.face_url || '';
  const hiSrc = item.raw_url || item.raw || item.after_raw || fastSrc;

  img.onerror = null;
  img.style.visibility = 'visible';
  if (fastSrc && fastSrc !== hiSrc) {
    img.src = fastSrc;
  } else {
    img.src = hiSrc;
  }

  if (hiSrc && hiSrc !== fastSrc) {
    const pre = new Image();
    pre.onload = () => {
      if (_lbSeq === seq && _lbItem === item) img.src = hiSrc;
    };
    pre.onerror = async () => {
      if (_lbSeq !== seq || _lbItem !== item) return;
      if (item.path) {
        try {
          const fresh = await api('raw_url', item.path, 1600);
          if (_lbSeq === seq && fresh) img.src = fresh;
        } catch (_) {}
      }
    };
    pre.src = hiSrc;
  } else if (!hiSrc && item.path) {
    api('raw_url', item.path, 1600).then(u => {
      if (_lbSeq === seq && u) img.src = u;
    }).catch(() => {});
  }

  $('#lbName').textContent = item.name || '';
  $('#lbMeta').textContent = item.score != null
    ? (`${item.score}점` + (item._detail ? ` · ${item._detail}` : ''))
    : (item._detail || '');
  const fromCull = !!item._fromCull;
  if ($('#lbCount')) $('#lbCount').textContent = item._countTxt || '';
  $('#lbGood').classList.toggle('hidden', !fromCull);
  if ($('#lbBcut')) $('#lbBcut').classList.toggle('hidden', !fromCull);
  $('#lbBad').classList.toggle('hidden', !fromCull);
  if ($('#lbNone')) $('#lbNone').classList.toggle('hidden', !fromCull);
  if ($('#lbSep')) $('#lbSep').classList.toggle('hidden', !fromCull);
  if ($('#lbHint')) $('#lbHint').classList.toggle('hidden', !fromCull);
  if ($('#lbPrev')) $('#lbPrev').classList.toggle('hidden', !fromCull);
  if ($('#lbNext')) $('#lbNext').classList.toggle('hidden', !fromCull);
  $('#lightbox').dataset.actual = 'false';
  syncLightboxState();
  $('#lightbox').classList.add('show');
}
function syncLightboxState() {
  if (!_lbItem || !_lbItem._fromCull || !window.CULL || !window.CULL.getState) return;
  const st = window.CULL.getState(_lbItem.path);
  const map = { good: 'pick', bcut: 'hold', bad: 'reject' };
  const cur = map[st] || 'none';
  $$('#lbActions [data-lb-label]').forEach(b => {
    b.setAttribute('aria-pressed', String(b.dataset.lbLabel === cur));
  });
  const badge = $('#lbCullBadge');
  if (badge) {
    const names = { pick: '채택', hold: 'B컷', reject: '탈락' };
    badge.innerHTML = cur !== 'none'
      ? `<span class="cull-pill" data-label="${cur}">${names[cur]}</span>`
      : `<span class="cull-none-tag">미분류</span>`;
  }
}
window.syncLightboxState = syncLightboxState;
let _lbAutoTimer = null;
function _lbApplyCull(label) {
  if (!_lbItem || !window.CULL) return;
  const targetPath = _lbItem.path;
  window.CULL.setLabel(targetPath, label);
  syncLightboxState();
  clearTimeout(_lbAutoTimer);
  // 오토세이버 보관함처럼 채택/B컷/탈락 선택 시 160ms 후 자동으로 다음 장으로 넘김
  if (label && window.CULL.stepLightbox) {
    _lbAutoTimer = setTimeout(() => {
      if (_lbItem && _lbItem.path === targetPath) window.CULL.stepLightbox(targetPath, 1);
    }, 160);
  }
}
function closeLightbox() {
  clearTimeout(_lbAutoTimer);
  _lbSeq++;
  $('#lightbox').classList.remove('show');
  $('#lightbox').dataset.actual = 'false';
  $('#lbImg').src = '';
  _lbItem = null;
}
$('#lbClose').onclick = closeLightbox;
if ($('#lbStage')) {
  $('#lbStage').onclick = e => {
    if (e.target.closest('#lbImg')) {
      const box = $('#lightbox');
      box.dataset.actual = String(box.dataset.actual !== 'true');
    } else {
      closeLightbox();
    }
  };
}
if ($('#lbPrev')) $('#lbPrev').onclick = () => { if (_lbItem && window.CULL && window.CULL.stepLightbox) window.CULL.stepLightbox(_lbItem.path, -1); };
if ($('#lbNext')) $('#lbNext').onclick = () => { if (_lbItem && window.CULL && window.CULL.stepLightbox) window.CULL.stepLightbox(_lbItem.path, 1); };
$('#lbGood').onclick = () => _lbApplyCull('good');
if ($('#lbBcut')) $('#lbBcut').onclick = () => _lbApplyCull('bcut');
$('#lbBad').onclick = () => _lbApplyCull('bad');
if ($('#lbNone')) $('#lbNone').onclick = () => _lbApplyCull(null);
$('#lbNai').onclick = () => { if (_lbItem) { const p = _lbItem.path; closeLightbox(); jumpToNai(p); } };

/* 줌 & 비교 슬라이더 공용 헬퍼 */
class CompareZoomer {
  constructor({ wrap, inner, divider, clip, pctEl, onSplit }) {
    this.wrap = wrap; this.inner = inner; this.divider = divider; this.clip = clip; this.pctEl = pctEl;
    this.scale = 1; this.tx = 0; this.ty = 0; this.split = 0.5; this.holdOrig = false;
    this._drag = null; this.onSplit = onSplit;
    this._bind();
  }
  _bind() {
    if (this.divider) {
      this.divider.onpointerdown = e => {
        e.stopPropagation();
        this.divider.setPointerCapture(e.pointerId);
        this._drag = 'split';
      };
      this.divider.onpointermove = e => {
        if (this._drag !== 'split') return;
        const r = this.inner.getBoundingClientRect();
        this.setSplit((e.clientX - r.left) / Math.max(r.width, 1));
      };
      this.divider.onpointerup = () => { this._drag = null; };
    }
    this.wrap.addEventListener('wheel', e => {
      if (e.target.closest('.zoom-bar')) return;
      e.preventDefault();
      const f = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      this.setScale(this.scale * f);
    }, { passive: false });
    this.wrap.addEventListener('pointerdown', e => {
      if (e.target.closest('.cmp-divider, .zoom-bar, canvas, .pin-dot, .pin-layer.click-place')) return;
      if (e.button !== 0 || this.scale <= 1.01) return;
      this._drag = { x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty };
      this.wrap.setPointerCapture(e.pointerId);
    });
    this.wrap.addEventListener('pointermove', e => {
      if (!this._drag || this._drag === 'split') return;
      this.tx = this._drag.tx + (e.clientX - this._drag.x);
      this.ty = this._drag.ty + (e.clientY - this._drag.y);
      this.apply();
    });
    this.wrap.addEventListener('pointerup', () => { if (this._drag !== 'split') this._drag = null; });
  }
  setSplit(v) {
    this.split = Math.max(0.02, Math.min(0.98, v));
    this.applySplit();
    if (this.onSplit) this.onSplit(this.split);
  }
  setHoldOrig(on) { this.holdOrig = !!on; this.applySplit(); }
  applySplit() {
    if (!this.clip || !this.divider) return;
    const pct = this.holdOrig ? 100 : (this.split * 100);
    this.clip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    this.divider.style.left = pct + '%';
  }
  setScale(s) {
    this.scale = Math.max(0.5, Math.min(6, s));
    if (this.scale <= 1.01) { this.scale = 1; this.tx = 0; this.ty = 0; }
    this.apply();
  }
  fit() { this.scale = 1; this.tx = 0; this.ty = 0; this.apply(); }
  oneToOne(natW) {
    const r = this.inner.getBoundingClientRect();
    const baseW = r.width / this.scale;
    if (natW && baseW > 10) this.setScale(natW / baseW);
    else this.setScale(2);
  }
  apply() {
    this.inner.style.transform = `translate(${this.tx}px, ${this.ty}px) scale(${this.scale})`;
    if (this.pctEl) this.pctEl.textContent = this.scale <= 1.01 ? '맞춤' : Math.round(this.scale * 100) + '%';
  }
}
window.CompareZoomer = CompareZoomer;

/* 탭 전환 */
function switchTab(tab) {
  APP.tab = tab;
  $$('#mainNav .nav-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  $$('.tab-view').forEach(s => s.classList.toggle('active', s.id === 'tab-' + tab));
  renderActiveStrip();
  if (tab === 'cull' && window.CULL) window.CULL.onEnter();
  if (tab === 'nai' && window.NAI) window.NAI.onEnter();
  if (tab === 'retouch' && window.RETOUCH) window.RETOUCH.onEnter();
  if (tab === 'crop' && window.CROP) window.CROP.onEnter();
  if (tab === 'review' && window.REVIEW) window.REVIEW.onEnter();
}
window.switchTab = switchTab;

function jumpToNai(path) {
  if (path) APP.curPath = path;
  switchTab('nai');
  if (window.NAI) window.NAI.selectPath(path || APP.curPath);
}
window.jumpToNai = jumpToNai;

function jumpToLiquify(path, tool) {
  if (path) APP.curPath = path;
  switchTab('nai');
  if (window.NAI) {
    if (window.NAI.setFixMode) window.NAI.setFixMode('liquify');
    window.NAI.selectPath(path || APP.curPath);
  }
  if (tool && window.LIQUIFY && window.LIQUIFY.setTool) window.LIQUIFY.setTool(tool);
}
window.jumpToLiquify = jumpToLiquify;

$$('#mainNav .nav-tab').forEach(b => { b.onclick = () => switchTab(b.dataset.tab); });

/* macOS 파란 슬라이더 채움(--p) 자동 동기화 + 수치 클릭 시 숫자 직접 입력 (99% 같은 미세 조정 지원!) */
function syncRangeFill(el) {
  if (!el || el.type !== 'range') return;
  const mn = parseFloat(el.min || 0), mx = parseFloat(el.max || 100), v = parseFloat(el.value || 0);
  const pct = mx > mn ? Math.max(0, Math.min(100, ((v - mn) / (mx - mn)) * 100)) : 0;
  el.style.setProperty('--p', pct.toFixed(1) + '%');
}
function syncAllRangeFills() {
  $$('input[type="range"]').forEach(syncRangeFill);
}
window.syncRangeFill = syncRangeFill;
window.syncAllRangeFills = syncAllRangeFills;
document.addEventListener('input', e => { if (e.target && e.target.type === 'range') syncRangeFill(e.target); });

/* 모든 슬라이더 수치(.sl-val 또는 #setCutVal)를 클릭하면 숫자로 직접 입력 가능 */
function findLinkedRange(valEl) {
  // 1) 같은 .sl-row 안의 range
  const slRow = valEl.closest('.sl-row');
  if (slRow) {
    const r = slRow.querySelector('input[type="range"]');
    if (r) return r;
  }
  // 2) 고급 변형처럼 바로 다음 형제가 range인 경우 (.row-between 다음 input[type=range])
  const parentRow = valEl.closest('.row-between, .row');
  if (parentRow) {
    const inside = parentRow.querySelector('input[type="range"]');
    if (inside) return inside;
    const nxt = parentRow.nextElementSibling;
    if (nxt && nxt.tagName === 'INPUT' && nxt.type === 'range') return nxt;
  }
  return null;
}

document.addEventListener('click', e => {
  const valEl = e.target.closest('.sl-val, #setCutVal');
  if (!valEl || valEl.querySelector('input')) return;
  const rng = findLinkedRange(valEl);
  if (!rng) return;

  const rawTxt = (valEl.textContent || '').trim();
  const isPct = rawTxt.endsWith('%');
  const mn = parseFloat(rng.min || 0);
  const mx = parseFloat(rng.max || 100);
  // 0..1 계열(최대값 <= 2)인데 표시가 %이면 100배 단위로 입력받고 100으로 나눠 반영
  const pctScale = isPct && mx <= 2.5 ? 100 : 1;
  const curNum = parseFloat(rng.value || 0) * pctScale;
  const dispInit = pctScale === 100 ? String(Math.round(curNum * 10) / 10) : String(Math.round(curNum * 1000) / 1000);

  const origText = valEl.textContent;
  const inp = document.createElement('input');
  inp.type = 'text';
  inp.className = 'sl-val-edit';
  inp.value = dispInit;
  inp.title = '숫자 입력 후 Enter (Esc 취소)';
  valEl.textContent = '';
  valEl.appendChild(inp);
  inp.focus();
  inp.select();

  let done = false;
  const commit = apply => {
    if (done) return;
    done = true;
    const vStr = inp.value.trim().replace(/[%°점]/g, '');
    inp.remove();
    if (!apply || vStr === '' || Number.isNaN(Number(vStr))) {
      valEl.textContent = origText;
      return;
    }
    let num = parseFloat(vStr) / pctScale;
    num = Math.max(mn, Math.min(mx, num));
    // 슬라이더 step이 0.02/0.05라도 99%(0.99) 같은 정밀 숫자를 그대로 유지!
    if (!rng.dataset.origStep) rng.dataset.origStep = rng.step || 'any';
    rng.step = 'any';
    rng.value = String(num);
    syncRangeFill(rng);
    rng.dispatchEvent(new Event('input', { bubbles: true }));
    rng.dispatchEvent(new Event('change', { bubbles: true }));
    // 사용자가 다시 마우스로 슬라이더를 끌 때만 원래 step 복원
    rng.addEventListener('pointerdown', () => {
      if (rng.dataset.origStep) rng.step = rng.dataset.origStep;
    }, { once: true });
  };

  inp.onkeydown = ev => {
    if (ev.key === 'Enter') { ev.preventDefault(); commit(true); }
    else if (ev.key === 'Escape') { ev.preventDefault(); commit(false); }
  };
  inp.onblur = () => commit(true);
});

/* 소스 목록 렌더 & 파일 동기화 (macOS Finder 스타일 — 파란 체크박스 벽 제거, 호버 시 포함/제외·삭제 아이콘) */
const SVG_ALL = '<svg class="src-ic" width="14" height="14" viewBox="0 0 16 16" fill="none"><rect x="2" y="2.5" width="5" height="5" rx="1.2" stroke="currentColor" stroke-width="1.35"/><rect x="9" y="2.5" width="5" height="5" rx="1.2" stroke="currentColor" stroke-width="1.35"/><rect x="2" y="9.5" width="5" height="5" rx="1.2" stroke="currentColor" stroke-width="1.35"/><rect x="9" y="9.5" width="5" height="5" rx="1.2" stroke="currentColor" stroke-width="1.35"/></svg>';
const SVG_FOLDER = '<svg class="src-ic" width="14" height="14" viewBox="0 0 16 16" fill="none"><path d="M1.8 4.2A1.4 1.4 0 0 1 3.2 2.8h3.1l1.4 1.6h5.1a1.4 1.4 0 0 1 1.4 1.4v6a1.4 1.4 0 0 1-1.4 1.4H3.2a1.4 1.4 0 0 1-1.4-1.4V4.2z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/></svg>';
const SVG_FILE = '<svg class="src-ic" width="14" height="14" viewBox="0 0 16 16" fill="none"><rect x="3" y="2" width="10" height="12" rx="1.6" stroke="currentColor" stroke-width="1.35"/><path d="M5.5 6h5M5.5 9h3.5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>';
const SVG_EYE = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none"><path d="M1.5 8s2.4-4 6.5-4 6.5 4 6.5 4-2.4 4-6.5 4S1.5 8 1.5 8z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/><circle cx="8" cy="8" r="1.8" stroke="currentColor" stroke-width="1.35"/></svg>';
const SVG_EYE_OFF = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none"><path d="M2 2l12 12M6.3 6.4a2 2 0 0 0 2.8 2.8M3.7 5.2C2.3 6.4 1.5 8 1.5 8s2.4 4 6.5 4c1.2 0 2.3-.3 3.2-.8M12.5 10.6C13.8 9.4 14.5 8 14.5 8s-2.4-4-6.5-4c-.7 0-1.4.1-2 .3" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const SVG_X = '<svg width="10" height="10" viewBox="0 0 12 12" fill="none"><path d="M3 3l6 6M9 3l-6 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>';

function renderSources() {
  const list = $('#srcList');
  const srcs = APP.sources || [];
  let totalAll = 0, totalAct = 0;
  srcs.forEach(s => { if (s.on) { totalAll += s.count; totalAct += s.active_count; } });
  $('#sideTotal').textContent = srcs.length
    ? (totalAct === totalAll ? `총 ${totalAll.toLocaleString()}장` : `${totalAct.toLocaleString()} / ${totalAll.toLocaleString()}장`)
    : '0장';

  const activeSrc = srcs.find(s => s.id === APP.activeSid) || null;
  if ($('#ttlName')) {
    $('#ttlName').textContent = activeSrc ? activeSrc.name : (srcs.length > 1 ? '전체 폴더' : (srcs[0]?.name || '보정 작업실'));
  }
  if ($('#ttlSub')) {
    $('#ttlSub').textContent = srcs.length
      ? `${srcs.length}개 항목 · ${totalAct === totalAll ? totalAll.toLocaleString() + '장' : totalAct.toLocaleString() + '/' + totalAll.toLocaleString() + '장'}`
      : '폴더를 추가해 주세요';
  }

  const nExcl = APP.excluded.size;
  $('#exclRow').classList.toggle('hidden', nExcl === 0);
  $('#exclInfo').textContent = `제외됨 ${nExcl}장`;

  if (!srcs.length) {
    list.innerHTML = '<div class="sb-empty-hint">폴더나 이미지를 끌어다 놓거나<br>위의 + 버튼으로 추가하세요</div>';
    return;
  }
  list.innerHTML = '';

  if (srcs.length > 1) {
    const allRow = document.createElement('div');
    allRow.className = 'src-item' + (APP.activeSid === null ? ' active' : '');
    const allCt = totalAct === totalAll ? `${totalAll}` : `${totalAct}/${totalAll}`;
    allRow.innerHTML = `${SVG_ALL}<span class="src-name">전체 폴더</span><span class="src-ct">${allCt}</span>`;
    allRow.onclick = async () => {
      APP.activeSid = null;
      renderSources();
      if (window.RETOUCH) window.RETOUCH.syncFolderScope();
      await refreshFiles(null);
    };
    list.appendChild(allRow);
  }

  srcs.forEach(s => {
    const el = document.createElement('div');
    el.className = 'src-item' + (APP.activeSid === s.id ? ' active' : '') + (s.on ? '' : ' off') + (_justAddedIds.has(s.id) ? ' just-added' : '');
    const countTxt = s.active_count === s.count ? `${s.count}` : `${s.active_count}/${s.count}`;
    el.innerHTML = `
      ${s.kind === 'files' ? SVG_FILE : SVG_FOLDER}
      <span class="src-name" title="${s.path}">${s.name}</span>
      ${s.cfg ? `<span class="src-cfg-tag">${s.cfg.preset || '개별'}</span>` : ''}
      <span class="src-ct">${countTxt}</span>
      <div class="src-row-acts">
        <button class="src-mini-btn" data-act="toggle" data-tip="${s.on ? '작업에서 잠시 제외' : '작업에 다시 포함'}">${s.on ? SVG_EYE : SVG_EYE_OFF}</button>
        <button class="src-mini-btn del" data-act="del" data-tip="목록에서 빼기">${SVG_X}</button>
      </div>
    `;
    el.querySelector('[data-act="toggle"]').onclick = async e => {
      e.stopPropagation();
      APP.sources = await api('toggle_source', s.id, !s.on);
      await refreshFiles(APP.activeSid);
    };
    el.querySelector('[data-act="del"]').onclick = async e => {
      e.stopPropagation();
      APP.sources = await api('remove_source', s.id);
      if (APP.activeSid === s.id) APP.activeSid = null;
      await refreshFiles(APP.activeSid);
    };
    el.onclick = async () => {
      APP.activeSid = s.id;
      renderSources();
      if (window.RETOUCH) window.RETOUCH.syncFolderScope();
      await refreshFiles(s.id);
    };
    list.appendChild(el);
  });
}

let _refreshSeq = 0;
let _filesVer = 0;
const _stripVer = { '#naiStrip': -1, '#rtStrip': -1, '#cpStrip': -1 };
const _stripObs = {};

async function refreshFiles(focusSid = null) {
  const seq = ++_refreshSeq;
  renderSources();
  const files = await api('list_files', focusSid);
  if (seq !== _refreshSeq) return; // 더 최신 폴더 변경이 있으면 이전 응답 폐기!
  APP.files = files || [];
  _filesVer++;
  if (!APP.files.some(f => f.path === APP.curPath)) {
    const firstActive = APP.files.find(f => !f.excluded) || APP.files[0];
    APP.curPath = firstActive ? firstActive.path : null;
  }
  renderActiveStrip(true);
  if (APP.tab === 'cull' && window.CULL) window.CULL.onFilesChanged();
  if (APP.tab === 'retouch' && window.RETOUCH) window.RETOUCH.onFilesChanged();
  if (APP.tab === 'nai' && window.NAI) window.NAI.onFilesChanged();
  if (APP.tab === 'crop' && window.CROP) window.CROP.onFilesChanged();
}
window.refreshFiles = refreshFiles;

/* 지연 로딩 필름스트립 렌더러 (보이는 탭만 렌더 + IntersectionObserver로 뷰포트 주변만 썸네일 로드!) */
function renderFilmstrip(containerId, onSelect, force = false) {
  const box = $(containerId);
  if (!box) return;
  if (!force && _stripVer[containerId] === _filesVer) {
    syncStripActive();
    return;
  }
  _stripVer[containerId] = _filesVer;
  if (_stripObs[containerId]) {
    _stripObs[containerId].disconnect();
    delete _stripObs[containerId];
  }
  box.innerHTML = '';
  if (!APP.files.length) return;

  const obs = new IntersectionObserver(entries => {
    entries.forEach(en => {
      if (!en.isIntersecting) return;
      const im = en.target;
      if (im.dataset.src) {
        im.src = im.dataset.src;
        delete im.dataset.src;
      }
      obs.unobserve(im);
    });
  }, { root: box, rootMargin: '280px' });
  _stripObs[containerId] = obs;

  const frag = document.createDocumentFragment();
  APP.files.forEach((f, idx) => {
    const d = document.createElement('div');
    d.className = 'fth' + (f.path === APP.curPath ? ' active' : '') + (APP.excluded.has(f.path) ? ' excluded' : '');
    d.dataset.path = f.path;
    d.title = `${f.name} (${idx + 1}/${APP.files.length})`;
    d.innerHTML = `
      <img data-src="${f.thumb}" alt="">
      <div class="fth-name">${f.name}</div>
      ${APP.perKeys.has(f.path) ? '<span class="fth-dot edited" title="개별 손보기 있음"></span>' : ''}
      ${APP.cropOv[f.path] ? '<span class="fth-dot adj" style="right:14px;" title="자르기 위치 조정됨"></span>' : ''}
      <button class="fth-x" title="이 장 포함/제외 (X)">${APP.excluded.has(f.path) ? '+ 포함' : '×'}</button>
    `;
    obs.observe(d.querySelector('img'));
    d.querySelector('.fth-x').onclick = async e => {
      e.stopPropagation();
      await toggleExcludePath(f.path);
    };
    d.onclick = () => {
      APP.curPath = f.path;
      syncStripActive();
      onSelect(f.path);
    };
    frag.appendChild(d);
  });
  box.appendChild(frag);
  syncStripActive();
}

function syncStripActive() {
  $$('.filmstrip .fth').forEach(el => {
    const act = el.dataset.path === APP.curPath;
    el.classList.toggle('active', act);
    el.classList.toggle('excluded', APP.excluded.has(el.dataset.path));
    if (act) el.scrollIntoView({ behavior: 'auto', block: 'nearest', inline: 'center' });
  });
}
window.syncStripActive = syncStripActive;

function renderActiveStrip(force = false) {
  if (APP.tab === 'nai') renderFilmstrip('#naiStrip', p => window.NAI && window.NAI.selectPath(p), force);
  else if (APP.tab === 'retouch') renderFilmstrip('#rtStrip', p => window.RETOUCH && window.RETOUCH.selectPath(p), force);
  else if (APP.tab === 'crop') renderFilmstrip('#cpStrip', p => window.CROP && window.CROP.selectPath(p), force);
}
function renderAllStrips() {
  _filesVer++;
  renderActiveStrip(true);
}
window.renderAllStrips = renderAllStrips;

async function toggleExcludePath(path) {
  if (APP.excluded.has(path)) APP.excluded.delete(path);
  else APP.excluded.add(path);
  await api('set_excluded', [...APP.excluded]);
  APP.sources = await api('rescan', APP.recursive);
  renderSources();
  renderAllStrips();
  if (window.RETOUCH) window.RETOUCH.updateBatchButton();
}
window.toggleExcludePath = toggleExcludePath;

/* 필름스트립 마우스 휠 가로 스크롤 */
$$('.filmstrip').forEach(st => {
  st.addEventListener('wheel', e => {
    if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
      e.preventDefault();
      st.scrollLeft += e.deltaY * 1.4;
    }
  }, { passive: false });
});

/* 폴더/파일 추가 & 드래그앤드롭 */
$('#btnAddFolder').onclick = async () => {
  const s = await api('pick_folder', APP.recursive);
  if (s) { APP.sources = s; await refreshFiles(); }
};
$('#btnAddFiles').onclick = async () => {
  const s = await api('pick_files', APP.recursive);
  if (s) { APP.sources = s; await refreshFiles(); }
};
$('#chkRec').onchange = async e => {
  APP.recursive = e.target.checked;
  APP.sources = await api('rescan', APP.recursive);
  await refreshFiles();
};
$('#btnClearExcl').onclick = async () => {
  APP.excluded.clear();
  await api('set_excluded', []);
  APP.sources = await api('rescan', APP.recursive);
  await refreshFiles();
  toast('제외된 파일을 모두 다시 포함했어요');
};
$('#btnToggleSide').onclick = () => $('#sidebar').classList.toggle('collapsed');

/* macOS 환경 설정 시트 (하위 폴더 포함 · 그래픽카드 가속) */
if ($('#btnAppPrefs')) {
  const closePrefs = () => $('#prefsScrim').classList.remove('show');
  $('#btnAppPrefs').onclick = () => $('#prefsScrim').classList.add('show');
  if ($('#btnPrefsClose')) $('#btnPrefsClose').onclick = closePrefs;
  if ($('#btnPrefsOk')) $('#btnPrefsOk').onclick = closePrefs;
  if ($('#prefsScrim')) $('#prefsScrim').onclick = e => { if (e.target === $('#prefsScrim')) closePrefs(); };
}

const DROP_IC_IDLE = '<svg width="28" height="28" viewBox="0 0 28 28" fill="none"><path d="M4 9.5A2.5 2.5 0 0 1 6.5 7h4.6l2 2.4h8.4A2.5 2.5 0 0 1 24 11.9v8.6A2.5 2.5 0 0 1 21.5 23h-15A2.5 2.5 0 0 1 4 20.5v-11z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M14 12.5v6.5M10.8 15.8h6.4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>';
const DROP_IC_LOAD = '<span class="spin-dot accent" style="width:22px;height:22px;border-width:2.5px;"></span>';

let _dropBusy = false;
let _dragHideT = null;
let _justAddedIds = new Set();

function showDropOv(loading = false, msg = '') {
  const ov = $('#dropOv');
  if (!ov) return;
  if ($('#dropOvIc')) $('#dropOvIc').innerHTML = loading ? DROP_IC_LOAD : DROP_IC_IDLE;
  if ($('#dropOvTitle')) $('#dropOvTitle').textContent = loading ? (msg || '불러오는 중…') : '여기에 놓아서 불러오기';
  if ($('#dropOvSub')) $('#dropOvSub').textContent = loading ? '이미지 목록을 읽고 있어요' : '폴더나 이미지를 여러 개 한 번에 놓을 수 있어요';
  ov.classList.add('show');
}
function hideDropOv() {
  clearTimeout(_dragHideT);
  _dragHideT = null;
  if ($('#dropOv')) $('#dropOv').classList.remove('show');
}

window.onDropped = async paths => {
  clearTimeout(_dragHideT);
  _dragHideT = null;
  if (!paths || !paths.length) { _dropBusy = false; hideDropOv(); return; }
  _dropBusy = true;
  showDropOv(true, `${paths.length}개 항목 불러오는 중…`);
  const prevIds = new Set((APP.sources || []).map(s => s.id));
  const prevPaths = new Set((APP.sources || []).map(s => s.path));
  try {
    APP.sources = await api('add_paths', paths, APP.recursive);
    const added = (APP.sources || []).filter(s => !prevIds.has(s.id));
    _justAddedIds = new Set(added.map(s => s.id));
    if (added.length === 1) APP.activeSid = added[0].id;
    else if (added.length > 1) APP.activeSid = null;
    await refreshFiles(APP.activeSid);
    if (added.length) {
      const addedImgs = added.reduce((acc, s) => acc + (s.count || 0), 0);
      toast(`${added.length}개 항목 (${addedImgs.toLocaleString()}장) 불러왔어요`, 'good');
      // 새로 추가된 첫 항목이 보이게 스크롤 + 하이라이트
      setTimeout(() => {
        const firstNew = $('#srcList .src-item.just-added');
        if (firstNew) firstNew.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        setTimeout(() => { _justAddedIds.clear(); }, 1200);
      }, 30);
    } else {
      const allDup = paths.every(p => prevPaths.has(p) || prevPaths.has(p.replace(/\//g, '\\')));
      toast(allDup ? '이미 목록에 있는 항목이에요' : '불러올 수 있는 이미지(webp·png·jpg)가 없어요', allDup ? '' : 'bad');
    }
  } finally {
    _dropBusy = false;
    hideDropOv();
  }
};

function _isFileDrag(e) {
  const dt = e.dataTransfer;
  if (!dt || !dt.types) return true;
  return Array.from(dt.types).includes('Files');
}
function _kickDragHide() {
  clearTimeout(_dragHideT);
  _dragHideT = setTimeout(() => { if (!_dropBusy) hideDropOv(); }, 280);
}
window.addEventListener('dragenter', e => {
  if (!_isFileDrag(e)) return;
  e.preventDefault();
  if (!_dropBusy) showDropOv(false);
  _kickDragHide();
}, true);
window.addEventListener('dragover', e => {
  if (!_isFileDrag(e)) return;
  e.preventDefault();
  if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
  if (!_dropBusy) showDropOv(false);
  _kickDragHide();
}, true);
window.addEventListener('dragleave', e => {
  if (e.relatedTarget === null && !_dropBusy) _kickDragHide();
}, true);
window.addEventListener('drop', e => {
  e.preventDefault();
  clearTimeout(_dragHideT);
  if (_isFileDrag(e)) {
    // pywebview on_drop 콜백이 도착하기 전에도 즉시 "불러오는 중…" 피드백 표시!
    showDropOv(true, '불러오는 중…');
    _dragHideT = setTimeout(() => { if (!_dropBusy) hideDropOv(); }, 1800);
  } else if (!_dropBusy) {
    hideDropOv();
  }
}, true);

/* 이름 정리 모달 */
$('#btnRenameModal').onclick = async () => {
  const plan = await api('rename_preview');
  const hasUndo = await api('has_rename_log');
  $('#btnRenameUndo').classList.toggle('hidden', !hasUndo);
  const okItems = plan.filter(p => p.status === 'ok');
  const box = $('#renameList');
  if (!plan.length) {
    box.textContent = '불러온 파일이 없어요.';
  } else if (!okItems.length) {
    box.textContent = `정리할 번호가 붙은 파일이 없어요. (총 ${plan.length}장 검사 완료)`;
  } else {
    box.textContent = okItems.map(p => `${p.old}  →  ${p.new}`).join('\n');
    const skip = plan.filter(p => p.status === 'conflict' || p.status === 'exists');
    if (skip.length) box.textContent += `\n\n[건너뜀 ${skip.length}개 — 이름 겹침]\n` + skip.map(p => `- ${p.old}`).join('\n');
  }
  $('#btnRenameApply').disabled = okItems.length === 0;
  $('#btnRenameApply').textContent = `이름 바꾸기 (${okItems.length}개)`;
  $('#renameScrim').classList.add('show');
};
const closeRename = () => $('#renameScrim').classList.remove('show');
$('#btnRenameClose').onclick = closeRename;
$('#btnRenameCancel').onclick = closeRename;
$('#btnRenameApply').onclick = async () => {
  const r = await api('rename_apply', APP.recursive);
  APP.sources = r.sources;
  closeRename();
  await refreshFiles();
  toast(`${r.done}개 파일 이름을 정리했어요`, 'good');
};
$('#btnRenameUndo').onclick = async () => {
  const r = await api('rename_undo', APP.recursive);
  APP.sources = r.sources;
  closeRename();
  await refreshFiles();
  toast(`${r.done}개 파일 이름을 원래대로 되돌렸어요`);
};

/* GPU 전환 & 창 제어 */
if ($('#chkGpu')) {
  $('#chkGpu').onchange = async e => {
    const want = e.target.checked;
    const r = await api('set_gpu', want);
    if (!r.ok) {
      e.target.checked = APP.useGpu;
      toast(r.why || '전환 실패', 'bad');
      return;
    }
    APP.useGpu = want;
    updateGpuBadge(r.device);
    toast(APP.useGpu ? '그래픽카드(DirectML) 모드로 전환했어요' : 'CPU 모드로 전환했어요');
  };
}
function updateGpuBadge(dev) {
  if ($('#chkGpu')) $('#chkGpu').checked = !!APP.useGpu;
  if (dev && $('#devLabel')) $('#devLabel').textContent = dev;
}

$('#winMin').onclick = () => api('win_min');
$('#winMax').onclick = () => api('win_max');
$('#winClose').onclick = () => api('win_close');
if ($('#mainTopbar')) {
  $('#mainTopbar').ondblclick = e => {
    if (e.target.closest('button, nav, input, select')) return;
    api('win_max');
  };
}

/* macOS 라이트/다크 테마 전환 (단색 SF 아이콘) */
const SVG_MOON = '<svg width="15" height="15" viewBox="0 0 16 16" fill="none"><path d="M13.5 9.8A5.7 5.7 0 0 1 6.2 2.5a5.8 5.8 0 1 0 7.3 7.3z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/></svg>';
const SVG_SUN = '<svg width="15" height="15" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="3" stroke="currentColor" stroke-width="1.35"/><path d="M8 1.8v1.6M8 12.6v1.6M1.8 8h1.6M12.6 8h1.6M3.6 3.6l1.1 1.1M11.3 11.3l1.1 1.1M12.4 3.6l-1.1 1.1M4.7 11.3l-1.1 1.1" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>';
function applyTheme(t) {
  if (t === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark');
    if ($('#btnThemeToggle')) $('#btnThemeToggle').innerHTML = SVG_SUN;
  } else {
    document.documentElement.removeAttribute('data-theme');
    if ($('#btnThemeToggle')) $('#btnThemeToggle').innerHTML = SVG_MOON;
  }
  try { localStorage.setItem('retouch_theme', t); } catch (_) {}
}
applyTheme((() => { try { return localStorage.getItem('retouch_theme') || 'light'; } catch (_) { return 'light'; } })());
if ($('#btnThemeToggle')) {
  $('#btnThemeToggle').onclick = () => {
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    applyTheme(isDark ? 'light' : 'dark');
  };
}

/* 창 크기 조절 그립 */
$$('[data-grip]').forEach(g => {
  g.onpointerdown = async e => {
    const mode = g.dataset.grip;
    const [w0, h0] = await api('win_size');
    const x0 = e.screenX, y0 = e.screenY;
    g.setPointerCapture(e.pointerId);
    g.onpointermove = ev => {
      const nw = mode.includes('r') ? w0 + (ev.screenX - x0) : w0;
      const nh = mode.includes('b') ? h0 + (ev.screenY - y0) : h0;
      api('win_resize', nw, nh);
    };
    g.onpointerup = () => { g.onpointermove = null; };
  };
});

/* 배치 진행/완료 공용 모달 콜백 */
window.showRunModal = (title) => {
  $('#runTitle').textContent = title;
  $('#runFill').style.width = '0%';
  $('#runCur').textContent = '준비 중…';
  $('#runStat').textContent = '0 / 0';
  $('#runEta').textContent = '';
  $('#runLog').classList.add('hidden');
  $('#runLog').textContent = '';
  $('#runFoot').innerHTML = '<button class="btn btn-bad" id="btnRunCancel">중지</button>';
  $('#btnRunCancel').onclick = () => api('cancel');
  $('#runScrim').classList.add('show');
};

window.onProgress = d => {
  const pct = d.total ? Math.round((d.n / d.total) * 100) : 0;
  $('#runFill').style.width = pct + '%';
  $('#runCur').textContent = d.current || '';
  $('#runStat').textContent = `${d.n} / ${d.total}`;
  if (d.eta != null && d.eta > 0) $('#runEta').textContent = `남은 시간 약 ${Math.ceil(d.eta)}초`;
};

window.onFinished = st => {
  if (st.error) {
    $('#runTitle').textContent = '처리 오류';
    $('#runLog').classList.remove('hidden');
    $('#runLog').textContent = st.error + '\n' + (st.trace || '');
    $('#runFoot').innerHTML = '<button class="btn btn-primary" onclick="$(\'#runScrim\').classList.remove(\'show\')">닫기</button>';
    return;
  }
  $('#runFill').style.width = '100%';
  $('#runTitle').textContent = st.cancelled ? '처리 중지됨' : '처리 완료!';
  $('#runEta').textContent = `${(st.elapsed || 0).toFixed(1)}초 소요`;
  const lines = [`완료 ${st.done || 0}장 · 건너뜀 ${st.skipped || 0}장 · 실패 ${st.failed || 0}장`];
  if (st.nose_fixed) lines.push(`코 광택 제거: ${st.nose_fixed}장`);
  if (st.recolored) lines.push(`캐릭터 색 적용: ${st.recolored}장`);
  if (st.review && st.review.length) lines.push('\n[확인 필요]\n' + st.review.join('\n'));
  if (st.noface_files && st.noface_files.length) lines.push('\n[얼굴 미검출]\n' + st.noface_files.join('\n'));
  if (st.errors && st.errors.length) lines.push('\n[오류]\n' + st.errors.join('\n'));
  $('#runLog').classList.remove('hidden');
  $('#runLog').textContent = lines.join('\n');

  const foot = $('#runFoot');
  foot.innerHTML = '';
  if (st.open) {
    const bOpen = document.createElement('button');
    bOpen.className = 'btn'; bOpen.textContent = '결과 폴더 열기';
    bOpen.onclick = () => api('open_folder', st.open);
    foot.appendChild(bOpen);
  }
  if (st.outputs_n) {
    const bRv = document.createElement('button');
    bRv.className = 'btn btn-primary'; bRv.textContent = `결과 검수 (${st.outputs_n}장)`;
    bRv.onclick = () => { $('#runScrim').classList.remove('show'); switchTab('review'); };
    foot.appendChild(bRv);
    if (window.REVIEW) window.REVIEW.refreshBadge();
  }
  const bClose = document.createElement('button');
  bClose.className = 'btn'; bClose.textContent = '닫기';
  bClose.onclick = () => $('#runScrim').classList.remove('show');
  foot.appendChild(bClose);
  if (window.RETOUCH) {
    if (window.RETOUCH.refreshVersion) window.RETOUCH.refreshVersion();
    if (APP.tab === 'retouch' && APP.curPath) window.RETOUCH.selectPath(APP.curPath);
  }
};

/* 전역 키보드 단축키 (INPUT/TEXTAREA/SELECT 완벽 가드!) */
document.addEventListener('keydown', e => {
  if ($('#askScrim').classList.contains('show')) {
    if (e.key === 'Escape') { e.preventDefault(); _closeAsk(false); }
    if (e.key === 'Enter') { e.preventDefault(); _closeAsk(true); }
    return;
  }
  if ($('#lightbox').classList.contains('show')) {
    if (e.key === 'Escape' || e.key === ' ') { e.preventDefault(); closeLightbox(); return; }
    if (_lbItem && _lbItem._fromCull && window.CULL) {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); if (window.CULL.stepLightbox) window.CULL.stepLightbox(_lbItem.path, -1); return; }
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); if (window.CULL.stepLightbox) window.CULL.stepLightbox(_lbItem.path, 1); return; }
      if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        const c = e.code || '';
        if (c === 'KeyQ' || c === 'KeyP') { e.preventDefault(); _lbApplyCull('good'); return; }
        if (c === 'KeyW') { e.preventDefault(); _lbApplyCull('bcut'); return; }
        if (c === 'KeyE' || c === 'KeyX') { e.preventDefault(); _lbApplyCull('bad'); return; }
        if (c === 'KeyR' || c === 'KeyU') { e.preventDefault(); _lbApplyCull(null); return; }
      }
    }
    return;
  }
  if ($('#cullCompare') && !$('#cullCompare').classList.contains('hidden') && window.CULL && window.CULL.onCompareKeyDown) {
    if (window.CULL.onCompareKeyDown(e)) return;
  }
  if (e.key === 'Escape') {
    for (const id of ['#prefsScrim', '#exportScrim', '#renameScrim', '#cullExportScrim']) {
      const el = $(id);
      if (el && el.classList.contains('show')) { e.preventDefault(); el.classList.remove('show'); return; }
    }
  }
  const tag = (e.target && e.target.tagName) || '';
  if (tag === 'TEXTAREA' || tag === 'SELECT' || (tag === 'INPUT' && !['checkbox', 'range', 'button'].includes(e.target.type))) return;

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'o') {
    e.preventDefault(); $('#btnAddFolder').click(); return;
  }
  if (APP.tab === 'cull' && window.CULL) { window.CULL.onKeyDown(e); return; }
  if (APP.tab === 'nai' && window.NAI) { window.NAI.onKeyDown(e); return; }
  if (APP.tab === 'retouch' && window.RETOUCH) { window.RETOUCH.onKeyDown(e); return; }
  if (APP.tab === 'crop' && window.CROP) { window.CROP.onKeyDown(e); return; }
  if (APP.tab === 'review' && window.REVIEW) { window.REVIEW.onKeyDown(e); return; }
});
document.addEventListener('keyup', e => {
  if (e.code === 'Space') {
    if (window.RETOUCH) window.RETOUCH.setHoldOrig(false);
    if (window.NAI) window.NAI.setHoldOrig(false);
    if (window.REVIEW) window.REVIEW.setHoldOrig(false);
  }
});

/* 즉각 반응하는 macOS 플로팅 툴팁 (아이콘·버튼에 마우스 올리면 140ms 만에 말풍선 표시) */
(() => {
  const tip = document.createElement('div');
  tip.className = 'mac-tip';
  document.body.appendChild(tip);
  let curEl = null, showT = null;

  function hideTip() {
    clearTimeout(showT);
    curEl = null;
    tip.classList.remove('show');
  }

  function showTipFor(el) {
    const txt = el.dataset.tip || el.getAttribute('title');
    if (!txt) return;
    if (el.hasAttribute('title')) {
      el.dataset.tip = txt;
      el.removeAttribute('title'); // 기본 느린 윈도우 title 툴팁과 겹치지 않게!
    }
    tip.textContent = txt;
    tip.classList.add('show');
    const r = el.getBoundingClientRect();
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = r.left + r.width / 2 - tw / 2;
    left = Math.max(8, Math.min(window.innerWidth - tw - 8, left));
    let top = r.top - th - 8;
    if (top < 8) top = r.bottom + 8;
    if (top + th > window.innerHeight - 8) top = Math.max(8, window.innerHeight - th - 8);
    tip.style.left = Math.round(left) + 'px';
    tip.style.top = Math.round(top) + 'px';
  }

  document.addEventListener('pointerover', e => {
    const target = e.target.closest('[data-tip], [title]');
    if (!target || target === curEl) return;
    // 파일명/카드 전체 title은 버튼·아이콘보다 덜 방해되도록 버튼/아이콘/컨트롤 우선
    hideTip();
    curEl = target;
    const isIcon = target.matches('button, .iconbtn, .src-mini-btn, .light, .hue-dot, .sdot, input, select, label');
    showT = setTimeout(() => { if (curEl === target) showTipFor(target); }, isIcon ? 140 : 420);
  });
  document.addEventListener('pointerout', e => {
    if (curEl && !curEl.contains(e.relatedTarget)) hideTip();
  });
  document.addEventListener('pointerdown', hideTip);
  document.addEventListener('scroll', hideTip, true);
})();

/* 앱 부트스트랩 */
async function boot() {
  const st = await api('get_state');
  APP.state = st;
  APP.sources = st.sources || [];
  APP.excluded = new Set(st.excluded || []);
  APP.perKeys = new Set(st.per_keys || []);
  APP.cropOv = st.crop_ov || {};
  APP.useGpu = !!st.use_gpu;
  $('#verPill').textContent = 'v' + st.version;
  updateGpuBadge();
  api('device').then(d => updateGpuBadge(d));
  if (st.gpu_notice) toast(st.gpu_notice, 'bad');

  if (window.CULL) window.CULL.init(st);
  if (window.NAI) window.NAI.init(st);
  if (window.RETOUCH) window.RETOUCH.init(st);
  if (window.CROP) window.CROP.init(st);
  if (window.REVIEW) window.REVIEW.init(st);
  syncAllRangeFills();

  await refreshFiles();

  // 업데이트 확인 (백그라운드)
  api('check_update').then(u => {
    if (u && u.newer) {
      const b = $('#btnUpdate');
      b.classList.remove('hidden');
      b.textContent = `업데이트 v${u.latest}`;
      b.onclick = async () => {
        const ok = await ask(`새 버전 v${u.latest}`, (u.notes || []).join('\n') || '지금 업데이트할까요?', { okText: '업데이트' });
        if (!ok) return;
        showRunModal(`v${u.latest} 업데이트 중…`);
        window.onUpdateProgress = m => { $('#runCur').textContent = m; };
        window.onUpdateDone = r => {
          if (r.ok) {
            $('#runTitle').textContent = '업데이트 완료!';
            $('#runFill').style.width = '100%';
            $('#runCur').textContent = '앱을 다시 켜면 새 버전이 적용돼요.';
            $('#runFoot').innerHTML = '<button class="btn btn-primary" onclick="api(\'restart_app\')">지금 다시 켜기</button>';
          } else {
            $('#runTitle').textContent = '업데이트 실패';
            $('#runCur').textContent = r.error || '';
            $('#runFoot').innerHTML = '<button class="btn" onclick="$(\'#runScrim\').classList.remove(\'show\')">닫기</button>';
          }
        };
        api('apply_update');
      };
    }
  }).catch(() => {});
}

window.addEventListener('pywebviewready', boot);
if (window.pywebview && window.pywebview.api) boot();
