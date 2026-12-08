/* ⑤ 검수 — 통합 결과 훑어보기 (←/→ 이동 + 줌/팬 + 분할 비교 + 승인 + NAI 찐빠보정 바로 연결) */
window.REVIEW = (() => {
  let items = [];
  let filter = 'all';
  let curIdx = 0;
  let zoomer = null;
  let natW = 0;

  function init(st) {
    zoomer = new CompareZoomer({
      wrap: $('#rvCompare'),
      inner: $('#rvInner'),
      divider: $('#rvDivider'),
      clip: $('#rvBeforeClip'),
      pctEl: $('#rvZPct'),
    });
    $('#rvZIn').onclick = () => zoomer.setScale(zoomer.scale * 1.25);
    $('#rvZOut').onclick = () => zoomer.setScale(zoomer.scale / 1.25);
    $('#rvZFit').onclick = () => zoomer.fit();
    $('#rvZ1').onclick = () => zoomer.oneToOne(natW);

    $$('#rvFilterSeg button').forEach(b => {
      b.onclick = () => {
        filter = b.dataset.f;
        $$('#rvFilterSeg button').forEach(x => x.classList.toggle('active', x === b));
        curIdx = 0;
        renderList();
        showCurrent();
      };
    });

    $('#btnRvPrev').onclick = () => step(-1);
    $('#btnRvNext').onclick = () => step(1);

    $('#btnRvApprove').onclick = async () => {
      const it = filtered()[curIdx];
      if (!it) return;
      const nextVal = !it.approved;
      await api('review_approve', it.i, nextVal);
      it.approved = nextVal;
      renderList();
      if (nextVal) step(1);
    };

    $('#btnRvPlain').onclick = async () => {
      const it = filtered()[curIdx];
      if (!it) return;
      toast('얼굴·몸 보정 빼고 다시 처리 중…');
      const r = await api('review_redo', it.i, 'plain');
      if (!r.ok) { toast(r.why || '재처리 실패', 'bad'); return; }
      it.edited = 'plain';
      it.after_thumb = r.after_thumb;
      it.after_raw = r.after_raw;
      renderList();
      showCurrent();
      toast('재처리 완료!', 'good');
    };

    $('#btnRvNai').onclick = () => {
      const it = filtered()[curIdx];
      if (it) jumpToNai(it.dst);
    };

    updateBadge(st.review_warn || 0);
  }

  function updateBadge(n) {
    const b = $('#rvBadge');
    b.textContent = n;
    b.classList.toggle('hidden', n <= 0);
  }

  async function refreshBadge() {
    const list = await api('review_list');
    updateBadge(list.filter(x => x.warn && !x.approved).length);
  }

  async function load() {
    items = await api('review_list');
    updateBadge(items.filter(x => x.warn && !x.approved).length);
    curIdx = 0;
    renderList();
    showCurrent();
  }

  function filtered() {
    if (filter === 'warn') return items.filter(x => x.warn);
    if (filter === 'todo') return items.filter(x => !x.approved);
    return items;
  }

  function renderList() {
    const list = filtered();
    $('#rvCount').textContent = `${list.length}장`;
    const box = $('#rvList');
    box.innerHTML = '';
    if (!list.length) {
      box.innerHTML = '<div class="muted" style="padding:18px;text-align:center;">표시할 항목이 없어요</div>';
      return;
    }
    list.forEach((it, idx) => {
      const row = document.createElement('div');
      row.className = 'rv-row' + (idx === curIdx ? ' active' : '');
      const badges = [];
      if (it.warn) badges.push('<span style="color:var(--bad-tx);font-weight:600;">확인 필요</span>');
      if (it.edited === 'plain') badges.push('<span style="color:var(--warn-tx);font-weight:600;">색감만</span>');
      if (it.approved) badges.push('<span style="color:var(--good-tx);font-weight:600;">승인됨</span>');
      row.innerHTML = `
        <img src="${it.after_thumb}" loading="lazy" alt="">
        <div class="rv-row-info">
          <div class="rv-row-name" title="${it.name}">${it.name}</div>
          <div class="rv-row-sub"><span>${it.folder}</span>${badges.join(' ')}</div>
        </div>
      `;
      row.onclick = () => { curIdx = idx; renderList(); showCurrent(); };
      box.appendChild(row);
    });
    const act = box.querySelector('.rv-row.active');
    if (act) act.scrollIntoView({ block: 'nearest' });
  }

  function showCurrent() {
    const list = filtered();
    const it = list[curIdx];
    const has = !!it;
    $('#rvEmpty').classList.toggle('hidden', has);
    $('#rvCompare').classList.toggle('hidden', !has);
    $('#rvZoomBar').classList.toggle('hidden', !has);
    if (!has) {
      $('#rvFileName').textContent = '검수할 항목 없음';
      $('#rvIdxLabel').textContent = '';
      return;
    }
    $('#rvFileName').textContent = it.name;
    $('#rvIdxLabel').textContent = `${curIdx + 1} / ${list.length}` + (it.warn ? ' · 확인 필요' : '');
    $('#btnRvApprove').textContent = it.approved ? '승인됨' : '승인';
    const afterImg = $('#rvAfterImg');
    afterImg.onload = () => { natW = afterImg.naturalWidth; zoomer.fit(); };
    afterImg.src = it.after_raw;
    $('#rvBeforeImg').src = it.before_raw || it.after_raw;
    zoomer.setSplit(0.5);
  }

  function step(delta) {
    const list = filtered();
    if (!list.length) return;
    curIdx = (curIdx + delta + list.length) % list.length;
    renderList();
    showCurrent();
  }

  function onKeyDown(e) {
    if (e.code === 'Space') { e.preventDefault(); zoomer.setHoldOrig(true); return; }
    if (e.key === 'ArrowRight') { e.preventDefault(); step(1); return; }
    if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); return; }
    if (e.key === 'Enter') { e.preventDefault(); $('#btnRvApprove').click(); return; }
    if (e.key === '+' || e.key === '=') zoomer.setScale(zoomer.scale * 1.25);
    if (e.key === '-') zoomer.setScale(zoomer.scale / 1.25);
    if (e.key === '0') zoomer.fit();
    if (e.key === '1') zoomer.oneToOne(natW);
  }

  return {
    init,
    onEnter: load,
    refreshBadge,
    setHoldOrig: on => zoomer && zoomer.setHoldOrig(on),
    onKeyDown,
  };
})();
