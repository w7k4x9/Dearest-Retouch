/* ① 셀렉 — 내 안목 복사 2갈래 얼굴 선별 (그룹 후보 비교 + 세트 수준 이하 솎아내기) */
window.CULL = (() => {
  let mode = 'group';      // 'group' | 'set'
  let data = null;         // 분석 결과
  let curGroupIdx = 0;
  let hideDoneGroups = false; // 이미 선택한 그룹 숨기기 토글
  let setFilter = 'all';   // 'all' | 'bad' | 'warn' | 'good'
  let setChar = 'ALL';
  let picks = new Set();   // 통과/합격 경로
  let rejects = new Set(); // 탈락 경로
  let refs = new Set();    // ⭐ 기준 얼굴 고정 경로 (우리 캐 정확한 데포르메 앵커)
  let charDeforms = {};    // {캐릭터명: 'm_mid'|'m_young'|...}
  let cutoffScore = 55;    // 세트 모드 커트라인 일괄 컷 점수
  let lastFiltered = [];   // 현재 필터링된 전체 항목 (Shift+클릭 범위 지정 & 무한 스크롤용)
  let lastClickedIdx = -1; // Shift+클릭 시작 인덱스
  let renderedCount = 0;   // 현재 DOM에 그려진 카드 수 (120장씩 점진 렌더)
  let gridObs = null;      // 무한 스크롤 Observer
  const PAGE_SIZE = 120;

  const BUCKET_SHORT = {
    auto: '자동', m_mid: '남·중년', m_young: '남·청년', m_teen: '남·청소년', m_boy: '남·소년',
    f_mid: '여·중년', f_young: '여·청년', f_teen: '여·청소년', f_girl: '여·소녀',
  };

  function init(st) {
    charDeforms = Object.assign({}, st.char_deforms || {});
    renderProfilePill(st.cull);

    $$('#cullModeSeg button').forEach(b => {
      b.onclick = () => {
        mode = b.dataset.mode;
        $$('#cullModeSeg button').forEach(x => x.classList.toggle('active', x === b));
        if (data && data.mode !== mode) {
          // 이미 파일이 있으면 새 모드로 재분석 유도
          toast(mode === 'group' ? '같은 장면 후보 비교 모드 — [내 안목으로 분석]을 눌러주세요' : '세트 수준 이하 솎아내기 모드 — [내 안목으로 분석]을 눌러주세요');
        }
      };
    });

    // 이전 세션에 저장해 둔 셀렉 합격/탈락 자동 복구
    api('cull_load_session').then(s => {
      if (!s) return;
      (s.picks || []).forEach(p => picks.add(p));
      (s.rejects || []).forEach(p => { if (!picks.has(p)) rejects.add(p); });
    }).catch(() => {});

    $('#cullFaceZoom').onchange = () => renderView();
    $('#cullDeform').onchange = () => {
      if (data) toast('데포르메 기준 변경됨 — [다시 분석]을 누르면 반영돼요');
    };
    $('#btnCullRun').onclick = async () => {
      if (data) {
        const ok = await ask('다시 분석', '지금 설정으로 다시 채점할까요?\n(이미 선택·탈락해 둔 항목은 그대로 유지됩니다)', { okText: '다시 분석' });
        if (!ok) return;
      }
      runAnalyze();
    };
    $('#btnCullStop').onclick = () => api('cull_cancel');

    // 인스펙터 일괄 정리 도구 바인딩
    const cutRng = $('#setCutRange');
    if (cutRng) {
      cutRng.oninput = () => {
        cutoffScore = Math.round(parseFloat(cutRng.value));
        $('#setCutVal').textContent = `${cutoffScore}점`;
        updateBulkControls();
      };
    }
    if ($('#btnApplyCut')) {
      $('#btnApplyCut').onclick = () => {
        if (!lastFiltered.length) return;
        let nRej = 0, nOk = 0;
        lastFiltered.forEach(it => {
          if (it.score < cutoffScore) { rejects.add(it.path); picks.delete(it.path); nRej++; }
          else { picks.add(it.path); rejects.delete(it.path); nOk++; }
        });
        syncRenderedCardStates();
        updateFooter();
        toast(`${cutoffScore}점 기준: ${nRej.toLocaleString()}장 탈락 / ${nOk.toLocaleString()}장 합격`, 'good');
      };
    }
    if ($('#btnBulkReject')) {
      $('#btnBulkReject').onclick = () => {
        if (!lastFiltered.length) return;
        lastFiltered.forEach(it => { rejects.add(it.path); picks.delete(it.path); });
        syncRenderedCardStates();
        updateFooter();
        toast(`현재 목록 ${lastFiltered.length.toLocaleString()}장을 탈락 처리했어요`, 'good');
      };
    }
    if ($('#btnBulkApprove')) {
      $('#btnBulkApprove').onclick = () => {
        if (!lastFiltered.length) return;
        lastFiltered.forEach(it => { picks.add(it.path); rejects.delete(it.path); });
        syncRenderedCardStates();
        updateFooter();
        toast(`현재 목록 ${lastFiltered.length.toLocaleString()}장을 합격 처리했어요`, 'good');
      };
    }

    $('#btnCullRebuild').onclick = async () => {
      const ok = await ask('안목 프로필 재학습', '7~12월 이미지\\업로드용 폴더 전체에서 얼굴을 다시 추출해 안목 기준을 갱신할까요?\n(약 3~5분 소요됩니다)', { okText: '재학습 시작' });
      if (!ok) return;
      showRunModal('7~12월 업로드용 안목 학습 중…');
      window.onCullProfileProgress = p => {
        const pct = p.total ? Math.round((p.done / p.total) * 100) : 0;
        $('#runFill').style.width = pct + '%';
        $('#runCur').textContent = `인물 얼굴 ${p.kept}장 추출됨 (${p.elapsed}초)`;
        $('#runStat').textContent = `${p.done} / ${p.total}`;
      };
      window.onCullProfileDone = r => {
        $('#runScrim').classList.remove('show');
        if (r.ok) {
          renderProfilePill(r.status);
          toast(`안목 프로필 갱신 완료! (${r.stats.kept}장 학습)`, 'good');
        } else {
          toast('학습 실패: ' + r.error, 'bad');
        }
      };
      const r = await api('cull_rebuild_profile');
      if (!r.ok) { $('#runScrim').classList.remove('show'); toast(r.why, 'bad'); }
    };

    $('#btnCullToRetouch').onclick = async () => {
      const kept = [...picks];
      const bad = [...rejects];
      if (!kept.length && !bad.length) return;
      const r = await api('cull_pass_to_retouch', kept, bad);
      APP.sources = r.sources;
      APP.excluded = new Set(await api('set_excluded', [...APP.excluded, ...bad].filter(p => !picks.has(p))));
      await refreshFiles();
      toast(`합격 ${kept.length}장을 보정 탭으로 넘겼어요 (탈락 ${bad.length}장 제외)`, 'good');
      switchTab('retouch');
    };

    $('#btnCullMoveBad').onclick = async () => {
      const bad = [...rejects];
      if (!bad.length) { toast('탈락 표시된 파일이 없어요'); return; }
      const ok = await ask('탈락 파일 이동', `탈락 표시된 ${bad.length}장을 각 폴더의 '_탈락' 폴더로 옮길까요?\n(실행취소로 언제든 되돌릴 수 있어요)`, { okText: `${bad.length}장 이동` });
      if (!ok) return;
      const r = await api('cull_move_rejected', bad);
      if (!r || !r.ok) { toast((r && r.why) || '이동 실패', 'bad'); return; }
      APP.sources = r.sources;
      $('#btnCullUndoMove').classList.toggle('hidden', !r.can_undo);
      const movedSet = new Set(r.moved_paths || bad);
      movedSet.forEach(p => { rejects.delete(p); picks.delete(p); refs.delete(p); });
      // 화면에서도 이동된 파일 즉시 제거 + 이미 정리 끝난 그룹 건너뛰고 미완료 그룹으로 바로 이동!
      if (data) {
        if (data.mode === 'group') {
          data.groups.forEach(g => { g.items = g.items.filter(it => !movedSet.has(it.path)); g.count = g.items.length; });
          data.groups = data.groups.filter(g => g.count > 0);
          // 이동 후에도 남은 미완료(미선택) 그룹으로 자동 포커스!
          const nextTodo = findNextUndecidedGroup(-1);
          curGroupIdx = nextTodo >= 0 ? nextTodo : Math.min(curGroupIdx, Math.max(0, data.groups.length - 1));
        } else {
          data.items = data.items.filter(it => !movedSet.has(it.path));
        }
        renderView();
      }
      await refreshFiles();
      toast(`${r.moved}장을 _탈락 폴더로 옮겼어요`, 'good');
    };

    $('#btnCullUndoMove').onclick = async () => {
      const r = await api('cull_undo_move');
      if (!r.ok) { toast(r.why, 'bad'); return; }
      APP.sources = r.sources;
      $('#btnCullUndoMove').classList.toggle('hidden', !r.can_undo);
      await refreshFiles();
      toast(`${r.restored}장을 원래 폴더로 되돌렸어요`, 'good');
    };

    $('#btnCullExportTxt').onclick = async () => {
      const badItems = getBadItems();
      if (!badItems.length) { toast('탈락·수준 이하 항목이 없어요'); return; }
      const r = await api('cull_export_reroll', badItems);
      if (r.ok) {
        toast(`재생성 목록 저장 완료 (${badItems.length}장)`, 'good');
        api('open_folder', r.dir);
      }
    };
  }

  const SVG_STAR = '<svg width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M8 2.2l1.8 3.6 4 .6-2.9 2.8.7 4-3.6-1.9-3.6 1.9.7-4-2.9-2.8 4-.6L8 2.2z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/></svg>';
  const SVG_WAND = '<svg width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M3 13l7-7 2 2-7 7H3v-2z" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/><path d="M11.5 2v2.4M10.3 3.2h2.4M4.5 3.5v2M3.5 4.5h2" stroke="currentColor" stroke-width="1.25" stroke-linecap="round"/></svg>';

  function renderProfilePill(st) {
    const el = $('#cullProfilePill');
    if (!st || !st.profile_ok) {
      el.innerHTML = `<span class="dot off"></span><span>안목 프로필 없음</span>`;
      return;
    }
    const fb = st.feedback || { good: 0, bad: 0 };
    const bks = (st.profile && st.profile.buckets) || {};
    const tip = Object.entries(bks).filter(([, n]) => n > 0).map(([k, n]) => `${BUCKET_SHORT[k] || k} ${n}장`).join(' · ');
    el.title = tip ? `나이대별 학습 풀: ${tip}` : '';
    el.innerHTML = `<span class="dot"></span><span>안목 <strong>${st.profile.count.toLocaleString()}</strong>장 · 합격 ${fb.good} / 탈락 ${fb.bad}</span>`;
  }

  async function refreshCharBar() {
    const sec = $('#cullCharSec');
    const bar = $('#cullCharBar');
    if (!bar || !sec) return;
    const list = await api('cull_detect_chars');
    if (!list || !list.length) { sec.classList.add('hidden'); return; }
    sec.classList.remove('hidden');
    if ($('#cullCharCount')) $('#cullCharCount').textContent = `${list.length}명`;
    bar.innerHTML = '';
    const optsHtml = Object.entries(BUCKET_SHORT).map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
    list.slice(0, 16).forEach(info => {
      const row = document.createElement('div');
      row.className = 'char-age-row';
      const curVal = (charDeforms[info.char] && charDeforms[info.char] !== 'auto') ? charDeforms[info.char] : (info.effective || 'auto');
      const autoHint = (info.saved === 'auto' && info.inferred !== 'auto') ? ' (자동)' : '';
      row.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"><strong>${info.char}</strong> <span class="tiny">${info.count}</span></span><select title="${info.char}${autoHint}">${optsHtml}</select>`;
      const sel = row.querySelector('select');
      sel.value = curVal;
      sel.onchange = async () => {
        const v = sel.value;
        charDeforms[info.char] = v;
        await api('cull_set_char_deform', info.char, v);
        toast(`${info.char} → ${BUCKET_SHORT[v]} 저장됨` + (data ? ' ([다시 분석] 시 반영)' : ''), 'good');
      };
      bar.appendChild(row);
    });
  }

  function updateBulkControls() {
    const nUnder = lastFiltered.filter(it => it.score < cutoffScore).length;
    if ($('#btnApplyCut')) $('#btnApplyCut').textContent = `${cutoffScore}점 미만 ${nUnder.toLocaleString()}장 컷`;
    if ($('#btnBulkReject')) $('#btnBulkReject').textContent = `목록 탈락 (${lastFiltered.length.toLocaleString()})`;
  }

  async function runAnalyze() {
    const useAes = $('#cullUseAes').checked;
    const deformPreset = $('#cullDeform') ? $('#cullDeform').value : 'auto';
    const r = await api('cull_analyze', mode, useAes, null, deformPreset, [...refs], charDeforms);
    if (!r.ok) { toast(r.why || '분석 시작 실패', 'bad'); return; }
    $('#btnCullRun').classList.add('hidden');
    $('#btnCullStop').classList.remove('hidden');
    $('#cullEmpty').classList.remove('hidden');
    $('#cullGrid').classList.add('hidden');
    $('#cullEmpty').innerHTML = `
      <div class="empty-drop-inner">
        <div class="spin-dot accent" style="width:28px;height:28px;border-width:3px;margin-bottom:14px;"></div>
        <h2 id="cullProgTxt">얼굴 분석 중… 0 / ${r.total}</h2>
        <p id="cullProgFile">색감을 제거하고 얼굴 구조·눈매·데포르메·안목 일치도를 계산하고 있습니다.</p>
      </div>
    `;
  }

  window.onCullProgress = p => {
    const t = $('#cullProgTxt'), f = $('#cullProgFile');
    if (t) t.textContent = `얼굴 분석 중… ${p.done} / ${p.total} (${Math.round(p.done / Math.max(p.total, 1) * 100)}%)`;
    if (f) f.textContent = p.name || '';
  };

  window.onCullDone = res => {
    $('#btnCullRun').classList.remove('hidden');
    $('#btnCullRun').disabled = false;
    $('#btnCullStop').classList.add('hidden');
    if (res.error) {
      toast('분석 오류: ' + res.error, 'bad');
      return;
    }
    const prevPicks = new Set(picks);
    const prevRejects = new Set(rejects);
    const validPaths = new Set();
    if (res.mode === 'group') {
      (res.groups || []).forEach(g => (g.items || []).forEach(it => validPaths.add(it.path)));
    } else {
      (res.items || []).forEach(it => validPaths.add(it.path));
    }

    data = res;
    picks.clear();
    rejects.clear();
    // 기존에 선택/탈락해 둔 기록은 사라지지 않게 그대로 보존!
    prevPicks.forEach(p => { if (validPaths.has(p)) picks.add(p); });
    prevRejects.forEach(p => { if (validPaths.has(p) && !picks.has(p)) rejects.add(p); });

    curGroupIdx = 0;
    setFilter = 'all';
    setChar = 'ALL';

    // 초기 자동 복구 (cull_feedback.json의 저장된 합격 101장 등 + 이전 세션 기록 자동 복원!)
    let restoredGood = 0;
    if (res.mode === 'group') {
      res.groups.forEach(g => {
        if (!g.items.length) return;
        const savedGoods = g.items.filter(it => it.user_label === 'good' || picks.has(it.path));
        if (savedGoods.length) {
          savedGoods.forEach(it => { picks.add(it.path); rejects.delete(it.path); restoredGood++; });
          // 이미 선택한 그룹의 나머지 후보는 자동으로 탈락 복원!
          g.items.forEach(it => {
            if (!picks.has(it.path)) rejects.add(it.path);
          });
        } else {
          g.items.forEach(it => {
            if (it.user_label === 'bad' && !picks.has(it.path)) rejects.add(it.path);
          });
        }
      });
      const firstTodo = findNextUndecidedGroup(-1);
      if (firstTodo >= 0) curGroupIdx = firstTodo;
    } else {
      res.items.forEach(it => {
        if (picks.has(it.path) || rejects.has(it.path)) return;
        if (it.user_label === 'bad' || (!it.user_label && it.tier === 'bad')) rejects.add(it.path);
        else if (it.user_label === 'good' || (!it.user_label && it.tier === 'good')) picks.add(it.path);
      });
    }
    if (res.feedback) {
      api('cull_status').then(renderProfilePill);
    }
    saveSessionSoon();
    renderView();
    if (restoredGood > 0) {
      toast(`${res.total}장 분석 완료 · 이전 선택 ${restoredGood}장 자동 복구됨!`, 'good');
    } else {
      toast(`${res.total}장 얼굴 분석 완료!`, 'good');
    }
  };

  function getBadItems() {
    if (!data) return [];
    const out = [];
    if (data.mode === 'group') {
      data.groups.forEach(g => g.items.forEach(it => { if (rejects.has(it.path)) out.push(it); }));
    } else {
      data.items.forEach(it => { if (rejects.has(it.path) || it.tier === 'bad') out.push(it); });
    }
    return out;
  }

  let _sessT = null;
  function saveSessionSoon() {
    clearTimeout(_sessT);
    _sessT = setTimeout(() => {
      api('cull_save_session', [...picks], [...rejects]).catch(() => {});
    }, 300);
  }

  function updateFooter() {
    saveSessionSoon();
    const nP = picks.size, nR = rejects.size;
    const hasFiles = (APP.files || []).length > 0;
    $('#cullSummary').innerHTML = (data || nP || nR)
      ? `<span>합격 <strong style="color:var(--good-tx)">${nP.toLocaleString()}장</strong> · 탈락 <strong style="color:var(--bad-tx)">${nR.toLocaleString()}장</strong></span>`
      : (hasFiles ? `<span>${APP.files.length.toLocaleString()}장 준비됨 · 분석을 시작하세요</span>` : '<span>폴더를 넣고 분석을 시작하세요</span>');
    const hasData = !!data;
    const nBadItems = getBadItems().length;
    const canUndo = !$('#btnCullUndoMove').classList.contains('hidden');
    const showPost = nR > 0 || nBadItems > 0 || canUndo;
    if ($('#cullPostBtns')) $('#cullPostBtns').classList.toggle('hidden', !showPost);
    $('#btnCullToRetouch').classList.toggle('hidden', !hasData && nP === 0);
    $('#btnCullToRetouch').disabled = (nP === 0 && nR === 0);
    $('#btnCullRun').textContent = hasData ? '다시 분석' : '내 안목으로 분석';
    $('#btnCullRun').classList.toggle('btn-primary', !hasData);
    $('#btnCullMoveBad').disabled = (nR === 0);
    $('#btnCullExportTxt').disabled = nBadItems === 0;
  }

  function renderView() {
    if (!data) return;
    $('#cullEmpty').classList.add('hidden');
    $('#cullSubbar').classList.remove('hidden');
    $('#cullGrid').classList.remove('hidden');

    if (data.mode === 'group') renderGroupMode();
    else renderSetMode();
    updateFooter();
  }

  function isGroupDone(g) {
    if (!g || !g.items || !g.items.length) return true;
    return g.items.some(it => picks.has(it.path)) || g.items.every(it => rejects.has(it.path));
  }

  function findNextUndecidedGroup(fromIdx) {
    const groups = (data && data.groups) || [];
    if (!groups.length) return -1;
    for (let step = 1; step <= groups.length; step++) {
      const idx = (fromIdx + step + groups.length) % groups.length;
      if (!isGroupDone(groups[idx])) return idx;
    }
    return -1;
  }

  /* 갈래 1: 같은 장면 후보끼리 비교 */
  function renderGroupMode() {
    if ($('#cullBulkSec')) $('#cullBulkSec').classList.remove('hidden');
    const rail = $('#cullGroupRail');
    rail.classList.remove('hidden');
    const groups = data.groups || [];
    if (!groups.length) {
      $('#cullGrid').innerHTML = '<div class="muted" style="padding:24px;">표시할 그룹이 없어요.</div>';
      return;
    }
    if (curGroupIdx >= groups.length) curGroupIdx = 0;

    // 왼쪽 그룹 레일 (미완료만 보기 지원 + 완료된 그룹 확실히 구분)
    rail.innerHTML = '';
    let doneN = 0;
    groups.forEach((g, idx) => {
      const hasPick = g.items.some(it => picks.has(it.path));
      const allRej = g.items.length > 0 && g.items.every(it => rejects.has(it.path));
      const done = hasPick || allRej;
      if (done) doneN++;
      if (hideDoneGroups && done && idx !== curGroupIdx) return;
      const el = document.createElement('div');
      el.className = 'cg-item' + (idx === curGroupIdx ? ' active' : '') + (done ? ' done' : '');
      const stTxt = hasPick ? '완료' : (allRej ? '전체 탈락' : '미정');
      el.innerHTML = `
        <div class="cg-name" title="${g.key}">${g.key}</div>
        <div class="cg-meta"><span>${g.count}장 · 1위 ${g.best_score}점</span><span style="${done ? 'color:var(--good-tx);font-weight:600;' : ''}">${stTxt}</span></div>
      `;
      el.onclick = () => { curGroupIdx = idx; renderGroupMode(); };
      rail.appendChild(el);
    });
    const actRail = rail.querySelector('.cg-item.active');
    if (actRail) actRail.scrollIntoView({ block: 'nearest' });

    const g = groups[curGroupIdx];
    const gDone = isGroupDone(g);
    const remainN = groups.length - doneN;
    lastFiltered = g.items || [];
    lastClickedIdx = -1;
    if (window.syncRangeFill) window.syncRangeFill($('#setCutRange'));
    updateBulkControls();

    $('#cullSubLeft').innerHTML = `
      <strong>${g.key}</strong>
      <span class="muted">(${curGroupIdx + 1}/${groups.length} · 남은 미정 ${remainN}개${gDone ? ' · 이미 완료된 그룹' : ''})</span>
    `;
    $('#cullSubRight').innerHTML = `
      <button class="btn btn-sm ${hideDoneGroups ? 'btn-primary' : ''}" id="cgHideDone" data-tip="이미 고른 그룹은 왼쪽 목록에서 숨기고 미정 그룹만 봅니다">미정만 보기 (${remainN})</button>
      <button class="btn btn-bad btn-sm" id="cgRejectAll" data-tip="이 장면 후보 ${g.count}장을 한 번에 모두 탈락하고 다음 미정 그룹으로 이동 (X)">이 그룹 전체 탈락</button>
      <button class="btn btn-sm" id="cgAutoAll" data-tip="아직 안 고른 그룹들의 AI 1위만 자동 합격, 나머지는 탈락">미정 1위 자동 픽</button>
      <button class="btn btn-sm" id="cgPrev" data-tip="이전 그룹 (←)">이전</button>
      <button class="btn btn-sm" id="cgNext" data-tip="다음 미정 그룹 (→)">다음</button>
    `;
    $('#cgHideDone').onclick = () => {
      hideDoneGroups = !hideDoneGroups;
      if (hideDoneGroups && isGroupDone(groups[curGroupIdx])) {
        const nxt = findNextUndecidedGroup(curGroupIdx);
        if (nxt >= 0) curGroupIdx = nxt;
      }
      renderGroupMode();
    };
    $('#cgPrev').onclick = () => { curGroupIdx = (curGroupIdx - 1 + groups.length) % groups.length; renderGroupMode(); };
    $('#cgNext').onclick = () => {
      const nxt = hideDoneGroups ? findNextUndecidedGroup(curGroupIdx) : -1;
      curGroupIdx = nxt >= 0 ? nxt : ((curGroupIdx + 1) % groups.length);
      renderGroupMode();
    };
    $('#cgRejectAll').onclick = () => rejectWholeGroup(g);
    $('#cgAutoAll').onclick = () => {
      let nFilled = 0;
      groups.forEach(gr => {
        if (!gr.items.length || isGroupDone(gr)) return;
        picks.add(gr.items[0].path);
        rejects.delete(gr.items[0].path);
        gr.items.slice(1).forEach(it => { rejects.add(it.path); picks.delete(it.path); });
        nFilled++;
      });
      renderGroupMode();
      updateFooter();
      toast(nFilled ? `남은 미정 ${nFilled}개 그룹의 1위를 자동 선택했어요` : '이미 모든 그룹이 정리돼 있어요', 'good');
    };

    const faceZoom = $('#cullFaceZoom').checked;
    const grid = $('#cullGrid');
    grid.innerHTML = '';
    g.items.forEach((it, idx) => {
      grid.appendChild(makeCard(it, {
        isGroup: true,
        keyHint: idx < 9 ? (idx + 1) : null,
        faceZoom,
        listIdx: idx,
        onPickOnly: () => pickOneInGroup(g, it.path),
      }));
    });
  }

  function advanceToNextUndecided() {
    const nxt = findNextUndecidedGroup(curGroupIdx);
    if (nxt >= 0) {
      curGroupIdx = nxt;
      return true;
    }
    toast('모든 그룹 정리가 끝났어요! 오른쪽 아래에서 [_탈락 이동] 또는 [보정으로 넘기기]를 누르세요.', 'good');
    return false;
  }

  function rejectWholeGroup(g) {
    if (!g || !g.items.length) return;
    g.items.forEach(it => { rejects.add(it.path); picks.delete(it.path); });
    const movedNext = advanceToNextUndecided();
    renderGroupMode();
    updateFooter();
    if (movedNext) toast(`'${g.key}' ${g.items.length}장 전체 탈락 → 다음 미정 그룹`, 'good');
  }

  async function pickOneInGroup(g, winPath) {
    picks.add(winPath); rejects.delete(winPath);
    g.items.forEach(it => {
      if (it.path !== winPath) { rejects.add(it.path); picks.delete(it.path); }
    });
    api('cull_feedback', winPath, 'good').then(r => { if (r.ok) api('cull_status').then(renderProfilePill); });
    advanceToNextUndecided();
    renderGroupMode();
    updateFooter();
  }

  /* 갈래 2: 캐릭터 세트 전체에서 수준 이하 솎아내기 (상단은 조용한 필터 1줄, 일괄 정리는 우측 인스펙터에!) */
  function renderSetMode() {
    $('#cullGroupRail').classList.add('hidden');
    if ($('#cullBulkSec')) $('#cullBulkSec').classList.remove('hidden');
    if (gridObs) { gridObs.disconnect(); gridObs = null; }
    const items = data.items || [];
    const chars = data.chars || [];

    const filtered = items.filter(it => {
      if (setChar !== 'ALL' && it.char !== setChar) return false;
      if (setFilter === 'bad') return it.tier === 'bad' || rejects.has(it.path);
      if (setFilter === 'warn') return it.tier === 'warn';
      if (setFilter === 'good') return it.tier === 'good' && !rejects.has(it.path);
      return true;
    });
    lastFiltered = filtered;
    lastClickedIdx = -1;

    const nBad = items.filter(it => it.tier === 'bad').length;
    const nWarn = items.filter(it => it.tier === 'warn').length;
    const nGood = items.filter(it => it.tier === 'good').length;

    $('#cullSubLeft').innerHTML = `
      <div class="seg" id="setFiltSeg">
        <button class="${setFilter === 'all' ? 'active' : ''}" data-f="all">전체 (${items.length.toLocaleString()})</button>
        <button class="${setFilter === 'bad' ? 'active' : ''}" data-f="bad"><span class="sdot bad" style="margin-right:4px;vertical-align:middle;"></span>수준 이하 (${nBad.toLocaleString()})</button>
        <button class="${setFilter === 'warn' ? 'active' : ''}" data-f="warn"><span class="sdot warn" style="margin-right:4px;vertical-align:middle;"></span>애매함 (${nWarn.toLocaleString()})</button>
        <button class="${setFilter === 'good' ? 'active' : ''}" data-f="good"><span class="sdot good" style="margin-right:4px;vertical-align:middle;"></span>통과 (${nGood.toLocaleString()})</button>
      </div>
    `;
    $$('#setFiltSeg button').forEach(b => { b.onclick = () => { setFilter = b.dataset.f; renderSetMode(); }; });

    const charOpts = ['<option value="ALL">모든 캐릭터</option>']
      .concat(chars.map(c => `<option value="${c.char}" ${setChar === c.char ? 'selected' : ''}>${c.char} (${c.total}장)</option>`))
      .join('');
    $('#cullSubRight').innerHTML = `<select id="setCharSel">${charOpts}</select>`;
    $('#setCharSel').onchange = e => { setChar = e.target.value; renderSetMode(); };

    if (window.syncRangeFill) window.syncRangeFill($('#setCutRange'));
    updateBulkControls();

    const grid = $('#cullGrid');
    grid.innerHTML = '';
    renderedCount = 0;
    appendNextPage();
  }

  function appendNextPage() {
    const grid = $('#cullGrid');
    const faceZoom = $('#cullFaceZoom').checked;
    const oldSent = $('#cullMoreSentinel');
    if (oldSent) oldSent.remove();

    const end = Math.min(lastFiltered.length, renderedCount + PAGE_SIZE);
    const frag = document.createDocumentFragment();
    for (let i = renderedCount; i < end; i++) {
      frag.appendChild(makeCard(lastFiltered[i], { isGroup: false, faceZoom, listIdx: i }));
    }
    grid.appendChild(frag);
    renderedCount = end;

    if (renderedCount < lastFiltered.length) {
      const sent = document.createElement('div');
      sent.id = 'cullMoreSentinel';
      sent.style.cssText = 'grid-column:1 / -1;display:flex;justify-content:center;padding:14px;';
      sent.innerHTML = `<button class="btn btn-sm" id="btnCullMore">더 보기 (${renderedCount.toLocaleString()} / ${lastFiltered.length.toLocaleString()}장)</button>`;
      sent.querySelector('button').onclick = appendNextPage;
      grid.appendChild(sent);
      if (!gridObs) {
        gridObs = new IntersectionObserver(entries => {
          if (entries.some(e => e.isIntersecting)) appendNextPage();
        }, { root: $('#cullGridWrap'), rootMargin: '420px' });
      }
      gridObs.observe(sent);
    }
  }

  function syncCardVisual(card, path, tier, isGroup) {
    const isPicked = picks.has(path);
    const isRej = rejects.has(path);
    let cls = 'cull-card';
    if (isPicked) cls += ' picked';
    else if (isRej) cls += ' rejected';
    else if (!isGroup && tier === 'bad') cls += ' tier-bad';
    else if (!isGroup && tier === 'warn') cls += ' tier-warn';
    card.className = cls;

    const bGood = card.querySelector('[data-act="good"]');
    if (bGood) bGood.className = `btn ${isPicked ? 'btn-good' : ''} btn-sm`;
    const bPick = card.querySelector('[data-act="pick"]');
    if (bPick) {
      bPick.className = `btn ${isPicked ? 'btn-good' : 'btn-primary'} btn-sm`;
      bPick.textContent = isPicked ? '선택됨' : '이것만 선택';
    }
    const bBad = card.querySelector('[data-act="bad"]');
    if (bBad) bBad.className = `btn ${isRej ? 'btn-bad' : ''} btn-sm`;
  }

  function syncRenderedCardStates() {
    const isGroup = data && data.mode === 'group';
    $$('#cullGrid .cull-card').forEach(card => {
      syncCardVisual(card, card.dataset.path, card.dataset.tier, isGroup);
    });
  }

  function makeCard(it, { isGroup, keyHint = null, faceZoom = true, onPickOnly = null, listIdx = -1 }) {
    const isPicked = picks.has(it.path);
    const isRej = rejects.has(it.path);
    const card = document.createElement('div');
    card.dataset.path = it.path;
    card.dataset.tier = it.tier || '';
    let cls = 'cull-card';
    if (isPicked) cls += ' picked';
    else if (isRej) cls += ' rejected';
    else if (!isGroup && it.tier === 'bad') cls += ' tier-bad';
    else if (!isGroup && it.tier === 'warn') cls += ' tier-warn';
    card.className = cls;

    let badgeTxt = '', badgeCls = '';
    if (isGroup) {
      badgeTxt = `${it.rank}위` + (keyHint ? ` · ${keyHint}` : '');
      badgeCls = it.rank === 1 ? 'top1' : '';
    } else {
      badgeTxt = it.tier === 'bad' ? '수준 이하' : (it.tier === 'warn' ? '확인' : '통과');
      badgeCls = it.tier;
    }

    const imgUrl = faceZoom ? (it.face_url || it.thumb_url) : (it.thumb_url || it.face_url);
    const subParts = [];
    if (it.deform_used && it.deform_used !== 'auto' && BUCKET_SHORT[it.deform_used]) subParts.push(BUCKET_SHORT[it.deform_used]);
    subParts.push(`안목 ${it.taste}`, `눈 ${it.eye_score}`);
    if (it.deform && it.deform.maturity != null) subParts.push(`성숙 ${Math.round(it.deform.maturity)}`);
    if (it.consistency != null) subParts.push(`일관 ${it.consistency}`);
    if (it.aes_score != null) subParts.push(`미학 ${it.aes_score}`);
    const detailTip = subParts.join(' · ');
    const isRef = refs.has(it.path);

    // 카드에는 시선을 어지럽히는 태그 폭탄 대신 핵심 경고 1줄만 (정상이면 나이대만 조용히)
    const warnReason = (it.reasons || []).find(r => r.startsWith('⚠'));
    const cleanWarn = warnReason ? warnReason.replace(/^⚠\s*/, '') : '';
    const quietSub = (it.deform_used && it.deform_used !== 'auto' && BUCKET_SHORT[it.deform_used]) ? BUCKET_SHORT[it.deform_used] : '';

    card.title = detailTip;
    card.innerHTML = `
      <div class="cull-img-box ${faceZoom ? '' : 'full-mode'}">
        <img src="${imgUrl}" loading="lazy" alt="">
        <span class="cull-rank-badge ${badgeCls}">${badgeTxt}</span>
        <span class="cull-score-pill">${it.score}점</span>
        <div class="cull-hover-acts ${isRef ? 'pinned' : ''}">
          <button type="button" class="${isRef ? 'active' : ''}" data-act="ref" title="기준 얼굴로 고정하고 재비교">${SVG_STAR}</button>
          <button type="button" data-act="nai" title="NAI 찐빠보정으로 열기">${SVG_WAND}</button>
        </div>
      </div>
      <div class="cull-card-body">
        <div class="cull-fname" title="${it.name}">${it.name}</div>
        <div class="cull-note ${cleanWarn ? '' : 'muted'}" title="${detailTip}">${cleanWarn || quietSub || detailTip}</div>
        <div class="cull-card-acts">
          ${isGroup ? `<button class="btn ${isPicked ? 'btn-good' : 'btn-primary'} btn-sm" data-act="pick" title="이 1장만 합격하고 같은 그룹 나머지는 자동 탈락">${isPicked ? '선택됨' : '이것만 선택'}</button>`
                    : `<button class="btn ${isPicked ? 'btn-good' : ''} btn-sm" data-act="good" title="합격 (Shift+클릭: 범위 선택)">합격</button>`}
          <button class="btn ${isRej ? 'btn-bad' : ''} btn-sm" data-act="bad" title="탈락 (Shift+클릭: 범위 일괄 탈락)">탈락</button>
        </div>
      </div>
    `;

    card.querySelector('.cull-img-box').onclick = e => {
      if (e.target.closest('.cull-hover-acts')) return;
      openLightbox({ ...it, _fromCull: true, _isGroup: isGroup, _detail: detailTip });
    };
    const bPick = card.querySelector('[data-act="pick"]');
    if (bPick && onPickOnly) bPick.onclick = onPickOnly;
    const bGood = card.querySelector('[data-act="good"]');
    if (bGood) bGood.onclick = e => markItem(it.path, 'good', e.shiftKey ? listIdx : -1, listIdx);
    card.querySelector('[data-act="bad"]').onclick = e => markItem(it.path, 'bad', e.shiftKey ? listIdx : -1, listIdx);
    card.querySelector('[data-act="ref"]').onclick = e => {
      e.stopPropagation();
      const btn = e.currentTarget;
      const box = btn.closest('.cull-hover-acts');
      if (refs.has(it.path)) {
        refs.delete(it.path);
        btn.classList.remove('active');
        if (box) box.classList.remove('pinned');
        toast('기준 얼굴 고정 해제 ([다시 분석] 누르면 반영)');
      } else {
        refs.add(it.path);
        btn.classList.add('active');
        if (box) box.classList.add('pinned');
        toast('기준 얼굴로 고정했어요. 원할 때 [다시 분석]을 누르세요.', 'good');
      }
    };
    card.querySelector('[data-act="nai"]').onclick = e => { e.stopPropagation(); jumpToNai(it.path); };
    return card;
  }

  async function markItem(path, label, shiftToIdx = -1, clickedIdx = -1) {
    if (shiftToIdx >= 0 && lastClickedIdx >= 0 && lastFiltered.length) {
      const a = Math.min(lastClickedIdx, shiftToIdx);
      const b = Math.max(lastClickedIdx, shiftToIdx);
      for (let i = a; i <= b; i++) {
        const p = lastFiltered[i].path;
        if (label === 'good') { picks.add(p); rejects.delete(p); }
        else if (label === 'bad') { rejects.add(p); picks.delete(p); }
      }
      lastClickedIdx = shiftToIdx;
      syncRenderedCardStates();
      updateFooter();
      toast(`${b - a + 1}장을 한 번에 ${label === 'bad' ? '탈락' : '합격'} 처리했어요`, 'good');
      return;
    }
    if (clickedIdx >= 0) lastClickedIdx = clickedIdx;
    if (label === 'good') { picks.add(path); rejects.delete(path); }
    else if (label === 'bad') { rejects.add(path); picks.delete(path); }
    // 2,400장 DOM 전체 재생성 대신 해당 카드 상태만 0.1ms로 즉시 갱신!
    syncRenderedCardStates();
    updateFooter();
    const r = await api('cull_feedback', path, label);
    if (r.ok) api('cull_status').then(renderProfilePill);
  }

  function onKeyDown(e) {
    if (!data || data.mode !== 'group') return;
    const groups = data.groups || [];
    if (!groups.length) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); curGroupIdx = (curGroupIdx + 1) % groups.length; renderGroupMode(); return; }
    if (e.key === 'ArrowLeft') { e.preventDefault(); curGroupIdx = (curGroupIdx - 1 + groups.length) % groups.length; renderGroupMode(); return; }
    if (e.key.toLowerCase() === 'x' || e.key === 'Delete' || e.key === 'Backspace') {
      const g = groups[curGroupIdx];
      if (g) { e.preventDefault(); rejectWholeGroup(g); }
      return;
    }
    if (e.key >= '1' && e.key <= '9') {
      const idx = parseInt(e.key, 10) - 1;
      const g = groups[curGroupIdx];
      if (g && g.items[idx]) { e.preventDefault(); pickOneInGroup(g, g.items[idx].path); }
    }
  }

  function pickFromLightbox(path) {
    if (data && data.mode === 'group') {
      const g = (data.groups || []).find(gr => gr.items.some(it => it.path === path));
      if (g) { pickOneInGroup(g, path); return; }
    }
    markItem(path, 'good');
  }

  const EMPTY_HTML = `
    <div class="empty-drop-inner">
      <svg class="empty-svg" width="52" height="52" viewBox="0 0 56 56" fill="none"><path d="M6 16a4 4 0 0 1 4-4h11l4 5h21a4 4 0 0 1 4 4v21a4 4 0 0 1-4 4H10a4 4 0 0 1-4-4z" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/><path d="M28 24v14M21 31h14" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>
      <h2>날것 이미지 폴더를 끌어다 놓으세요</h2>
      <p>색감을 빼고 얼굴·눈·데포르메만 평가해 베스트 컷을 고르거나 수준 이하를 솎아냅니다.</p>
      <div class="acts">
        <button class="btn btn-primary" onclick="document.getElementById('btnAddFolder').click()">폴더 선택…</button>
        <button class="btn" onclick="document.getElementById('btnAddFiles').click()">파일 선택…</button>
      </div>
    </div>
  `;

  function renderRawPreview() {
    if (data) return; // 분석 결과가 이미 있으면 그 화면 유지
    if (gridObs) { gridObs.disconnect(); gridObs = null; }
    if ($('#cullBulkSec')) $('#cullBulkSec').classList.add('hidden');
    const files = APP.files || [];
    if (!files.length) {
      $('#cullGroupRail').classList.add('hidden');
      $('#cullSubbar').classList.add('hidden');
      $('#cullGrid').classList.add('hidden');
      $('#cullGrid').innerHTML = '';
      $('#cullEmpty').innerHTML = EMPTY_HTML;
      $('#cullEmpty').classList.remove('hidden');
      updateFooter();
      return;
    }

    // 파일 끌어다 놓으면 즉시 중앙에 사진 그리드 표시! (빈 드롭존 유지 버그 해결)
    $('#cullEmpty').classList.add('hidden');
    $('#cullGroupRail').classList.add('hidden');
    $('#cullSubbar').classList.remove('hidden');
    $('#cullGrid').classList.remove('hidden');
    $('#cullSubLeft').innerHTML = `<strong>불러온 이미지 ${files.length.toLocaleString()}장</strong><span class="muted">분석 전 미리보기 · 바로 클릭해 크게 보거나 [내 안목으로 분석]을 누르세요</span>`;
    $('#cullSubRight').innerHTML = `<button class="btn btn-primary btn-sm" id="btnQuickAnalyze">내 안목으로 분석</button>`;
    $('#btnQuickAnalyze').onclick = runAnalyze;

    lastFiltered = files.map(f => ({
      path: f.path,
      name: f.name,
      thumb_url: f.thumb,
      raw_url: f.raw,
      face_url: f.thumb,
      score: null,
      tier: null,
      reasons: [],
    }));
    lastClickedIdx = -1;
    const grid = $('#cullGrid');
    grid.innerHTML = '';
    renderedCount = 0;
    appendRawPage();
    updateFooter();
  }

  function appendRawPage() {
    const grid = $('#cullGrid');
    const oldSent = $('#cullMoreSentinel');
    if (oldSent) oldSent.remove();
    const end = Math.min(lastFiltered.length, renderedCount + PAGE_SIZE);
    const frag = document.createDocumentFragment();
    for (let i = renderedCount; i < end; i++) {
      const it = lastFiltered[i];
      const isPicked = picks.has(it.path);
      const isRej = rejects.has(it.path);
      const card = document.createElement('div');
      card.dataset.path = it.path;
      card.dataset.tier = '';
      card.className = 'cull-card' + (isPicked ? ' picked' : (isRej ? ' rejected' : ''));
      card.innerHTML = `
        <div class="cull-img-box full-mode">
          <img src="${it.thumb_url}" loading="lazy" alt="">
          <div class="cull-hover-acts">
            <button type="button" data-act="nai" data-tip="이 이미지를 찐빠보정으로 열기">${SVG_WAND}</button>
          </div>
        </div>
        <div class="cull-card-body">
          <div class="cull-fname" title="${it.name}">${it.name}</div>
          <div class="cull-card-acts">
            <button class="btn ${isPicked ? 'btn-good' : ''} btn-sm" data-act="good" data-tip="합격 (Shift+클릭: 범위 선택)">합격</button>
            <button class="btn ${isRej ? 'btn-bad' : ''} btn-sm" data-act="bad" data-tip="탈락 (Shift+클릭: 범위 선택)">탈락</button>
          </div>
        </div>
      `;
      card.querySelector('.cull-img-box').onclick = e => {
        if (e.target.closest('.cull-hover-acts')) return;
        openLightbox({ ...it, _fromCull: true, _isGroup: false });
      };
      card.querySelector('[data-act="good"]').onclick = e => markItem(it.path, 'good', e.shiftKey ? i : -1, i);
      card.querySelector('[data-act="bad"]').onclick = e => markItem(it.path, 'bad', e.shiftKey ? i : -1, i);
      card.querySelector('[data-act="nai"]').onclick = e => { e.stopPropagation(); jumpToNai(it.path); };
      frag.appendChild(card);
    }
    grid.appendChild(frag);
    renderedCount = end;

    if (renderedCount < lastFiltered.length) {
      const sent = document.createElement('div');
      sent.id = 'cullMoreSentinel';
      sent.style.cssText = 'grid-column:1 / -1;display:flex;justify-content:center;padding:14px;';
      sent.innerHTML = `<button class="btn btn-sm">더 보기 (${renderedCount.toLocaleString()} / ${lastFiltered.length.toLocaleString()}장)</button>`;
      sent.querySelector('button').onclick = appendRawPage;
      grid.appendChild(sent);
      if (!gridObs) {
        gridObs = new IntersectionObserver(entries => {
          if (entries.some(e => e.isIntersecting)) appendRawPage();
        }, { root: $('#cullGridWrap'), rootMargin: '420px' });
      }
      gridObs.observe(sent);
    }
  }

  function onFilesUpdated() {
    refreshCharBar();
    if (!APP.files || !APP.files.length) {
      data = null;
      renderRawPreview();
    } else if (!data) {
      renderRawPreview();
    }
  }

  return { init, onEnter: onFilesUpdated, onFilesChanged: onFilesUpdated, markItem, pickFromLightbox, onKeyDown };
})();
