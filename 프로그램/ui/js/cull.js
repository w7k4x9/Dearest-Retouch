/* ① 셀렉 — NAI 오토세이버 보관함 스타일 셀렉 + 내 안목 AI 분석
 * - 4단계 물리키 셀렉 (한글 입력에서도 동작): Q 채택 · W B컷 · E 탈락 · R 미분류
 * - 2가지 보기: 그림 그리드 | 셀렉 현황 보드 (캐릭터별 배경 × 표정 진행표)
 * - 풀스크린 비교(C): 나란히 1:1 대결 (바꾸기 S · 이걸로 확정 · 1:1 동기화 확대 Z) | 한눈에 그리드 (M)
 * - 폴더로 나눠 저장(_셀렉/채택·B컷·탈락/캐릭터/) · _B컷/_탈락 이동 · 보정 탭 연동 */
window.CULL = (() => {
  let mode = 'group';         // AI 분석 방식: 'group' | 'set'
  let viewMode = 'grid';      // 보기: 'grid' | 'board'
  let stateFilter = 'all';    // 'all' | 'pick' | 'hold' | 'reject' | 'none'
  let sortBy = 'group';       // 'group' | 'score' | 'name'
  let searchQ = '';
  let data = null;            // AI 분석 결과
  let curGroupIdx = 0;
  let hideDoneGroups = false;
  let setChar = 'ALL';
  let picks = new Set();      // 채택 (A컷)
  let bcuts = new Set();      // B컷 (보류/예비)
  let rejects = new Set();    // 탈락
  let refs = new Set();       // ⭐ 기준 얼굴 고정 경로
  let charDeforms = {};
  let cutoffScore = 55;
  let lastFiltered = [];      // 현재 그리드 표시 항목
  let lastClickedIdx = -1;
  let focusedIdx = -1;        // 그리드 키보드 포커스 인덱스
  let renderedCount = 0;
  let gridObs = null;
  let boardOrder = [];        // 셀렉 현황 보드의 칸 순서 [{key, ids}]
  let entryMap = new Map();   // path -> entry
  let cxMode = 'copy';        // 폴더로 나눠 저장 모드 ('copy' | 'move')
  const PAGE_SIZE = 120;

  const BUCKET_SHORT = {
    auto: '자동', m_mid: '남·중년', m_young: '남·청년', m_teen: '남·청소년', m_boy: '남·소년',
    f_mid: '여·중년', f_young: '여·청년', f_teen: '여·청소년', f_girl: '여·소녀',
  };
  const LABELS = { pick: '채택', hold: 'B컷', reject: '탈락' };
  const CULL_CHOICES = [
    ['pick', '채택', 'Q'],
    ['hold', 'B컷', 'W'],
    ['reject', '탈락', 'E'],
    ['none', '미분류', 'R'],
  ];
  const nameCollator = new Intl.Collator('ko', { numeric: true, sensitivity: 'base' });

  // 풀스크린 비교 화면 상태 (오토세이버 보관함 구조)
  const cmp = {
    open: false,
    mode: 'pair',       // 'pair' (나란히 1:1) | 'grid' (한눈에)
    filter: 'all',      // 'all' | 'keep' | 'pick'
    ids: [],
    group: null,
    sequence: null,     // [{key, ids}]
    focus: 0,
    actual: false,
    low: new Set(),     // AI 점수 하위 30% 미분류
    skipped: new Set(), // 가려 둔 하위 점수
    lane: { side: 'a', a: 0, b: 0, aId: null, bId: null, left: 'none', right: 'pick' },
  };
  try {
    const savedMode = localStorage.getItem('retouch_cull_cmp_mode');
    if (savedMode === 'pair' || savedMode === 'grid') cmp.mode = savedMode;
  } catch (_) {}

  const CMP_HINTS = {
    pair: 'Q 채택 · W B컷 · E 탈락 · R 미분류 · S 기준 바꾸기 · ←/→ 넘기기 · Tab 좌/우 · Z/더블클릭 1:1 확대 · M 한눈에 · [/] 이전·다음 칸 · Space 크게 보기 · Esc 닫기',
    grid: 'Q 채택 · W B컷 · E 탈락 · R 미분류 · 방향키 이동 · 더블클릭 크게 보기 · M 나란히 · [/] 이전·다음 칸 · Esc 닫기',
  };

  /* ---- 상태 변환 헬퍼 (내부 picks/bcuts/rejects <-> 오토세이버 라벨 'pick'|'hold'|'reject'|null) ---- */
  function getState(path) {
    if (picks.has(path)) return 'good';
    if (bcuts.has(path)) return 'bcut';
    if (rejects.has(path)) return 'bad';
    return null;
  }
  function getLabel(path) {
    if (picks.has(path)) return 'pick';
    if (bcuts.has(path)) return 'hold';
    if (rejects.has(path)) return 'reject';
    return null;
  }
  function setPathLabel(path, label) {
    // label: 'pick'|'good' | 'hold'|'bcut' | 'reject'|'bad' | null|'none'
    picks.delete(path);
    bcuts.delete(path);
    rejects.delete(path);
    if (label === 'pick' || label === 'good') picks.add(path);
    else if (label === 'hold' || label === 'bcut') bcuts.add(path);
    else if (label === 'reject' || label === 'bad') rejects.add(path);
  }
  function cullPillHtml(path) {
    const lb = getLabel(path);
    return lb ? `<span class="cull-pill" data-label="${lb}">${LABELS[lb]}</span>` : '';
  }

  /* ---- 파일명에서 그룹 키 / 캐릭터 / 배경 / 표정 자동 추출 (오토세이버 방식) ---- */
  function stripExt(name) {
    return String(name || '').replace(/\.[^.]+$/, '');
  }
  function stripCounter(name) {
    let s = stripExt(name).trim();
    // 끝의 (12), [2], _2, -2 같은 연번 반복 제거
    for (let i = 0; i < 3; i++) {
      const next = s
        .replace(/\s*\(\d+\)\s*$/, '')
        .replace(/\s*\[\d+\]\s*$/, '')
        .replace(/[_\s-]+\d{1,3}$/, '')
        .trim();
      if (!next || next === s) break;
      s = next;
    }
    return s || stripExt(name);
  }
  function counterOf(name) {
    const base = stripExt(name);
    const key = stripCounter(name);
    return base.slice(key.length).trim() || base;
  }
  function axesOf(entry) {
    const key = entry.group_key || stripCounter(entry.name);
    let charName = entry.char || '';
    let rest = key;
    if (charName && key.startsWith(charName)) {
      rest = key.slice(charName.length).replace(/^[\s_-]+/, '');
    } else if (!charName) {
      const m0 = key.match(/^([^\s_-]+)[\s_-]+(.+)$/);
      if (m0) {
        charName = m0[1];
        rest = m0[2];
      } else {
        // 폴더명을 캐릭터명으로 폴백
        const parts = String(entry.path || '').split(/[\\/]/);
        charName = parts.length >= 2 ? parts[parts.length - 2] : '기타';
        rest = key;
      }
    }
    rest = rest.replace(/^[\s_-]+|[\s_-]+$/g, '');
    const m = rest.match(/^(.+?)[_\s-]+(.+)$/);
    if (m) return { char: charName || '기타', bg: m[1].trim(), emo: m[2].trim() };
    return { char: charName || '기타', bg: '', emo: rest || key };
  }

  /* ---- 통합 엔트리 풀 (분석 전엔 APP.files, 분석 후엔 점수/얼굴 크롭 결합!) ---- */
  function rebuildEntryPool() {
    entryMap.clear();
    const analyzed = new Map();
    if (data) {
      if (data.mode === 'group') {
        (data.groups || []).forEach(g => {
          (g.items || []).forEach(it => {
            analyzed.set(it.path, { ...it, group_key: g.key || stripCounter(it.name) });
          });
        });
      } else {
        (data.items || []).forEach(it => {
          analyzed.set(it.path, { ...it, group_key: stripCounter(it.name) });
        });
      }
    }
    const list = [];
    const seen = new Set();
    if (data) {
      analyzed.forEach(it => {
        seen.add(it.path);
        entryMap.set(it.path, it);
        list.push(it);
      });
    } else {
      (APP.files || []).forEach(f => {
        if (seen.has(f.path)) return;
        seen.add(f.path);
        const it = {
          path: f.path,
          name: f.name,
          group_key: stripCounter(f.name),
          thumb_url: f.thumb,
          raw_url: f.raw,
          face_url: f.thumb,
          score: null,
          tier: null,
          reasons: [],
        };
        entryMap.set(it.path, it);
        list.push(it);
      });
    }
    return list;
  }

  function allEntries() {
    if (!entryMap.size && ((APP.files || []).length || data)) rebuildEntryPool();
    return [...entryMap.values()];
  }

  function sameNameGroups(pool) {
    const map = new Map();
    pool.forEach(e => {
      const k = e.group_key || stripCounter(e.name);
      if (!map.has(k)) map.set(k, []);
      map.get(k).push(e);
    });
    const out = [];
    map.forEach((items, key) => {
      items.sort((a, b) => {
        if (a.score != null && b.score != null && a.score !== b.score) return b.score - a.score;
        return nameCollator.compare(a.name, b.name);
      });
      out.push({ key, ids: items.map(x => x.path), items });
    });
    out.sort((a, b) => nameCollator.compare(a.key, b.key));
    return out;
  }

  function parseSearchQuery(q) {
    const terms = [];
    const re = /(-?)"([^"]+)"|(-?)(\S+)/g;
    let m;
    while ((m = re.exec(String(q || '').toLowerCase()))) {
      const neg = Boolean(m[1] || m[3]);
      const word = (m[2] || m[4] || '').trim();
      if (word && !(word === '-' && !m[2])) terms.push({ neg, word });
    }
    return terms;
  }

  function matchesSearch(it, terms) {
    if (!terms.length) return true;
    const hay = `${it.name || ''} ${it.group_key || ''} ${it.char || ''} ${(it.reasons || []).join(' ')}`.toLowerCase();
    return terms.every(t => (t.neg ? !hay.includes(t.word) : hay.includes(t.word)));
  }

  function matchesStateFilter(path, flt = stateFilter) {
    if (flt === 'all') return true;
    const lb = getLabel(path);
    if (flt === 'none') return !lb;
    return lb === flt;
  }

  function init(st) {
    charDeforms = Object.assign({}, st.char_deforms || {});
    renderProfilePill(st.cull);

    $$('#cullModeSeg button').forEach(b => {
      b.onclick = () => {
        mode = b.dataset.mode;
        $$('#cullModeSeg button').forEach(x => x.classList.toggle('active', x === b));
        if (data && data.mode !== mode) {
          toast(mode === 'group' ? '후보 비교 모드 — [다시 분석]을 누르면 전환돼요' : '세트 솎아내기 모드 — [다시 분석]을 누르면 전환돼요');
        }
      };
    });

    // 보기 전환: 그림 | 셀렉 현황
    $$('#cullViewSeg button').forEach(b => {
      b.onclick = () => {
        viewMode = b.dataset.view;
        $$('#cullViewSeg button').forEach(x => x.classList.toggle('active', x === b));
        renderCurrent();
      };
    });

    // 상태 필터: 전체 | 채택 | B컷 | 탈락 | 미분류
    $$('#cullStateSeg button').forEach(b => {
      b.onclick = () => {
        stateFilter = b.dataset.st;
        $$('#cullStateSeg button').forEach(x => x.classList.toggle('active', x === b));
        renderCurrent();
      };
    });

    if ($('#cullSearch')) {
      $('#cullSearch').oninput = e => {
        searchQ = e.target.value;
        renderCurrent();
      };
    }
    if ($('#cullSort')) {
      $('#cullSort').onchange = e => {
        sortBy = e.target.value;
        renderCurrent();
      };
    }
    if ($('#btnOpenCompare')) {
      $('#btnOpenCompare').onclick = () => openCompareForCurrent();
    }

    // 이전 세션 A컷/B컷/탈락 자동 복구
    api('cull_load_session').then(s => {
      if (!s) return;
      (s.picks || []).forEach(p => picks.add(p));
      (s.bcuts || []).forEach(p => { if (!picks.has(p)) bcuts.add(p); });
      (s.rejects || []).forEach(p => { if (!picks.has(p) && !bcuts.has(p)) rejects.add(p); });
      if (APP.files && APP.files.length) renderCurrent();
    }).catch(() => {});

    $('#cullFaceZoom').onchange = () => renderCurrent();
    $('#cullDeform').onchange = () => {
      if (data) toast('데포르메 기준 변경됨 — [다시 분석]을 누르면 반영돼요');
    };
    if ($('#cullIncludeBcut')) $('#cullIncludeBcut').onchange = () => updateFooter();

    $('#btnCullRun').onclick = async () => {
      if (data) {
        const ok = await ask('다시 분석', '지금 설정으로 다시 채점할까요?\n(이미 지정해 둔 채택·B컷·탈락은 그대로 유지됩니다)', { okText: '다시 분석' });
        if (!ok) return;
      }
      runAnalyze();
    };
    $('#btnCullStop').onclick = () => api('cull_cancel');

    // 일괄 정리 도구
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
        const targets = lastFiltered.filter(it => it.score != null && it.score < cutoffScore && !picks.has(it.path) && !bcuts.has(it.path));
        if (!targets.length) { toast(`${cutoffScore}점 미만 미분류 항목이 없어요`); return; }
        const before = targets.map(it => [it.path, getLabel(it.path)]);
        targets.forEach(it => setPathLabel(it.path, 'reject'));
        syncAfterStateChange();
        toast(`${cutoffScore}점 미만 ${targets.length.toLocaleString()}장을 탈락 처리했어요`, 'good', {
          label: '되돌리기',
          run: () => { before.forEach(([p, lb]) => setPathLabel(p, lb)); syncAfterStateChange(); },
        });
      };
    }
    if ($('#btnBulkReject')) {
      $('#btnBulkReject').onclick = () => {
        if (!lastFiltered.length) return;
        const before = lastFiltered.map(it => [it.path, getLabel(it.path)]);
        lastFiltered.forEach(it => setPathLabel(it.path, 'reject'));
        syncAfterStateChange();
        toast(`현재 목록 ${lastFiltered.length.toLocaleString()}장을 탈락 처리했어요`, 'good', {
          label: '되돌리기',
          run: () => { before.forEach(([p, lb]) => setPathLabel(p, lb)); syncAfterStateChange(); },
        });
      };
    }
    if ($('#btnBulkApprove')) {
      $('#btnBulkApprove').onclick = () => {
        if (!lastFiltered.length) return;
        const before = lastFiltered.map(it => [it.path, getLabel(it.path)]);
        lastFiltered.forEach(it => setPathLabel(it.path, 'pick'));
        syncAfterStateChange();
        toast(`현재 목록 ${lastFiltered.length.toLocaleString()}장을 채택했어요`, 'good', {
          label: '되돌리기',
          run: () => { before.forEach(([p, lb]) => setPathLabel(p, lb)); syncAfterStateChange(); },
        });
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
      const incB = $('#cullIncludeBcut') ? $('#cullIncludeBcut').checked : false;
      const kept = incB ? [...picks, ...bcuts] : [...picks];
      const excl = incB ? [...rejects] : [...rejects, ...bcuts];
      if (!kept.length && !excl.length) return;
      const r = await api('cull_pass_to_retouch', kept, excl);
      APP.sources = r.sources;
      const keptSet = new Set(kept);
      APP.excluded = new Set(await api('set_excluded', [...APP.excluded, ...excl].filter(p => !keptSet.has(p))));
      await refreshFiles();
      const label = incB && bcuts.size ? `채택+B컷 ${kept.length}장` : `채택 ${kept.length}장`;
      toast(`${label}을 보정 탭으로 넘겼어요 (제외 ${excl.length}장)`, 'good');
      switchTab('retouch');
    };

    if ($('#btnCullMoveBcut')) $('#btnCullMoveBcut').onclick = () => moveLabeledFiles([...bcuts], '_B컷', 'B컷');
    $('#btnCullMoveBad').onclick = () => moveLabeledFiles([...rejects], '_탈락', '탈락');
    if ($('#btnCullExportFolders')) $('#btnCullExportFolders').onclick = openExportFoldersModal;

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

    bindExportFoldersModal();
    bindCompare();
  }

  /* ---- 폴더로 나눠 저장 모달 (오토세이버 보관함) ---- */
  function openExportFoldersModal() {
    if ($('#cxPickCnt')) $('#cxPickCnt').textContent = `(${picks.size.toLocaleString()}장)`;
    if ($('#cxHoldCnt')) $('#cxHoldCnt').textContent = `(${bcuts.size.toLocaleString()}장)`;
    if ($('#cxRejCnt')) $('#cxRejCnt').textContent = `(${rejects.size.toLocaleString()}장)`;
    $('#cullExportScrim').classList.add('show');
  }
  function bindExportFoldersModal() {
    const close = () => $('#cullExportScrim').classList.remove('show');
    if ($('#btnCxClose')) $('#btnCxClose').onclick = close;
    if ($('#btnCxCancel')) $('#btnCxCancel').onclick = close;
    if ($('#cullExportScrim')) $('#cullExportScrim').onclick = e => { if (e.target === $('#cullExportScrim')) close(); };
    $$('#cxModeSeg button').forEach(b => {
      b.onclick = () => {
        cxMode = b.dataset.m;
        $$('#cxModeSeg button').forEach(x => x.classList.toggle('active', x === b));
      };
    });
    if ($('#btnCxRun')) {
      $('#btnCxRun').onclick = async () => {
        const opts = {
          include_pick: $('#cxPick').checked,
          include_hold: $('#cxHold').checked,
          include_reject: $('#cxRej').checked,
          by_char: $('#cxByChar').checked,
          mode: cxMode,
        };
        close();
        const r = await api('cull_export_folders', [...picks], [...bcuts], [...rejects], opts);
        if (!r || !r.ok) { toast((r && r.why) || '폴더 저장 실패', 'bad'); return; }
        if (r.moved && r.sources) {
          APP.sources = r.sources;
          $('#btnCullUndoMove').classList.toggle('hidden', !r.can_undo);
          const movedSet = new Set(r.moved_paths || []);
          movedSet.forEach(p => { picks.delete(p); bcuts.delete(p); rejects.delete(p); refs.delete(p); });
          pruneRemovedPaths(movedSet);
          await refreshFiles();
        }
        const verb = r.moved ? '이동' : '복사';
        const skipTxt = r.skipped ? ` · 중복 ${r.skipped}장 건너뜀` : '';
        toast(`_셀렉 폴더로 ${r.saved.toLocaleString()}장 ${verb} 완료!${skipTxt}`, 'good', {
          label: '폴더 열기',
          run: () => api('open_folder', r.dir),
        });
      };
    }
  }

  function pruneRemovedPaths(movedSet) {
    if (!movedSet || !movedSet.size) return;
    if (data) {
      if (data.mode === 'group') {
        data.groups.forEach(g => { g.items = g.items.filter(it => !movedSet.has(it.path)); g.count = g.items.length; });
        data.groups = data.groups.filter(g => g.count > 0);
        const nextTodo = findNextUndecidedGroup(-1);
        curGroupIdx = nextTodo >= 0 ? nextTodo : Math.min(curGroupIdx, Math.max(0, data.groups.length - 1));
      } else {
        data.items = data.items.filter(it => !movedSet.has(it.path));
      }
    }
    rebuildEntryPool();
    renderCurrent();
  }

  async function moveLabeledFiles(paths, folderName, labelKor) {
    if (!paths.length) { toast(`${labelKor} 표시된 파일이 없어요`); return; }
    const ok = await ask(
      `${labelKor} 파일 이동`,
      `${labelKor} 표시된 ${paths.length}장을 각 폴더의 '${folderName}' 폴더로 옮길까요?\n(되돌리기로 언제든 원복할 수 있어요)`,
      { okText: `${paths.length}장 이동` }
    );
    if (!ok) return;
    const r = await api('cull_move_rejected', paths, folderName);
    if (!r || !r.ok) { toast((r && r.why) || '이동 실패', 'bad'); return; }
    APP.sources = r.sources;
    $('#btnCullUndoMove').classList.toggle('hidden', !r.can_undo);
    const movedSet = new Set(r.moved_paths || paths);
    movedSet.forEach(p => { rejects.delete(p); picks.delete(p); bcuts.delete(p); refs.delete(p); });
    pruneRemovedPaths(movedSet);
    await refreshFiles();
    toast(`${r.moved}장을 ${folderName} 폴더로 옮겼어요`, 'good');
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
    el.innerHTML = `<span class="dot"></span><span>안목 <strong>${st.profile.count.toLocaleString()}</strong>장 · 채택 ${fb.good} / 탈락 ${fb.bad}</span>`;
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
    const nUnder = lastFiltered.filter(it => it.score != null && it.score < cutoffScore && !picks.has(it.path) && !bcuts.has(it.path)).length;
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
    $('#cullBoard').classList.add('hidden');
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
    if (res.error) { toast('분석 오류: ' + res.error, 'bad'); return; }

    const prevPicks = new Set(picks);
    const prevBcuts = new Set(bcuts);
    const prevRejects = new Set(rejects);
    const validPaths = new Set();
    if (res.mode === 'group') {
      (res.groups || []).forEach(g => (g.items || []).forEach(it => validPaths.add(it.path)));
    } else {
      (res.items || []).forEach(it => validPaths.add(it.path));
    }

    data = res;
    rebuildEntryPool();
    picks.clear(); bcuts.clear(); rejects.clear();
    prevPicks.forEach(p => { if (validPaths.has(p)) picks.add(p); });
    prevBcuts.forEach(p => { if (validPaths.has(p) && !picks.has(p)) bcuts.add(p); });
    prevRejects.forEach(p => { if (validPaths.has(p) && !picks.has(p) && !bcuts.has(p)) rejects.add(p); });

    curGroupIdx = 0;
    setChar = 'ALL';
    sortBy = 'score';
    if ($('#cullSort')) $('#cullSort').value = 'score';

    let restored = 0;
    if (res.mode === 'group') {
      res.groups.forEach(g => {
        (g.items || []).forEach(it => {
          if (picks.has(it.path) || bcuts.has(it.path) || rejects.has(it.path)) {
            if (picks.has(it.path) || bcuts.has(it.path)) restored++;
            return;
          }
          if (it.user_label === 'good') { picks.add(it.path); restored++; }
          else if (it.user_label === 'bad') { rejects.add(it.path); }
        });
      });
      const firstTodo = findNextUndecidedGroup(-1);
      if (firstTodo >= 0) curGroupIdx = firstTodo;
    } else {
      (res.items || []).forEach(it => {
        if (picks.has(it.path) || bcuts.has(it.path) || rejects.has(it.path)) return;
        if (it.user_label === 'bad' || (!it.user_label && it.tier === 'bad')) rejects.add(it.path);
        else if (it.user_label === 'good' || (!it.user_label && it.tier === 'good')) picks.add(it.path);
      });
    }
    if (res.feedback) api('cull_status').then(renderProfilePill);
    saveSessionSoon();
    renderCurrent();
    toast(restored > 0 ? `${res.total}장 분석 완료 · 이전 채택·B컷 ${restored}장 자동 복구` : `${res.total}장 얼굴 분석 완료!`, 'good');
  };

  function getBadItems() {
    const pool = allEntries();
    return pool.filter(it => rejects.has(it.path) || (it.tier === 'bad' && !picks.has(it.path) && !bcuts.has(it.path)));
  }

  let _sessT = null;
  function saveSessionSoon() {
    clearTimeout(_sessT);
    _sessT = setTimeout(() => {
      api('cull_save_session', [...picks], [...rejects], [...bcuts]).catch(() => {});
    }, 300);
  }

  function updateStateFilterCounts() {
    const pool = allEntries();
    let nP = 0, nH = 0, nR = 0;
    pool.forEach(it => {
      const lb = getLabel(it.path);
      if (lb === 'pick') nP++;
      else if (lb === 'hold') nH++;
      else if (lb === 'reject') nR++;
    });
    const nN = pool.length - nP - nH - nR;
    const map = {
      all: `전체 (${pool.length})`,
      pick: `채택 (${nP})`,
      hold: `B컷 (${nH})`,
      reject: `탈락 (${nR})`,
      none: `미분류 (${nN})`,
    };
    $$('#cullStateSeg button').forEach(b => {
      if (map[b.dataset.st]) b.textContent = map[b.dataset.st];
    });
  }

  function updateFooter() {
    saveSessionSoon();
    updateStateFilterCounts();
    const nP = picks.size, nB = bcuts.size, nR = rejects.size;
    const hasFiles = allEntries().length > 0;
    $('#cullSummary').innerHTML = (data || nP || nB || nR)
      ? `<span>채택 <strong style="color:var(--good-tx)">${nP.toLocaleString()}</strong> · B컷 <strong style="color:var(--warn-tx)">${nB.toLocaleString()}</strong> · 탈락 <strong style="color:var(--bad-tx)">${nR.toLocaleString()}</strong></span>`
      : (hasFiles ? `<span>${allEntries().length.toLocaleString()}장 준비됨 · 바로 셀렉하거나 AI 분석 가능</span>` : '<span>폴더를 넣고 시작하세요</span>');

    if ($('#cullIncludeBcutRow')) $('#cullIncludeBcutRow').classList.toggle('hidden', nB === 0);
    const incB = $('#cullIncludeBcut') ? $('#cullIncludeBcut').checked : false;
    const passN = incB ? (nP + nB) : nP;

    const hasData = !!data;
    const nBadItems = getBadItems().length;
    const canUndo = !$('#btnCullUndoMove').classList.contains('hidden');
    const showPost = nP > 0 || nB > 0 || nR > 0 || nBadItems > 0 || canUndo;
    if ($('#cullPostBtns')) $('#cullPostBtns').classList.toggle('hidden', !showPost);
    if ($('#btnCullExportFolders')) $('#btnCullExportFolders').classList.toggle('hidden', (nP + nB + nR) === 0);
    if ($('#btnCullMoveBcut')) {
      $('#btnCullMoveBcut').classList.toggle('hidden', nB === 0);
      $('#btnCullMoveBcut').disabled = (nB === 0);
      $('#btnCullMoveBcut').textContent = `_B컷 (${nB})`;
    }
    $('#btnCullMoveBad').disabled = (nR === 0);
    $('#btnCullMoveBad').textContent = nR ? `_탈락 (${nR})` : '_탈락';
    $('#btnCullExportTxt').disabled = nBadItems === 0;

    $('#btnCullToRetouch').classList.toggle('hidden', !hasData && nP === 0 && nB === 0);
    $('#btnCullToRetouch').disabled = (passN === 0 && nR === 0);
    $('#btnCullToRetouch').textContent = incB && nB > 0
      ? `채택+B컷 ${passN.toLocaleString()}장 보정으로 →`
      : (nP > 0 ? `채택 ${nP.toLocaleString()}장 보정으로 →` : '채택본 보정으로 넘기기 →');

    $('#btnCullRun').textContent = hasData ? '다시 분석' : '내 안목으로 분석';
    $('#btnCullRun').classList.toggle('btn-primary', !hasData);
  }

  /* ---- 메인 렌더 분기: 그림(그리드) vs 셀렉 현황(보드) ---- */
  function renderCurrent() {
    const pool = rebuildEntryPool();
    if (!pool.length) {
      $('#cullSubbar').classList.add('hidden');
      $('#cullGroupBar').classList.add('hidden');
      $('#cullGroupRail').classList.add('hidden');
      $('#cullGrid').classList.add('hidden');
      $('#cullBoard').classList.add('hidden');
      if ($('#cullBulkSec')) $('#cullBulkSec').classList.add('hidden');
      $('#cullEmpty').innerHTML = EMPTY_HTML;
      $('#cullEmpty').classList.remove('hidden');
      updateFooter();
      return;
    }

    $('#cullEmpty').classList.add('hidden');
    $('#cullSubbar').classList.remove('hidden');
    if ($('#cullBulkSec')) $('#cullBulkSec').classList.remove('hidden');

    if (viewMode === 'board') {
      $('#cullGroupBar').classList.add('hidden');
      $('#cullGroupRail').classList.add('hidden');
      $('#cullGrid').classList.add('hidden');
      $('#cullBoard').classList.remove('hidden');
      if ($('#cullSort')) $('#cullSort').style.visibility = 'hidden';
      renderBoard(pool);
      updateFooter();
      return;
    }

    $('#cullBoard').classList.add('hidden');
    $('#cullGrid').classList.remove('hidden');
    if ($('#cullSort')) $('#cullSort').style.visibility = '';

    if (data && data.mode === 'group') renderGroupMode();
    else renderGridMode(pool);
    updateFooter();
  }

  /* ---- 셀렉 현황 보드 (오토세이버 보관함: 캐릭터 × 배경 × 표정 진행표) ---- */
  function renderBoard(pool) {
    const board = $('#cullBoard');
    const prevScroll = $('#cullGridWrap') ? $('#cullGridWrap').scrollTop : 0;
    board.innerHTML = '';

    const terms = parseSearchQuery(searchQ);
    const matchedPool = pool.filter(e => matchesSearch(e, terms));
    const chars = new Map();

    matchedPool.forEach(e => {
      const ax = axesOf(e);
      if (!chars.has(ax.char)) chars.set(ax.char, { bgs: [], emos: [], cells: new Map() });
      const c = chars.get(ax.char);
      if (!c.bgs.includes(ax.bg)) c.bgs.push(ax.bg);
      if (!c.emos.includes(ax.emo)) c.emos.push(ax.emo);
      const ck = `${ax.bg}\u0000${ax.emo}`;
      if (!c.cells.has(ck)) c.cells.set(ck, []);
      c.cells.get(ck).push(e);
    });

    const order2 = [];
    let totalCellsAll = 0, doneCellsAll = 0;

    [...chars.entries()].sort((a, b) => nameCollator.compare(a[0], b[0])).forEach(([charName, c]) => {
      c.bgs.sort((a, b) => nameCollator.compare(a, b));
      c.emos.sort((a, b) => nameCollator.compare(a, b));
      let done = 0;
      const table = document.createElement('div');
      table.className = 'bd-table';
      table.style.setProperty('--cols', String(c.bgs.length));

      const corner = document.createElement('div');
      corner.className = 'bd-corner';
      corner.textContent = '장면 / 표정';
      table.appendChild(corner);

      c.bgs.forEach(bg => {
        const ch = document.createElement('div');
        ch.className = 'bd-colhead';
        ch.textContent = bg || '기본';
        ch.title = bg || '기본';
        table.appendChild(ch);
      });

      c.emos.forEach(emo => {
        const rh = document.createElement('div');
        rh.className = 'bd-rowhead';
        rh.textContent = emo;
        rh.title = emo;
        table.appendChild(rh);

        c.bgs.forEach(bg => {
          const list = c.cells.get(`${bg}\u0000${emo}`) || [];
          if (!list.length) {
            const emptyCell = document.createElement('div');
            emptyCell.className = 'bd-cell';
            emptyCell.dataset.state = 'none';
            table.appendChild(emptyCell);
            return;
          }
          // AI 점수 있으면 높은 순, 아니면 이름순
          list.sort((a, b) => (a.score != null && b.score != null && a.score !== b.score) ? (b.score - a.score) : nameCollator.compare(a.name, b.name));
          const counts = { pick: 0, hold: 0, reject: 0, none: 0 };
          list.forEach(e => { counts[getLabel(e.path) || 'none']++; });
          const picked = list.filter(e => picks.has(e.path));
          const st = !counts.none ? (picked.length ? 'done' : 'skip') : (counts.none === list.length ? 'todo' : 'doing');
          if (st === 'done' || st === 'skip') done++;

          const cell = document.createElement('button');
          cell.type = 'button';
          cell.className = 'bd-cell';
          cell.dataset.state = st;
          const dim = stateFilter !== 'all' && !list.some(e => matchesStateFilter(e.path));
          if (dim) cell.dataset.dim = '1';

          const gKey = list[0].group_key || `${charName} ${bg ? bg + '_' : ''}${emo}`;
          cell.title = `${gKey} · 총 ${list.length}장 (채택 ${counts.pick} · B컷 ${counts.hold} · 탈락 ${counts.reject} · 미분류 ${counts.none})`;

          const cover = picked[0] || null;
          if (cover) {
            const im = document.createElement('img');
            im.src = cover.thumb_url || cover.face_url;
            im.loading = 'lazy';
            im.alt = '';
            cell.appendChild(im);
          }

          let badgeHtml = '';
          if (st === 'skip') {
            badgeHtml = `${counts.hold ? 'B컷만' : '전부 탈락'}<small>${list.length}장</small>`;
          } else if (st === 'done') {
            badgeHtml = `✓${picked.length > 1 ? ` 채택 ${picked.length}` : ''}${counts.hold ? ` · B${counts.hold}` : ''}`;
          } else if (st === 'doing') {
            if (picked.length) cell.dataset.cover = '1';
            badgeHtml = picked.length ? `미분류 ${counts.none} 남음` : `미분류 ${counts.none}/${list.length}`;
          } else {
            badgeHtml = `${list.length}장`;
          }
          const badge = document.createElement('span');
          badge.className = 'bd-badge';
          badge.innerHTML = badgeHtml;
          cell.appendChild(badge);

          const ids = list.map(e => e.path);
          cell.onclick = () => {
            if (ids.length >= 2) openCompare(ids, { group: gKey, sequence: boardOrder });
            else openLightboxForEntry(list[0], list);
          };
          table.appendChild(cell);
        });
      });

      c.bgs.forEach(bg => {
        c.emos.forEach(emo => {
          const list = c.cells.get(`${bg}\u0000${emo}`);
          if (list && list.length) {
            const gKey = list[0].group_key || `${charName} ${bg ? bg + '_' : ''}${emo}`;
            order2.push({ key: gKey, ids: list.map(e => e.path) });
          }
        });
      });

      const total = c.cells.size;
      totalCellsAll += total;
      doneCellsAll += done;

      const sec = document.createElement('section');
      sec.className = 'bd-char';
      const pct = total ? Math.round((done / total) * 100) : 0;
      sec.innerHTML = `
        <div class="bd-head">
          <h2>${charName}</h2>
          <span class="bd-progress">${total}칸 중 ${done}칸 셀렉 완료</span>
          <span class="bd-bar"><i style="width:${pct}%"></i></span>
        </div>
      `;
      sec.appendChild(table);
      board.appendChild(sec);
    });

    if (!chars.size) {
      board.innerHTML = '<div class="muted" style="padding:24px;">조건에 맞는 그림이 없어요.</div>';
    }
    boardOrder = order2;
    if ($('#cullGroupInfo')) {
      $('#cullGroupInfo').textContent = `${totalCellsAll}칸 중 ${doneCellsAll}칸 완료 · 칸을 눌러 나란히 비교`;
    }
    if (cmp.open && cmp.sequence) cmp.sequence = boardOrder;
    if ($('#cullGridWrap')) $('#cullGridWrap').scrollTop = prevScroll;
  }

  /* ---- 그룹 유틸 ---- */
  function groupStatsByIds(ids) {
    let a = 0, b = 0, r = 0;
    ids.forEach(p => {
      if (picks.has(p)) a++;
      else if (bcuts.has(p)) b++;
      else if (rejects.has(p)) r++;
    });
    return { a, b, r, total: ids.length, undef: ids.length - a - b - r };
  }
  function isGroupDoneIds(ids) {
    if (!ids || !ids.length) return true;
    // 오토세이버 기준: 미분류가 하나도 없으면 완료!
    return !ids.some(p => !getLabel(p));
  }
  function isGroupDone(g) {
    if (!g || !g.items || !g.items.length) return true;
    return isGroupDoneIds(g.items.map(it => it.path));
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

  function renderGroupRail() {
    const rail = $('#cullGroupRail');
    const groups = (data && data.groups) || [];
    const prevScroll = rail.scrollTop;
    rail.innerHTML = '';
    let doneN = 0;
    groups.forEach((g, idx) => {
      const st = groupStatsByIds(g.items.map(it => it.path));
      const done = st.undef === 0;
      if (done) doneN++;
      if (hideDoneGroups && done && idx !== curGroupIdx) return;
      const el = document.createElement('div');
      el.className = 'cg-item' + (idx === curGroupIdx ? ' active' : '') + (done ? ' done' : '');
      const tags = [];
      if (st.a) tags.push(`채택${st.a}`);
      if (st.b) tags.push(`B${st.b}`);
      let stTxt = st.undef === st.total ? '미분류' : `미분류 ${st.undef}`;
      let stStyle = '';
      if (done) {
        stTxt = tags.length ? tags.join('·') : '전부 탈락';
        stStyle = `color:${st.a ? 'var(--good-tx)' : (st.b ? 'var(--warn-tx)' : 'var(--bad-tx)')};font-weight:600;`;
      } else if (tags.length) {
        stTxt = `${tags.join('·')} · 남음${st.undef}`;
        stStyle = 'color:var(--accent);font-weight:600;';
      }
      el.innerHTML = `
        <div class="cg-name" title="${g.key}">${g.key}</div>
        <div class="cg-meta"><span>${g.count}장 · 1위 ${g.best_score}점</span><span style="${stStyle}">${stTxt}</span></div>
      `;
      el.onclick = () => { curGroupIdx = idx; renderGroupMode(); };
      rail.appendChild(el);
    });
    rail.scrollTop = prevScroll;
    return { doneN, remainN: groups.length - doneN };
  }

  /* ---- 그림 보기: AI 그룹 모드 ---- */
  function renderGroupMode() {
    const rail = $('#cullGroupRail');
    rail.classList.remove('hidden');
    $('#cullGroupBar').classList.remove('hidden');
    const groups = data.groups || [];
    if (!groups.length) {
      $('#cullGrid').innerHTML = '<div class="muted" style="padding:24px;">표시할 그룹이 없어요.</div>';
      return;
    }
    if (curGroupIdx >= groups.length) curGroupIdx = 0;

    const { remainN } = renderGroupRail();
    const actRail = rail.querySelector('.cg-item.active');
    if (actRail) actRail.scrollIntoView({ block: 'nearest' });

    const g = groups[curGroupIdx];
    const idsAll = g.items.map(it => it.path);
    const st = groupStatsByIds(idsAll);
    const terms = parseSearchQuery(searchQ);
    let shown = g.items.filter(it => matchesStateFilter(it.path) && matchesSearch(it, terms));
    if (sortBy === 'name') shown = shown.slice().sort((a, b) => nameCollator.compare(a.name, b.name));
    else if (sortBy === 'score') shown = shown.slice().sort((a, b) => (b.score ?? -1) - (a.score ?? -1));

    lastFiltered = shown;
    lastClickedIdx = -1;
    focusedIdx = Math.min(focusedIdx, shown.length - 1);
    if (window.syncRangeFill) window.syncRangeFill($('#setCutRange'));
    updateBulkControls();

    if ($('#cullGroupInfo')) $('#cullGroupInfo').textContent = '';
    $('#cullGroupLeft').innerHTML = `
      <strong>${g.key}</strong>
      <span class="muted">(${curGroupIdx + 1}/${groups.length} · 채택 ${st.a} · B컷 ${st.b} · 탈락 ${st.r} · 미분류 ${st.undef})</span>
    `;
    $('#cullGroupRight').innerHTML = `
      <button class="btn btn-sm ${hideDoneGroups ? 'btn-primary' : ''}" id="cgHideDone">미완료만 (${remainN})</button>
      <button class="btn btn-sm" id="cgRejectRest" ${st.a > 0 && st.undef > 0 ? '' : 'disabled'}>남은 미분류 ${st.undef}장 탈락</button>
      <button class="btn btn-bad btn-sm" id="cgRejectAll">전체 탈락</button>
      <button class="btn btn-sm" id="cgPrev" title="이전 그룹 ([)">이전</button>
      <button class="btn btn-sm" id="cgNext" title="다음 그룹 (])">다음</button>
    `;

    $('#cgHideDone').onclick = () => {
      hideDoneGroups = !hideDoneGroups;
      if (hideDoneGroups && isGroupDone(groups[curGroupIdx])) {
        const nxt = findNextUndecidedGroup(curGroupIdx);
        if (nxt >= 0) curGroupIdx = nxt;
      }
      renderGroupMode();
    };
    $('#cgRejectRest').onclick = () => {
      const rest = g.items.filter(it => !getLabel(it.path));
      if (!rest.length) return;
      rest.forEach(it => setPathLabel(it.path, 'reject'));
      syncAfterStateChange();
      toast(`남은 미분류 ${rest.length}장을 탈락 처리했어요`, 'good', {
        label: '되돌리기',
        run: () => { rest.forEach(it => setPathLabel(it.path, null)); syncAfterStateChange(); },
      });
    };
    $('#cgRejectAll').onclick = () => {
      const before = g.items.map(it => [it.path, getLabel(it.path)]);
      g.items.forEach(it => setPathLabel(it.path, 'reject'));
      const nxt = findNextUndecidedGroup(curGroupIdx);
      if (nxt >= 0) curGroupIdx = nxt;
      renderGroupMode();
      updateFooter();
      toast(`'${g.key}' ${g.items.length}장 전체 탈락`, 'good', {
        label: '되돌리기',
        run: () => { before.forEach(([p, lb]) => setPathLabel(p, lb)); syncAfterStateChange(); },
      });
    };
    $('#cgPrev').onclick = () => { curGroupIdx = (curGroupIdx - 1 + groups.length) % groups.length; renderGroupMode(); };
    $('#cgNext').onclick = () => {
      const nxt = hideDoneGroups ? findNextUndecidedGroup(curGroupIdx) : -1;
      curGroupIdx = nxt >= 0 ? nxt : ((curGroupIdx + 1) % groups.length);
      renderGroupMode();
    };

    const faceZoom = $('#cullFaceZoom').checked;
    const grid = $('#cullGrid');
    grid.innerHTML = '';
    if (!shown.length) {
      grid.innerHTML = '<div class="muted" style="padding:24px;">이 필터에 해당하는 그림이 없어요.</div>';
      return;
    }
    shown.forEach((it, idx) => {
      grid.appendChild(makeCard(it, { isGroup: true, faceZoom, listIdx: idx }));
    });
  }

  /* ---- 그림 보기: 분석 전 자유 셀렉 & 세트 모드 통합 ---- */
  function renderGridMode(pool) {
    $('#cullGroupRail').classList.add('hidden');
    if (gridObs) { gridObs.disconnect(); gridObs = null; }

    const terms = parseSearchQuery(searchQ);
    let filtered = pool.filter(it => {
      if (setChar !== 'ALL' && it.char !== setChar) return false;
      return matchesStateFilter(it.path) && matchesSearch(it, terms);
    });

    if (sortBy === 'score') {
      filtered.sort((a, b) => (b.score ?? -1) - (a.score ?? -1) || nameCollator.compare(a.name, b.name));
    } else if (sortBy === 'name') {
      filtered.sort((a, b) => nameCollator.compare(a.name, b.name));
    } else {
      // 같은 이름끼리
      filtered.sort((a, b) => nameCollator.compare(a.group_key || stripCounter(a.name), b.group_key || stripCounter(b.name)) || nameCollator.compare(a.name, b.name));
    }

    lastFiltered = filtered;
    lastClickedIdx = -1;
    focusedIdx = Math.min(focusedIdx, filtered.length - 1);

    // 캐릭터 필터 서브바 (세트 모드에서 캐릭터가 2명 이상일 때)
    const chars = (data && data.chars) || [];
    if (chars.length > 1) {
      $('#cullGroupBar').classList.remove('hidden');
      $('#cullGroupLeft').innerHTML = `<span class="muted">표시 중 ${filtered.length.toLocaleString()} / ${pool.length.toLocaleString()}장</span>`;
      const charOpts = ['<option value="ALL">모든 캐릭터</option>']
        .concat(chars.map(c => `<option value="${c.char}" ${setChar === c.char ? 'selected' : ''}>${c.char} (${c.total}장)</option>`))
        .join('');
      $('#cullGroupRight').innerHTML = `<select id="setCharSel" style="width:140px;height:24px;">${charOpts}</select>`;
      $('#setCharSel').onchange = e => { setChar = e.target.value; renderCurrent(); };
    } else {
      $('#cullGroupBar').classList.add('hidden');
    }

    if ($('#cullGroupInfo')) $('#cullGroupInfo').textContent = `${filtered.length.toLocaleString()}장`;
    if (window.syncRangeFill) window.syncRangeFill($('#setCutRange'));
    updateBulkControls();

    const grid = $('#cullGrid');
    grid.innerHTML = '';
    renderedCount = 0;
    if (!filtered.length) {
      grid.innerHTML = '<div class="muted" style="padding:24px;">표시할 그림이 없어요.</div>';
      return;
    }
    appendNextPage();
  }

  function appendNextPage() {
    const grid = $('#cullGrid');
    const faceZoom = $('#cullFaceZoom').checked && !!data;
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

  function syncCardVisual(card, path, tier, isGroup, idx) {
    const isPicked = picks.has(path);
    const isBcut = bcuts.has(path);
    const isRej = rejects.has(path);
    let cls = 'cull-card';
    if (isPicked) cls += ' picked';
    else if (isBcut) cls += ' bcut';
    else if (isRej) cls += ' rejected';
    else if (!isGroup && tier === 'bad') cls += ' tier-bad';
    else if (!isGroup && tier === 'warn') cls += ' tier-warn';
    if (idx === focusedIdx) cls += ' focused';
    card.className = cls;

    const bGood = card.querySelector('[data-act="good"]');
    if (bGood) bGood.className = `btn ${isPicked ? 'btn-good' : ''} btn-sm`;
    const bBcut = card.querySelector('[data-act="bcut"]');
    if (bBcut) bBcut.className = `btn ${isBcut ? 'btn-warn' : ''} btn-sm`;
    const bBad = card.querySelector('[data-act="bad"]');
    if (bBad) bBad.className = `btn ${isRej ? 'btn-bad' : ''} btn-sm`;
  }

  function syncRenderedCardStates() {
    const isGroup = !!(data && data.mode === 'group');
    $$('#cullGrid .cull-card').forEach((card, i) => {
      syncCardVisual(card, card.dataset.path, card.dataset.tier, isGroup, i);
    });
  }

  function syncAfterStateChange() {
    if (viewMode === 'board') {
      renderBoard(allEntries());
    } else {
      syncRenderedCardStates();
      if (data && data.mode === 'group') {
        renderGroupRail();
        const g = (data.groups || [])[curGroupIdx];
        if (g) {
          const st = groupStatsByIds(g.items.map(it => it.path));
          $('#cullGroupLeft').innerHTML = `
            <strong>${g.key}</strong>
            <span class="muted">(${curGroupIdx + 1}/${data.groups.length} · 채택 ${st.a} · B컷 ${st.b} · 탈락 ${st.r} · 미분류 ${st.undef})</span>
          `;
          if ($('#cgRejectRest')) {
            $('#cgRejectRest').disabled = !(st.a > 0 && st.undef > 0);
            $('#cgRejectRest').textContent = `남은 미분류 ${st.undef}장 탈락`;
          }
        }
      }
    }
    updateBulkControls();
    updateFooter();
    if (cmp.open) renderCompare({ keepImages: true });
    if (window.syncLightboxState) window.syncLightboxState();
  }

  function detailTipOf(it) {
    const subParts = [];
    if (it.deform_used && it.deform_used !== 'auto' && BUCKET_SHORT[it.deform_used]) subParts.push(BUCKET_SHORT[it.deform_used]);
    if (it.taste != null) subParts.push(`안목 ${it.taste}`);
    if (it.eye_score != null) subParts.push(`눈 ${it.eye_score}`);
    if (it.deform && it.deform.maturity != null) subParts.push(`성숙 ${Math.round(it.deform.maturity)}`);
    if (it.consistency != null) subParts.push(`일관 ${it.consistency}`);
    if (it.aes_score != null) subParts.push(`미학 ${it.aes_score}`);
    return subParts.join(' · ');
  }

  function openLightboxForEntry(it, list = lastFiltered) {
    const idx = list.findIndex(x => x.path === it.path);
    const countTxt = list.length > 1 && idx >= 0 ? `${idx + 1} / ${list.length}` : '';
    openLightbox({
      ...it,
      _fromCull: true,
      _detail: detailTipOf(it),
      _countTxt: countTxt,
    });
  }

  function makeCard(it, { isGroup, faceZoom = true, listIdx = -1 }) {
    const isPicked = picks.has(it.path);
    const isBcut = bcuts.has(it.path);
    const isRej = rejects.has(it.path);
    const card = document.createElement('div');
    card.dataset.path = it.path;
    card.dataset.tier = it.tier || '';
    let cls = 'cull-card';
    if (isPicked) cls += ' picked';
    else if (isBcut) cls += ' bcut';
    else if (isRej) cls += ' rejected';
    else if (!isGroup && it.tier === 'bad') cls += ' tier-bad';
    else if (!isGroup && it.tier === 'warn') cls += ' tier-warn';
    if (listIdx === focusedIdx) cls += ' focused';
    card.className = cls;

    const hasScore = it.score != null;
    let badgeHtml = '';
    if (hasScore) {
      const bTxt = isGroup ? `${it.rank}위` : (it.tier === 'bad' ? '수준 이하' : (it.tier === 'warn' ? '확인' : '통과'));
      const bCls = isGroup ? (it.rank === 1 ? 'top1' : '') : (it.tier || '');
      badgeHtml = `<span class="cull-rank-badge ${bCls}">${bTxt}</span><span class="cull-score-pill">${it.score}점</span>`;
    }

    const imgUrl = (faceZoom && it.face_url) ? it.face_url : (it.thumb_url || it.face_url);
    const detailTip = detailTipOf(it);
    const isRef = refs.has(it.path);
    const warnReason = (it.reasons || []).find(r => r.startsWith('⚠'));
    const cleanWarn = warnReason ? warnReason.replace(/^⚠\s*/, '') : '';
    const quietSub = (it.deform_used && it.deform_used !== 'auto' && BUCKET_SHORT[it.deform_used]) ? BUCKET_SHORT[it.deform_used] : '';

    card.title = detailTip || it.name;
    card.innerHTML = `
      <div class="cull-img-box ${faceZoom && hasScore ? '' : 'full-mode'}">
        <img src="${imgUrl}" loading="lazy" alt="">
        ${badgeHtml}
        <div class="cull-hover-acts ${isRef ? 'pinned' : ''}">
          ${hasScore ? `<button type="button" class="${isRef ? 'active' : ''}" data-act="ref" title="기준 얼굴로 고정하고 재비교">${SVG_STAR}</button>` : ''}
          <button type="button" data-act="nai" title="NAI 찐빠보정으로 열기">${SVG_WAND}</button>
        </div>
      </div>
      <div class="cull-card-body">
        <div class="cull-fname" title="${it.name}">${it.name}</div>
        ${hasScore ? `<div class="cull-note ${cleanWarn ? '' : 'muted'}" title="${detailTip}">${cleanWarn || quietSub || detailTip}</div>` : ''}
        <div class="cull-card-acts">
          <button class="btn ${isPicked ? 'btn-good' : ''} btn-sm" data-act="good" title="채택 (Q · 다시 누르면 해제)">채택</button>
          <button class="btn ${isBcut ? 'btn-warn' : ''} btn-sm" data-act="bcut" title="B컷 (W · 다시 누르면 해제)">B컷</button>
          <button class="btn ${isRej ? 'btn-bad' : ''} btn-sm" data-act="bad" title="탈락 (E · 다시 누르면 해제)">탈락</button>
        </div>
      </div>
    `;

    card.onclick = e => {
      if (e.target.closest('button')) return;
      focusedIdx = listIdx;
      syncRenderedCardStates();
    };
    card.querySelector('.cull-img-box').onclick = e => {
      if (e.target.closest('.cull-hover-acts')) return;
      focusedIdx = listIdx;
      syncRenderedCardStates();
      openLightboxForEntry(it, lastFiltered);
    };
    card.querySelector('[data-act="good"]').onclick = e => markItem(it.path, 'good', e.shiftKey ? listIdx : -1, listIdx);
    card.querySelector('[data-act="bcut"]').onclick = e => markItem(it.path, 'bcut', e.shiftKey ? listIdx : -1, listIdx);
    card.querySelector('[data-act="bad"]').onclick = e => markItem(it.path, 'bad', e.shiftKey ? listIdx : -1, listIdx);
    const bRef = card.querySelector('[data-act="ref"]');
    if (bRef) {
      bRef.onclick = e => {
        e.stopPropagation();
        const btn = e.currentTarget;
        const box = btn.closest('.cull-hover-acts');
        if (refs.has(it.path)) {
          refs.delete(it.path); btn.classList.remove('active');
          if (box) box.classList.remove('pinned');
          toast('기준 얼굴 고정 해제 ([다시 분석] 시 반영)');
        } else {
          refs.add(it.path); btn.classList.add('active');
          if (box) box.classList.add('pinned');
          toast('기준 얼굴로 고정했어요. 원할 때 [다시 분석]을 누르세요.', 'good');
        }
      };
    }
    card.querySelector('[data-act="nai"]').onclick = e => { e.stopPropagation(); jumpToNai(it.path); };
    return card;
  }

  /* ---- 명시적 라벨 지정 (비교 화면 & 라이트박스 Q/W/E/R용 — 토글 없이 정확히 지정) ---- */
  async function setLabel(path, label) {
    const prev = getState(path);
    const next = (label === 'pick' || label === 'good') ? 'good'
      : (label === 'hold' || label === 'bcut') ? 'bcut'
      : (label === 'reject' || label === 'bad') ? 'bad'
      : null;
    setPathLabel(path, next);
    syncAfterStateChange();
    if (next === 'good' || next === 'bad' || (next === null && (prev === 'good' || prev === 'bad'))) {
      const r = await api('cull_feedback', path, next);
      if (r && r.ok) api('cull_status').then(renderProfilePill);
    }
  }

  /* ---- 카드 버튼 클릭 토글 + Shift 범위 지정 ---- */
  async function markItem(path, label, shiftToIdx = -1, clickedIdx = -1) {
    if (shiftToIdx >= 0 && lastClickedIdx >= 0 && lastFiltered.length) {
      const a = Math.min(lastClickedIdx, shiftToIdx);
      const b = Math.max(lastClickedIdx, shiftToIdx);
      for (let i = a; i <= b; i++) setPathLabel(lastFiltered[i].path, label);
      lastClickedIdx = shiftToIdx;
      focusedIdx = shiftToIdx;
      syncAfterStateChange();
      const nm = label === 'good' ? '채택' : (label === 'bcut' ? 'B컷' : '탈락');
      toast(`${b - a + 1}장을 한 번에 ${nm} 처리했어요`, 'good');
      return;
    }
    if (clickedIdx >= 0) { lastClickedIdx = clickedIdx; focusedIdx = clickedIdx; }
    const prev = getState(path);
    const next = (prev === label) ? null : label;
    await setLabel(path, next);
  }

  function stepLightbox(curPath, delta) {
    const list = cmp.open
      ? cmp.ids.map(p => entryMap.get(p)).filter(Boolean)
      : lastFiltered;
    if (!list.length) return;
    const idx = list.findIndex(it => it.path === curPath);
    if (idx < 0) return;
    const nxt = list[(idx + delta + list.length) % list.length];
    if (nxt) openLightboxForEntry(nxt, list);
  }

  /* =========================================================================
   * 풀스크린 비교 모달 (오토세이버 보관함: 나란히 1:1 대결 / 한눈에 그리드)
   * ========================================================================= */
  function laneLabelOf(k) {
    return k === 'none' ? null : k;
  }
  function laneList(side) {
    const want = laneLabelOf(side === 'a' ? cmp.lane.left : cmp.lane.right);
    const skip = side === 'a' ? laneCurrent('b') : null;
    return cmp.ids.filter(id => getLabel(id) === want && id !== skip && !cmp.skipped.has(id));
  }
  function laneCurrent(side) {
    const list = laneList(side);
    const key = `${side}Id`;
    const at = list.indexOf(cmp.lane[key]);
    if (at >= 0) { cmp.lane[side] = at; return cmp.lane[key]; }
    if (!list.length) { cmp.lane[side] = 0; cmp.lane[key] = null; return null; }
    cmp.lane[side] = Math.max(0, Math.min(cmp.lane[side], list.length - 1));
    cmp.lane[key] = list[cmp.lane[side]];
    return cmp.lane[key];
  }
  function laneIndex(side) { laneCurrent(side); return cmp.lane[side]; }
  function rollLane(side, step) {
    const list = laneList(side);
    cmp.lane.side = side;
    if (list.length) {
      const at = (laneIndex(side) + step + list.length) % list.length;
      cmp.lane[side] = at;
      cmp.lane[`${side}Id`] = list[at];
    }
    cmp.actual = false;
  }
  function pickLeftLane() {
    const count = want => cmp.ids.filter(id => getLabel(id) === want && !cmp.skipped.has(id)).length;
    if (count(laneLabelOf(cmp.lane.left)) > (cmp.lane.left === cmp.lane.right ? 1 : 0)) return;
    if (count(null)) cmp.lane.left = 'none';
    else if (count(laneLabelOf(cmp.lane.right)) > 1) cmp.lane.left = cmp.lane.right;
    else if (count('pick') > 1) { cmp.lane.left = 'pick'; cmp.lane.right = 'pick'; }
    else if (count('hold') > 1) { cmp.lane.left = 'hold'; cmp.lane.right = 'hold'; }
  }
  function followMark(id, fromSide) {
    if (fromSide === 'a' && laneList('b').includes(id) && laneLabelOf(cmp.lane.left) !== laneLabelOf(cmp.lane.right)) {
      cmp.lane.bId = id;
    }
    laneCurrent('b');
    laneCurrent('a');
  }
  function markInLane(label) {
    const side = cmp.lane.side;
    const id = laneCurrent(side);
    if (!id) return;
    setLabel(id, label);
    followMark(id, side);
    renderCompare({ keepImages: true });
  }
  function swapLanes() {
    const a = laneCurrent('a');
    const b = laneCurrent('b');
    if (!a) return;
    const left = laneLabelOf(cmp.lane.left);
    const right = laneLabelOf(cmp.lane.right);
    if (left !== right) {
      setPathLabel(a, right);
      if (b) setPathLabel(b, left);
    }
    cmp.lane.bId = a;
    cmp.lane.aId = b;
    cmp.lane.side = 'a';
    laneCurrent('b');
    laneCurrent('a');
    syncAfterStateChange();
  }
  function finishTargets(keep) {
    return {
      hold: cmp.ids.filter(id => id !== keep && getLabel(id) === 'pick'),
      reject: cmp.ids.filter(id => id !== keep && !getLabel(id)),
    };
  }
  function finishText(keep) {
    const t = finishTargets(keep);
    return [t.hold.length ? `채택 ${t.hold.length}장 B컷` : '', t.reject.length ? `미분류 ${t.reject.length}장 탈락` : ''].filter(Boolean).join(' · ');
  }
  function finishGroupConfirm() {
    const keep = laneCurrent('b');
    if (!keep) return;
    const t = finishTargets(keep);
    const all = [...t.hold, ...t.reject];
    if (!all.length) return;
    const text = finishText(keep);
    const before = all.map(id => [id, getLabel(id)]);
    t.hold.forEach(id => setPathLabel(id, 'hold'));
    t.reject.forEach(id => setPathLabel(id, 'reject'));
    cmp.skipped.clear();
    laneCurrent('a');
    syncAfterStateChange();
    toast(`이 칸을 채택 1장으로 확정했어요 · ${text}`, 'good', {
      label: '되돌리기',
      run: () => { before.forEach(([id, lb]) => setPathLabel(id, lb)); syncAfterStateChange(); },
    });
  }
  function compareRest() {
    if (!cmp.ids.some(id => getLabel(id) === 'pick')) return [];
    return cmp.ids.filter(id => !getLabel(id));
  }
  function rejectRestInCompare() {
    const ids = compareRest();
    if (!ids.length) return;
    const prevView = { left: cmp.lane.left, right: cmp.lane.right, filter: cmp.filter };
    ids.forEach(id => setPathLabel(id, 'reject'));
    if (cmp.mode === 'pair') {
      cmp.lane.left = 'pick';
      cmp.lane.right = 'pick';
      cmp.lane.a = 0;
      cmp.lane.aId = null;
      cmp.lane.side = 'a';
    } else if (cmp.filter === 'all') {
      cmp.filter = 'keep';
    }
    syncAfterStateChange();
    toast(`남은 미분류 ${ids.length}장을 탈락으로 바꿨어요. 이제 채택끼리 B컷을 W로 골라요.`, 'good', {
      label: '되돌리기',
      run: () => {
        ids.forEach(id => setPathLabel(id, null));
        Object.assign(cmp.lane, { left: prevView.left, right: prevView.right, a: 0, aId: null });
        cmp.filter = prevView.filter;
        syncAfterStateChange();
      },
    });
  }
  function computeLowScored(ids, pct = 30) {
    const scored = ids.map(id => ({ id, sc: entryMap.get(id)?.score })).filter(x => x.sc != null);
    if (scored.length < 3) return [];
    scored.sort((a, b) => b.sc - a.sc);
    const cut = Math.floor((scored.length * pct) / 100);
    return scored.slice(Math.max(2, scored.length - cut)).map(x => x.id).filter(id => !getLabel(id));
  }
  function compareVisible() {
    return cmp.ids.filter(id => {
      if (cmp.skipped.has(id)) return false;
      const lb = getLabel(id);
      if (cmp.filter === 'keep') return lb !== 'reject';
      if (cmp.filter === 'pick') return lb === 'pick';
      return true;
    });
  }
  function groupSequence() {
    if (cmp.sequence && cmp.sequence.length) return cmp.sequence;
    if (data && data.mode === 'group' && data.groups) {
      return data.groups.map(g => ({ key: g.key, ids: g.items.map(it => it.path) }));
    }
    return sameNameGroups(allEntries()).map(g => ({ key: g.key, ids: g.ids }));
  }
  function nextCompareGroup(step) {
    const seq = groupSequence().filter(g => g.ids.length >= 2);
    if (!seq.length) return null;
    const at = seq.findIndex(g => g.key === cmp.group);
    const start = at >= 0 ? at : 0;
    for (let i = 1; i <= seq.length; i++) {
      const g = seq[(start + step * i + seq.length * i) % seq.length];
      if (g.key !== cmp.group && !isGroupDoneIds(g.ids)) return g;
    }
    return seq.length > 1 ? seq[(start + step + seq.length) % seq.length] : null;
  }
  function openCompareForCurrent() {
    const pool = allEntries();
    if (pool.length < 2) { toast('비교할 그림이 2장 이상 필요해요'); return; }
    if (viewMode === 'board' && boardOrder.length) {
      const firstTodo = boardOrder.find(g => g.ids.length >= 2 && !isGroupDoneIds(g.ids)) || boardOrder.find(g => g.ids.length >= 2);
      if (firstTodo) { openCompare(firstTodo.ids, { group: firstTodo.key, sequence: boardOrder }); return; }
    }
    if (data && data.mode === 'group' && data.groups && data.groups[curGroupIdx]) {
      const g = data.groups[curGroupIdx];
      const seq = data.groups.map(gr => ({ key: gr.key, ids: gr.items.map(it => it.path) }));
      if (g.items.length >= 2) { openCompare(g.items.map(it => it.path), { group: g.key, sequence: seq }); return; }
    }
    const groups = sameNameGroups(pool).filter(g => g.ids.length >= 2);
    if (groups.length) {
      const curItem = lastFiltered[Math.max(0, focusedIdx)];
      const curKey = curItem ? (curItem.group_key || stripCounter(curItem.name)) : null;
      const target = (curKey && groups.find(g => g.key === curKey)) || groups.find(g => !isGroupDoneIds(g.ids)) || groups[0];
      openCompare(target.ids, { group: target.key, sequence: groups.map(g => ({ key: g.key, ids: g.ids })) });
      return;
    }
    // 같은 이름 묶음이 없으면 현재 표시된 목록 전체를 비교
    const ids = lastFiltered.length >= 2 ? lastFiltered.map(it => it.path) : pool.map(it => it.path);
    openCompare(ids.slice(0, 200), { group: '현재 목록 비교', sequence: null });
  }
  function openCompare(ids, { group = null, sequence = undefined } = {}) {
    if (!ids || ids.length < 2) { toast('이 묶음은 1장뿐이라 바로 크게 보기를 열게요'); return; }
    if (sequence !== undefined) cmp.sequence = sequence;
    cmp.ids = ids.slice(0, 400);
    cmp.group = group;
    cmp.focus = 0;
    cmp.actual = false;
    cmp.skipped = new Set();
    cmp.low = new Set(computeLowScored(cmp.ids, 30));
    cmp.lane = { side: 'a', a: 0, b: 0, aId: null, bId: null, left: cmp.lane.left || 'none', right: cmp.lane.right || 'pick' };
    pickLeftLane();
    cmp.open = true;
    $('#cullCompare').classList.remove('hidden');
    renderCompare();
  }
  function closeCompare() {
    cmp.open = false;
    cmp.actual = false;
    $('#cullCompare').classList.add('hidden');
    $('#cmpGrid').innerHTML = '';
    renderCurrent();
  }
  function stepCompareGroup(step) {
    const g = nextCompareGroup(step);
    if (g) openCompare(g.ids, { group: g.key });
    else toast('이동할 다른 묶음이 없어요');
  }
  function setCompareMode(m) {
    cmp.mode = (m === 'pair') ? 'pair' : 'grid';
    cmp.actual = false;
    try { localStorage.setItem('retouch_cull_cmp_mode', cmp.mode); } catch (_) {}
    renderCompare({ keepImages: true });
  }
  function bestColumns(n, width, height, aspect) {
    let best = 1, bestSize = 0;
    for (let cols = 1; cols <= n; cols++) {
      const rows = Math.ceil(n / cols);
      const size = Math.min(width / cols, (height / rows) * aspect);
      if (size > bestSize) { bestSize = size; best = cols; }
    }
    return best;
  }
  function renderCmpAesChip() {
    const chip = $('#cmpAesChip');
    if (!chip) return;
    cmp.low.forEach(id => { if (getLabel(id)) cmp.low.delete(id); });
    const n = cmp.low.size;
    chip.classList.toggle('hidden', n === 0);
    if (!n) { chip.innerHTML = ''; return; }
    const hidden = cmp.skipped.size > 0;
    chip.innerHTML = `
      <span>점수 낮은 ${n}장${hidden ? ' · 가림' : ''}</span>
      <button type="button" data-aes="hold">B컷으로</button>
      <button type="button" data-aes="reject">탈락으로</button>
      <button type="button" data-aes="${hidden ? 'show' : 'hide'}">${hidden ? '보이기' : '가리기'}</button>
    `;
  }
  function renderCompare({ keepImages = false } = {}) {
    if (!cmp.open) return;
    const box = $('#cullCompare');
    const grid = $('#cmpGrid');
    const visible = compareVisible();
    cmp.focus = Math.max(0, Math.min(cmp.focus, visible.length - 1));

    const st = groupStatsByIds(cmp.ids);
    $('#cmpTitle').textContent = cmp.group || `${cmp.ids.length}장 비교`;
    const seq = cmp.group ? groupSequence().filter(g => g.ids.length >= 2) : [];
    const leftGroups = seq.filter(g => !isGroupDoneIds(g.ids)).length;
    $('#cmpSub').textContent = [
      cmp.mode === 'pair' ? `${cmp.ids.length}장` : `${visible.length} / ${cmp.ids.length}장`,
      `채택 ${st.a}`, `B컷 ${st.b}`, `탈락 ${st.r}`, `미분류 ${st.undef}`,
      seq.length > 1 ? (leftGroups ? `남은 칸 ${leftGroups}/${seq.length}` : `${seq.length}칸 모두 완료 ✓`) : '',
    ].filter(Boolean).join(' · ');

    $('#cmpPrevGroup').classList.toggle('hidden', seq.length <= 1);
    $('#cmpNextGroup').classList.toggle('hidden', seq.length <= 1);

    const restCnt = compareRest().length;
    $('#cmpRejectRest').classList.toggle('hidden', restCnt === 0);
    $('#cmpRejectRest').textContent = `남은 미분류 ${restCnt}장 탈락`;

    $$('#cmpModeSeg button').forEach(b => b.setAttribute('aria-checked', String(b.dataset.cmpMode === cmp.mode)));
    $$('#cmpFilterSeg button').forEach(b => b.setAttribute('aria-checked', String(b.dataset.cmpFilter === cmp.filter)));
    box.dataset.mode = cmp.mode;
    box.dataset.actual = String(cmp.actual);
    $('#cmpHint').textContent = CMP_HINTS[cmp.mode];
    renderCmpAesChip();

    if (cmp.mode === 'pair') { renderComparePair(grid); return; }

    if (!visible.length) {
      grid.style.gridTemplateColumns = '';
      grid.style.gridTemplateRows = '';
      grid.innerHTML = `<div class="cmp-empty">${cmp.filter === 'pick' ? '아직 채택한 그림이 없어요.' : '보이는 그림이 없어요.'}<br><button type="button" class="btn btn-sm" data-cmp-filter="all">전체 보기</button></div>`;
      return;
    }

    const rect = grid.getBoundingClientRect();
    const cols = bestColumns(visible.length, Math.max(240, rect.width - 24), Math.max(240, rect.height - 24), 0.72);
    const rows = Math.ceil(visible.length / cols);
    grid.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
    grid.style.gridTemplateRows = `repeat(${rows}, minmax(${rows > 4 ? '210px' : '0'}, 1fr))`;

    const oldImgs = keepImages ? new Map([...grid.querySelectorAll('.cmp-cell')].map(c => [c.dataset.id, c.querySelector('img')])) : new Map();
    grid.innerHTML = '';
    visible.forEach((id, i) => {
      const e = entryMap.get(id);
      if (!e) return;
      const lb = getLabel(id);
      const cell = document.createElement('div');
      cell.className = 'cmp-cell';
      cell.dataset.id = id;
      cell.dataset.focus = String(i === cmp.focus);
      if (lb) cell.dataset.cull = lb;

      const img = oldImgs.get(id) || document.createElement('img');
      if (!oldImgs.has(id)) {
        img.src = e.raw_url || e.thumb_url || e.face_url;
        img.alt = e.name;
        img.loading = 'lazy';
      }
      const cap = document.createElement('div');
      cap.className = 'cmp-cap';
      cap.innerHTML = `<span class="cmp-name">${counterOf(e.name)}</span>${cullPillHtml(id)}${e.score != null ? `<span class="cmp-score">AI ${e.score}</span>` : ''}`;

      const quick = document.createElement('div');
      quick.className = 'cmp-quick';
      quick.innerHTML = CULL_CHOICES.map(([l, tx]) => `<button type="button" data-quick="${l}" aria-pressed="${String((lb || 'none') === l)}">${tx}</button>`).join('');

      cell.append(img, cap, quick);
      grid.appendChild(cell);
    });
    const foc = grid.querySelector('.cmp-cell[data-focus="true"]');
    if (foc) foc.scrollIntoView({ block: 'nearest' });
  }

  function renderComparePair(grid) {
    const oldImgs = new Map([...grid.querySelectorAll('.cmp-cell')].map(c => [c.dataset.id, c.querySelector('img')]));
    grid.innerHTML = '';
    grid.style.gridTemplateColumns = 'repeat(2, minmax(0, 1fr))';
    grid.style.gridTemplateRows = 'minmax(0, 1fr)';

    ['a', 'b'].forEach(side => {
      const list = laneList(side);
      const at = laneIndex(side);
      const id = list[at] || null;
      const e = id ? entryMap.get(id) : null;
      const lb = id ? getLabel(id) : null;

      const cell = document.createElement('div');
      cell.className = 'cmp-cell cmp-lane';
      cell.dataset.side = side;
      if (id) cell.dataset.id = id;
      cell.dataset.focus = String(cmp.lane.side === side);
      if (lb) cell.dataset.cull = lb;

      const head = document.createElement('div');
      head.className = 'cmp-lane-head';
      if (side === 'a') {
        head.innerHTML = `
          <div class="cmp-lane-pick">
            ${[['none', '미분류'], ['pick', '채택'], ['hold', 'B컷']].map(([l, tx]) =>
              `<button type="button" data-lane-left="${l}" aria-checked="${String(cmp.lane.left === l)}">${tx}</button>`).join('')}
          </div>
        `;
      } else {
        const finCnt = (id && cmp.lane.right === 'pick') ? (finishTargets(id).hold.length + finishTargets(id).reject.length) : 0;
        const finTxt = finCnt ? finishText(id) : '';
        head.innerHTML = `
          <div class="cmp-lane-pick">
            ${[['pick', '기준 채택'], ['hold', '기준 B컷']].map(([l, tx]) =>
              `<button type="button" data-lane-right="${l}" aria-checked="${String(cmp.lane.right === l)}">${tx}</button>`).join('')}
          </div>
          <button type="button" class="cmp-swap" data-swap="1" title="왼쪽 그림을 오른쪽 기준으로 바꾸기 (S)" ${laneCurrent('a') ? '' : 'disabled'}>⇄ 바꾸기</button>
          ${finCnt ? `<button type="button" class="cmp-swap cmp-finish" data-finish="1" title="이 그림만 채택으로 남기고, 다른 채택은 B컷, 남은 미분류는 탈락">✓ 이걸로 확정 · ${finTxt}</button>` : ''}
        `;
      }
      head.innerHTML += `
        <span class="cmp-lane-count">${list.length ? `${at + 1} / ${list.length}` : '0장'}</span>
        <button type="button" class="cmp-roll" data-roll="-1" ${list.length < 2 ? 'disabled' : ''}>‹</button>
        <button type="button" class="cmp-roll" data-roll="1" ${list.length < 2 ? 'disabled' : ''}>›</button>
      `;
      cell.appendChild(head);

      if (e) {
        const scroll = document.createElement('div');
        scroll.className = 'cmp-scroll';
        const img = oldImgs.get(id) || document.createElement('img');
        if (!oldImgs.has(id)) {
          img.src = e.raw_url || e.thumb_url || e.face_url;
          img.alt = e.name;
        }
        scroll.appendChild(img);

        const cap = document.createElement('div');
        cap.className = 'cmp-cap';
        cap.innerHTML = `<span class="cmp-name">${counterOf(e.name)}</span>${cullPillHtml(id)}${e.score != null ? `<span class="cmp-score">AI ${e.score}</span>` : ''}`;

        const quick = document.createElement('div');
        quick.className = 'cmp-quick';
        quick.innerHTML = CULL_CHOICES.map(([l, tx]) => `<button type="button" data-quick="${l}" aria-pressed="${String((lb || 'none') === l)}">${tx}</button>`).join('');

        cell.append(scroll, cap, quick);
      } else {
        const leftName = cmp.lane.left === 'none' ? '미분류' : LABELS[cmp.lane.left];
        const msg = side === 'a'
          ? (cmp.lane.left === cmp.lane.right ? `<p>기준 말고 남은 ${leftName}이 없어요. 다 골랐어요!</p>` : `<p>${leftName} 그림이 없어요.${cmp.lane.left === 'none' ? ' 다 골랐어요!' : ''}</p>`)
          : `<p>아직 ${LABELS[cmp.lane.right]}이 없어요.<br>왼쪽에서 <b>${cmp.lane.right === 'pick' ? 'Q' : 'W'}</b>를 누르면 여기로 와요.</p>`;
        const empty = document.createElement('div');
        empty.className = 'cmp-lane-empty';
        empty.innerHTML = msg;
        const nxt = (side === 'a' && cmp.group) ? nextCompareGroup(1) : null;
        if (nxt) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn btn-primary btn-sm';
          btn.dataset.nextGroup = '1';
          btn.textContent = `${isGroupDoneIds(nxt.ids) ? '다음 묶음' : '다음 안 한 칸'}: ${nxt.key} ›`;
          empty.appendChild(btn);
        }
        cell.appendChild(empty);
      }
      grid.appendChild(cell);
    });
    syncPairScroll(grid);
  }

  function syncPairScroll(grid) {
    const panes = [...grid.querySelectorAll('.cmp-scroll')];
    let busy = false;
    panes.forEach(pane => {
      pane.addEventListener('scroll', () => {
        if (busy || !cmp.actual) return;
        busy = true;
        const fx = pane.scrollLeft / Math.max(1, pane.scrollWidth - pane.clientWidth);
        const fy = pane.scrollTop / Math.max(1, pane.scrollHeight - pane.clientHeight);
        panes.forEach(other => {
          if (other === pane) return;
          other.scrollLeft = fx * (other.scrollWidth - other.clientWidth);
          other.scrollTop = fy * (other.scrollHeight - other.clientHeight);
        });
        requestAnimationFrame(() => { busy = false; });
      });
    });
  }

  function togglePairZoom(atX = 0.5, atY = 0.5) {
    cmp.actual = !cmp.actual;
    $('#cullCompare').dataset.actual = String(cmp.actual);
    if (!cmp.actual) return;
    requestAnimationFrame(() => {
      $$('#cmpGrid .cmp-scroll').forEach(pane => {
        pane.scrollLeft = atX * (pane.scrollWidth - pane.clientWidth);
        pane.scrollTop = atY * (pane.scrollHeight - pane.clientHeight);
      });
    });
  }

  function bindCompare() {
    const box = $('#cullCompare');
    if (!box) return;
    $('#cmpClose').onclick = closeCompare;
    $('#cmpPrevGroup').onclick = () => stepCompareGroup(-1);
    $('#cmpNextGroup').onclick = () => stepCompareGroup(1);
    $('#cmpRejectRest').onclick = rejectRestInCompare;

    box.addEventListener('click', e => {
      const mBtn = e.target.closest('[data-cmp-mode]');
      if (mBtn) { setCompareMode(mBtn.dataset.cmpMode); return; }
      const fBtn = e.target.closest('[data-cmp-filter]');
      if (fBtn) { cmp.filter = fBtn.dataset.cmpFilter; renderCompare({ keepImages: true }); return; }
      const aesBtn = e.target.closest('[data-aes]');
      if (aesBtn) {
        const act = aesBtn.dataset.aes;
        const ids = [...cmp.low].filter(id => !getLabel(id));
        if (act === 'hide') { cmp.skipped = new Set(ids); renderCompare({ keepImages: true }); return; }
        if (act === 'show') { cmp.skipped.clear(); renderCompare({ keepImages: true }); return; }
        if ((act === 'hold' || act === 'reject') && ids.length) {
          ids.forEach(id => setPathLabel(id, act));
          cmp.skipped.clear();
          syncAfterStateChange();
          toast(`점수 낮은 ${ids.length}장을 ${LABELS[act]}으로 바꿨어요`, 'good', {
            label: '되돌리기',
            run: () => { ids.forEach(id => setPathLabel(id, null)); syncAfterStateChange(); },
          });
        }
        return;
      }
      const qBtn = e.target.closest('[data-quick]');
      if (qBtn) {
        const cell = qBtn.closest('.cmp-cell');
        const id = cell.dataset.id;
        cmp.focus = compareVisible().indexOf(id);
        if (cmp.mode === 'pair') cmp.lane.side = cell.dataset.side;
        const lb = qBtn.dataset.quick === 'none' ? null : qBtn.dataset.quick;
        setLabel(id, lb);
        if (cmp.mode === 'pair') { followMark(id, cell.dataset.side); renderCompare({ keepImages: true }); }
        return;
      }
      const rBtn = e.target.closest('[data-roll]');
      if (rBtn) { rollLane(rBtn.closest('.cmp-cell').dataset.side, Number(rBtn.dataset.roll)); renderCompare({ keepImages: true }); return; }
      const lBtn = e.target.closest('[data-lane-left]');
      if (lBtn) { cmp.lane.left = lBtn.dataset.laneLeft; cmp.lane.a = 0; cmp.lane.aId = null; cmp.lane.side = 'a'; renderCompare({ keepImages: true }); return; }
      const rtBtn = e.target.closest('[data-lane-right]');
      if (rtBtn) { cmp.lane.right = rtBtn.dataset.laneRight; cmp.lane.b = 0; cmp.lane.bId = null; cmp.lane.side = 'b'; renderCompare({ keepImages: true }); return; }
      if (e.target.closest('[data-swap]')) { swapLanes(); return; }
      if (e.target.closest('[data-finish]')) { finishGroupConfirm(); return; }
      if (e.target.closest('[data-next-group]')) { stepCompareGroup(1); return; }

      const cell = e.target.closest('.cmp-cell');
      if (cell && cmp.mode === 'pair') {
        cmp.lane.side = cell.dataset.side;
        $$('#cmpGrid .cmp-cell').forEach(c => { c.dataset.focus = String(c === cell); });
      } else if (cell) {
        cmp.focus = compareVisible().indexOf(cell.dataset.id);
        $$('#cmpGrid .cmp-cell').forEach(c => { c.dataset.focus = String(c === cell); });
      }
    });

    box.addEventListener('dblclick', e => {
      const cell = e.target.closest('.cmp-cell');
      if (!cell || !cell.querySelector('img')) return;
      if (cmp.mode === 'pair') {
        const r = cell.querySelector('img').getBoundingClientRect();
        togglePairZoom((e.clientX - r.left) / Math.max(1, r.width), (e.clientY - r.top) / Math.max(1, r.height));
        return;
      }
      const ent = entryMap.get(cell.dataset.id);
      if (ent) openLightboxForEntry(ent, cmp.ids.map(p => entryMap.get(p)).filter(Boolean));
    });

    let resT = null;
    window.addEventListener('resize', () => {
      if (!cmp.open) return;
      clearTimeout(resT);
      resT = setTimeout(() => renderCompare({ keepImages: true }), 120);
    });
  }

  function parsePhysicalCullKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return undefined;
    const c = e.code || '';
    if (c === 'KeyQ' || c === 'KeyP') return 'pick';
    if (c === 'KeyW') return 'hold';
    if (c === 'KeyE' || c === 'KeyX') return 'reject';
    if (c === 'KeyR' || c === 'KeyU') return null;
    return undefined;
  }

  function onCompareKeyDown(e) {
    if (!cmp.open) return false;
    if (e.target && e.target.closest && e.target.closest('input, textarea, select')) return false;
    const stop = () => { e.preventDefault(); e.stopPropagation(); };

    if (e.key === 'Escape') {
      stop();
      if (cmp.actual) togglePairZoom();
      else closeCompare();
      return true;
    }
    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      if (e.code === 'KeyM') { stop(); setCompareMode(cmp.mode === 'pair' ? 'grid' : 'pair'); return true; }
      if (e.key === '[') { stop(); stepCompareGroup(-1); return true; }
      if (e.key === ']') { stop(); stepCompareGroup(1); return true; }
    }
    const lbAct = parsePhysicalCullKey(e);
    if (cmp.mode === 'pair') {
      if (lbAct !== undefined) { stop(); markInLane(lbAct); return true; }
      if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { stop(); rollLane(cmp.lane.side, -1); renderCompare({ keepImages: true }); return true; }
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { stop(); rollLane(cmp.lane.side, 1); renderCompare({ keepImages: true }); return true; }
      if (!e.ctrlKey && !e.metaKey && !e.altKey && e.code === 'KeyS') { stop(); swapLanes(); return true; }
      if (e.key === 'Tab') { stop(); cmp.lane.side = (cmp.lane.side === 'a' ? 'b' : 'a'); renderCompare({ keepImages: true }); return true; }
      if (!e.ctrlKey && !e.metaKey && !e.altKey && e.code === 'KeyZ') { stop(); togglePairZoom(); return true; }
      if (e.key === ' ') {
        stop();
        const id = laneCurrent(cmp.lane.side);
        const ent = id && entryMap.get(id);
        if (ent) openLightboxForEntry(ent, cmp.ids.map(p => entryMap.get(p)).filter(Boolean));
        return true;
      }
      return true;
    }

    const visible = compareVisible();
    if (lbAct !== undefined) {
      stop();
      const id = visible[cmp.focus];
      if (!id) return true;
      setLabel(id, lbAct);
      if (lbAct && compareVisible().includes(id)) cmp.focus = Math.min(cmp.focus + 1, compareVisible().length - 1);
      renderCompare({ keepImages: true });
      return true;
    }
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { stop(); cmp.focus = (cmp.focus + 1) % Math.max(1, visible.length); renderCompare({ keepImages: true }); return true; }
    if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { stop(); cmp.focus = (cmp.focus - 1 + visible.length) % Math.max(1, visible.length); renderCompare({ keepImages: true }); return true; }
    if (e.key === ' ') {
      stop();
      const id = visible[cmp.focus];
      const ent = id && entryMap.get(id);
      if (ent) openLightboxForEntry(ent, cmp.ids.map(p => entryMap.get(p)).filter(Boolean));
      return true;
    }
    return true;
  }

  /* ---- 그리드 화면 키보드 단축키 (Q/W/E/R · C 비교 · Space 크게 보기 · [/] 그룹 이동) ---- */
  function onKeyDown(e) {
    if (cmp.open) return onCompareKeyDown(e);
    if (!e.ctrlKey && !e.metaKey && !e.altKey && e.code === 'KeyC') {
      e.preventDefault();
      openCompareForCurrent();
      return;
    }
    if (data && data.mode === 'group' && viewMode === 'grid') {
      const groups = data.groups || [];
      if (groups.length) {
        if (e.key === '[') { e.preventDefault(); curGroupIdx = (curGroupIdx - 1 + groups.length) % groups.length; renderGroupMode(); return; }
        if (e.key === ']') { e.preventDefault(); curGroupIdx = (curGroupIdx + 1) % groups.length; renderGroupMode(); return; }
      }
    }
    if (viewMode !== 'grid' || !lastFiltered.length) return;

    if (e.key === 'ArrowRight') {
      e.preventDefault();
      focusedIdx = (focusedIdx + 1 + lastFiltered.length) % lastFiltered.length;
      syncRenderedCardStates();
      const c = $$('#cullGrid .cull-card')[focusedIdx];
      if (c) c.scrollIntoView({ block: 'nearest' });
      return;
    }
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      focusedIdx = focusedIdx <= 0 ? (lastFiltered.length - 1) : (focusedIdx - 1);
      syncRenderedCardStates();
      const c = $$('#cullGrid .cull-card')[focusedIdx];
      if (c) c.scrollIntoView({ block: 'nearest' });
      return;
    }
    if (e.key === ' ' && focusedIdx >= 0 && lastFiltered[focusedIdx]) {
      e.preventDefault();
      openLightboxForEntry(lastFiltered[focusedIdx], lastFiltered);
      return;
    }
    const lbAct = parsePhysicalCullKey(e);
    if (lbAct !== undefined) {
      const idx = focusedIdx >= 0 ? focusedIdx : 0;
      const it = lastFiltered[idx];
      if (!it) return;
      e.preventDefault();
      setLabel(it.path, lbAct);
      if (lbAct && idx + 1 < lastFiltered.length) {
        focusedIdx = idx + 1;
        syncRenderedCardStates();
        const c = $$('#cullGrid .cull-card')[focusedIdx];
        if (c) c.scrollIntoView({ block: 'nearest' });
      }
    }
  }

  const EMPTY_HTML = `
    <div class="empty-drop-inner">
      <svg class="empty-svg" width="52" height="52" viewBox="0 0 56 56" fill="none"><path d="M6 16a4 4 0 0 1 4-4h11l4 5h21a4 4 0 0 1 4 4v21a4 4 0 0 1-4 4H10a4 4 0 0 1-4-4z" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/><path d="M28 24v14M21 31h14" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>
      <h2>날것 이미지 폴더를 끌어다 놓으세요</h2>
      <p>색감을 빼고 얼굴·눈·데포르메를 분석하거나, 오토세이버 보관함처럼 셀렉 현황·나란히 1:1 비교로 채택·B컷·탈락을 고르세요.</p>
      <div class="acts">
        <button class="btn btn-primary" onclick="document.getElementById('btnAddFolder').click()">폴더 선택…</button>
        <button class="btn" onclick="document.getElementById('btnAddFiles').click()">파일 선택…</button>
      </div>
    </div>
  `;

  function onFilesUpdated() {
    refreshCharBar();
    if (!APP.files || !APP.files.length) data = null;
    renderCurrent();
  }

  return {
    init,
    onEnter: onFilesUpdated,
    onFilesChanged: onFilesUpdated,
    markItem,
    setLabel,
    getState,
    stepLightbox,
    onKeyDown,
    onCompareKeyDown,
  };
})();
