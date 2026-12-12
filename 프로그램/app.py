"""보정 작업실 v2.0 — 얼굴 셀렉(내 안목 복사) · 색감/AI 보정 · NAI 찐빠보정 · 자르기 · 검수.
실행: python app.py   (또는 '보정 작업실 실행.bat')"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core
import imgserver
import updater

SETTINGS = os.path.join(HERE, '설정.json')
EDITS_FILE = os.path.join(HERE, 'edits.json')
LASTRUN_FILE = os.path.join(HERE, 'last_run.json')

APP_VERSION = updater.local_info().get('version', '2.0.0')
_NOA = dict(hair=dict(on=True, color='#673b30', strength=1.0, mode='pick', src_hue=25.0, src_tol=30.0),
            eyes=dict(on=True, color='#8fc4ca', strength=1.0))
_SHEP = dict(hair=dict(on=False, color='#2b2b33', strength=1.0, mode='all', src_hue=None, src_tol=30.0),
             eyes=dict(on=True, color='#4884cf', strength=1.0))
PREV_W = 1600
FOLDER_FX_KEYS = (
    'erase', 'nose', 'nose_amt', 'nose_sens',
    'head', 'head_amt', 'head_top', 'head_fill',
    'widen', 'widen_amt', 'widen_split', 'widen_l', 'widen_r', 'bg_fill_mode',
    'bg', 'bg_blur', 'bg_desat',
    'faceshape', 'face_w', 'face_jaw', 'face_gap', 'face_eye', 'face_mid',
    'neck', 'neck_amt',
)
DEFAULT_COLORS = {'노아': _NOA, '노이': _NOA, '셰퍼드': _SHEP, '하운드': _SHEP}


def _log_error(where, e):
    try:
        with open(os.path.join(HERE, '오류.log'), 'a', encoding='utf-8') as f:
            f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {where}: {e}\n{traceback.format_exc()}")
    except Exception:
        pass


def _read_json(path, default):
    try:
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        pass
    return default


def _write_json_atomic(path, data):
    try:
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except Exception as e:
        _log_error(f'저장({os.path.basename(path)})', e)


def _ai_ok():
    try:
        import ai
        return ai.available()
    except Exception:
        return False


class Api:
    def __init__(self):
        self._win = None
        self._srv = imgserver.ImageServer()
        self._srv.start()
        self._engine = core.Engine()
        self._sources = []          # [{id, path, name, files, on, virtual?}]
        self._next_id = 1
        self._prev = OrderedDict()  # path -> cache dict (max 6)
        self._crop_cache = OrderedDict()  # path -> {W, H, face} (max 60)
        self._cancel = threading.Event()
        self._cull_cancel = threading.Event()
        self._running = False
        self._culling = False
        self._nai_busy = False
        self._nai_cands = OrderedDict()  # cand_id -> {path, image, seed, mode, model, crop_box}
        self._liq_cands = OrderedDict()  # cand_id -> {path, arr}
        self._cull_move_log = []         # [[orig_path, moved_path], ...]
        self._lock = threading.Lock()
        self._prev_lock = threading.Lock()
        self._write_locks = {
            SETTINGS: threading.Lock(),
            EDITS_FILE: threading.Lock(),
            LASTRUN_FILE: threading.Lock(),
        }
        self._save_timers = {}

        # 설정 로드 + v1.9.9 설정.json 자동 분리 마이그레이션
        self._settings = _read_json(SETTINGS, {})
        self._edits = _read_json(EDITS_FILE, {})
        self._last_run = _read_json(LASTRUN_FILE, {})

        migrated = False
        if 'per' in self._settings:
            old_per = self._settings.pop('per') or {}
            if old_per and not self._edits.get('per'):
                self._edits['per'] = old_per
                _write_json_atomic(EDITS_FILE, self._edits)
            migrated = True
        if 'last_run' in self._settings:
            old_lr = self._settings.pop('last_run') or {}
            if old_lr and not self._last_run:
                self._last_run = old_lr
                _write_json_atomic(LASTRUN_FILE, self._last_run)
            migrated = True
        self._edits.setdefault('per', {})
        self._edits.setdefault('crop_ov', {})
        self._edits.setdefault('excluded', [])
        if migrated:
            _write_json_atomic(SETTINGS, self._settings)

        # GPU 크래시 자동 안전 폴백
        import gpu
        self._gpu_notice = None
        if gpu.crashed_last_time():
            if self._settings.get('use_gpu', True):
                self._settings['use_gpu'] = False
                self._write_settings()
                self._gpu_notice = '지난번에 그래픽카드로 작업하다 프로그램이 꺼져서 CPU 모드로 전환했어요. 왼쪽 아래에서 다시 켤 수 있어요.'
            gpu.unmark()
        gpu.USE = bool(self._settings.get('use_gpu', True))

        try:
            import ai
            ai.ensure_models(background=True)
        except Exception:
            pass

        if 'preset_fx' not in self._settings:
            last = self._settings.get('last') or {}
            pn, lfx = last.get('preset'), last.get('fx') or {}
            pf = {}
            if pn and pn in self._settings.get('user_presets', {}) and lfx:
                pf[pn] = {k: lfx[k] for k in FOLDER_FX_KEYS if k in lfx}
            self._settings['preset_fx'] = pf
            self._write_settings()

        self._max = False
        self._pgen = 0

    # ---------------------------------------------------------- 디바운스 원자적 저장
    def _schedule_write(self, path, data, delay=0.25):
        def flush():
            with self._write_locks[path]:
                _write_json_atomic(path, data)
        old = self._save_timers.get(path)
        if old is not None:
            old.cancel()
        if delay <= 0:
            flush()
        else:
            t = threading.Timer(delay, flush)
            t.daemon = True
            self._save_timers[path] = t
            t.start()

    def _write_settings(self, immediate=False):
        self._schedule_write(SETTINGS, self._settings, 0.0 if immediate else 0.25)

    def _write_edits(self, immediate=False):
        self._schedule_write(EDITS_FILE, self._edits, 0.0 if immediate else 0.25)

    def _write_last_run(self):
        self._schedule_write(LASTRUN_FILE, self._last_run, 0.0)

    def flush_all(self):
        for p, t in list(self._save_timers.items()):
            try:
                t.cancel()
            except Exception:
                pass
        with self._write_locks[SETTINGS]:
            _write_json_atomic(SETTINGS, self._settings)
        with self._write_locks[EDITS_FILE]:
            _write_json_atomic(EDITS_FILE, self._edits)

    # ---------------------------------------------------------- 상태
    def get_state(self):
        s = self._settings
        import nai
        try:
            import selector
            cull_st = selector.status()
        except Exception:
            cull_st = dict(ok=False, profile_ok=False)
        return dict(
            version=APP_VERSION,
            img_base=self._srv.base_url(),
            img_tok=self._srv.token,
            sources=self._sources_view(),
            presets={k: core.clean_params(v) for k, v in core.PRESETS.items()},
            user_presets={k: core.clean_params(v) for k, v in s.get('user_presets', {}).items()},
            preset_fx=s.get('preset_fx', {}),
            last=s.get('last', {}),
            colors=s.get('colors', DEFAULT_COLORS),
            use_gpu=bool(s.get('use_gpu', True)),
            gpu_notice=self._gpu_notice,
            per_keys=sorted((self._edits.get('per') or {}).keys()),
            crop_ov=self._edits.get('crop_ov') or {},
            excluded=self._edits.get('excluded') or [],
            cull=cull_st,
            char_deforms=s.get('char_deforms', {}),
            nai=dict(has_key=nai.has_key(), models=nai.MODELS, default_uc=nai.DEFAULT_UC),
            has_review=bool((self._last_run or {}).get('items')),
            review_warn=sum(1 for it in (self._last_run or {}).get('items', []) if it.get('warn') and os.path.exists(it.get('dst', ''))),
        )

    def set_gpu(self, on):
        import gpu, head
        if self._running or self._culling:
            return dict(ok=False, why='작업이 끝난 뒤에 바꿀 수 있어요')
        self._settings['use_gpu'] = bool(on)
        self._write_settings(immediate=True)
        gpu.USE = bool(on)
        self._engine.reset_device()
        try:
            head.reset_sessions()
        except Exception:
            pass
        return dict(ok=True, device=self.device())

    def per_get(self, path):
        return (self._edits.get('per') or {}).get(path)

    def per_set(self, path, data):
        d = self._edits.setdefault('per', {})
        if data and 'd' in data:
            data = dict(data)
            data['d'] = {k: float(v) for k, v in (data.get('d') or {}).items() if abs(float(v or 0)) > 1e-6}
            if not data['d']:
                data.pop('d')
        if data and any(data.get(k) for k in ('pins', 'push', 'erase', 'fix', 'off', 'widen_off', 'sh', 'head_c', 'eyes', 'hair_pts', 'd')):
            d[path] = data
        else:
            d.pop(path, None)
        self._write_edits()
        return sorted(d.keys())

    def per_list(self):
        return sorted((self._edits.get('per') or {}).keys())

    def crop_ov_set(self, overrides):
        self._edits['crop_ov'] = dict(overrides or {})
        self._write_edits()
        return True

    def set_excluded(self, paths):
        self._edits['excluded'] = sorted(set(paths or []))
        self._write_edits()
        return self._edits['excluded']

    def save_last(self, data):
        self._settings['last'] = data
        self._write_settings()

    def save_preset(self, name, params, fx=None):
        name = (name or '').strip()
        if not name:
            return False
        self._settings.setdefault('user_presets', {})[name] = core.clean_params(params)
        if isinstance(fx, dict):
            self._settings.setdefault('preset_fx', {})[name] = fx
        self._write_settings(immediate=True)
        return True

    def delete_preset(self, name):
        self._settings.get('user_presets', {}).pop(name, None)
        self._settings.get('preset_fx', {}).pop(name, None)
        self._write_settings(immediate=True)
        return True

    def device(self):
        try:
            return self._engine.upscaler().device
        except Exception as e:
            return f'사용 불가 ({e})'

    # ---------------------------------------------------------- 소스 관리
    def _excluded_set(self):
        return set(self._edits.get('excluded') or [])

    def _sources_view(self):
        fc = self._settings.get('folder_cfg', {})
        excl = self._excluded_set()
        out = []
        for s in self._sources:
            active_n = sum(1 for f in s['files'] if f not in excl)
            out.append(dict(
                id=s['id'],
                path=s['path'],
                name=s['name'],
                count=len(s['files']),
                active_count=active_n,
                on=s['on'],
                is_file=os.path.isfile(s['path']),
                virtual=bool(s.get('virtual')),
                cfg=fc.get(s['path']),
            ))
        return out

    def set_folder_cfg(self, sid, cfg):
        fc = self._settings.setdefault('folder_cfg', {})
        for src in self._sources:
            if src['id'] == sid:
                if cfg:
                    fc[src['path']] = cfg
                else:
                    fc.pop(src['path'], None)
        self._write_settings()
        return self._sources_view()

    def add_paths(self, paths, recursive=True):
        for p in paths or []:
            p = os.path.normpath(p)
            if not os.path.exists(p) or any(s['path'] == p and not s.get('virtual') for s in self._sources):
                continue
            files = core.list_images(p, recursive)
            if not files:
                continue
            self._sources.append(dict(id=self._next_id, path=p, name=os.path.basename(p) or p, files=files, on=True))
            self._next_id += 1
        return self._sources_view()

    def rescan(self, recursive=True):
        for s in self._sources:
            if s.get('virtual'):
                s['files'] = [f for f in s['files'] if os.path.exists(f)]
            else:
                s['files'] = core.list_images(s['path'], recursive)
        return self._sources_view()

    def pick_folder(self, recursive=True):
        import webview
        r = self._win.create_file_dialog(webview.FileDialog.FOLDER, allow_multiple=True)
        return self.add_paths(list(r) if r else [], recursive)

    def pick_files(self, recursive=True):
        import webview
        r = self._win.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True,
                                         file_types=('이미지 (*.webp;*.png;*.jpg;*.jpeg)',))
        return self.add_paths(list(r) if r else [], recursive)

    def pick_out_dir(self):
        import webview
        r = self._win.create_file_dialog(webview.FileDialog.FOLDER)
        return r[0] if r else None

    def remove_source(self, sid):
        self._sources = [s for s in self._sources if s['id'] != sid]
        return self._sources_view()

    def toggle_source(self, sid, on):
        for s in self._sources:
            if s['id'] == sid:
                s['on'] = bool(on)
        return self._sources_view()

    def list_files(self, sid=None):
        """sid가 지정되면 해당 소스, None이면 켜진 모든 소스의 파일 목록 반환 (HTTP 썸네일 URL 포함)."""
        excl = self._excluded_set()
        per = self._edits.get('per') or {}
        crop_ov = self._edits.get('crop_ov') or {}
        out = []
        seen = set()
        srcs = [s for s in self._sources if (s['id'] == sid if sid is not None else s['on'])]
        for s in srcs:
            root = s['path'] if os.path.isdir(s['path']) else os.path.dirname(s['path'])
            for f in s['files']:
                if f in seen:
                    continue
                seen.add(f)
                try:
                    rel = os.path.relpath(f, root)
                except Exception:
                    rel = os.path.basename(f)
                out.append(dict(
                    path=f,
                    name=os.path.basename(f),
                    rel=rel,
                    sid=s['id'],
                    thumb=self._srv.url_thumb(f, 220),
                    raw=self._srv.url_raw(f, 1600),
                    excluded=(f in excl),
                    edited=(f in per),
                    adj=(f in crop_ov),
                ))
        return out

    def suggest_version(self, recursive=True):
        roots = []
        for s in self._sources:
            if not s['on']:
                continue
            if s.get('virtual'):
                roots.extend(s.get('files') or [])
            else:
                roots.append(s['path'])
        return core.next_version(roots, recursive) if roots else '1.0.0'

    def thumb(self, path):
        return self._srv.url_thumb(path, 240)

    def raw_url(self, path, maxw=1600):
        return self._srv.url_raw(path, maxw)

    # ---------------------------------------------------------- 색 스포이드 · 캐릭터
    def pick_hue(self, path, fx_, fy_):
        with self._prev_lock:
            c = self._prev.get(path)
        if not c:
            return None
        import recolor
        h, w = c['rgb'].shape[:2]
        x, y = int(np.clip(fx_ * w, 0, w - 1)), int(np.clip(fy_ * h, 0, h - 1))
        r = max(2, w // 300)
        patch = c['rgb'][max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        H = recolor.hsv(patch.reshape(-1, 1, 3)).reshape(-1, 3)
        H = H[H[:, 1] > 0.12] if (H[:, 1] > 0.12).any() else H
        ang = np.deg2rad(H[:, 0])
        hue = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)
        rgbm = np.median(patch.reshape(-1, 3), 0)
        return dict(hue=hue, hex='#%02x%02x%02x' % tuple(int(v * 255 + 0.5) for v in rgbm))

    def who(self, path, names):
        import recolor
        return recolor.character_of(path, names)

    def save_colors(self, colors):
        self._settings['colors'] = colors
        self._write_settings()
        return True

    # ---------------------------------------------------------- 업데이트
    def check_update(self):
        return updater.check()

    def apply_update(self):
        if self._running or self._culling:
            return dict(ok=False, error='작업 중에는 업데이트할 수 없어요')
        def run():
            r = updater.apply(lambda m: self._push('onUpdateProgress', m))
            self._push('onUpdateDone', r)
        threading.Thread(target=run, daemon=True).start()
        return dict(ok=True)

    def restart_app(self):
        _note_close('업데이트 후 다시 켜기')
        self.flush_all()
        try:
            import gpu
            gpu.unmark()
            updater.restart()
        finally:
            threading.Thread(target=self._win.destroy, daemon=True).start()

    def head_status(self):
        return dict(ok=core.head_available())

    def nose_status(self):
        ok = core.nose_available()
        return dict(ok=ok, why=None if ok else core._NOSE_ERR)

    # ---------------------------------------------------------- ① 2갈래 얼굴 셀렉 (내 안목 복사)
    def cull_status(self):
        import selector
        return selector.status()

    def cull_detect_chars(self):
        """켜진 소스의 파일에서 캐릭터 목록을 뽑고, 저장된 값 또는 프롬프트 기반 자동 추론 풀을 반환."""
        import selector
        saved = self._settings.get('char_deforms') or {}
        by_ch = {}
        for s in self._sources:
            if not s['on']:
                continue
            for f in s['files']:
                ch = selector.char_group_key(f)
                if ch not in by_ch:
                    by_ch[ch] = dict(char=ch, count=0, sample=f)
                by_ch[ch]['count'] += 1
        out = []
        for ch, info in sorted(by_ch.items(), key=lambda kv: (-kv[1]['count'], kv[0]))[:24]:
            inf = selector.infer_char_bucket(ch, info['sample'])
            sv = saved.get(ch)
            eff = sv if (sv and sv != 'auto') else inf
            out.append(dict(char=ch, count=info['count'], saved=sv or 'auto', inferred=inf, effective=eff))
        return out

    def cull_set_char_deform(self, char_name, bucket):
        d = self._settings.setdefault('char_deforms', {})
        if not bucket or bucket == 'auto':
            d.pop(char_name, None)
        else:
            d[char_name] = bucket
        self._write_settings()
        return dict(ok=True, char_deforms=d)

    def cull_analyze(self, mode='group', use_aes=False, paths=None, deform_preset='auto', ref_paths=None, char_deforms=None):
        """켜진 소스의 이미지들을 2갈래('group' | 'set') + 캐릭터별 8단계 데포르메 + 기준 얼굴 비교로 분석."""
        if self._culling:
            return dict(ok=False, why='이미 분석 중이에요')
        import selector
        if not selector.available():
            return dict(ok=False, why='얼굴 셀렉 AI 모델(anime_face.onnx, dinov2_small.onnx)이 없어요')
        if paths:
            files = [p for p in paths if os.path.isfile(p)]
        else:
            # 분석 시작 전 실제 디스크 파일 목록 동기화 (이미 _탈락으로 이동·삭제된 유령 경로 차단)
            self.rescan(True)
            seen = set()
            files = []
            for s in self._sources:
                if s['on']:
                    for f in s['files']:
                        if f not in seen and os.path.isfile(f):
                            seen.add(f)
                            files.append(f)
        if not files:
            return dict(ok=False, why='분석할 이미지가 없어요')

        merged_cd = dict(self._settings.get('char_deforms') or {})
        if isinstance(char_deforms, dict):
            merged_cd.update(char_deforms)

        self._cull_cancel.clear()
        self._culling = True

        def work():
            last_t = [0.0]
            def prog(done, total, name):
                now = time.time()
                if now - last_t[0] > 0.18 or done == total:
                    last_t[0] = now
                    self._push('onCullProgress', dict(done=done, total=total, name=name))
            try:
                self._push('onCullProgress', dict(done=0, total=len(files), name='준비 중…'))
                res = selector.analyze_batch(
                    files, mode=mode, use_aes=bool(use_aes),
                    deform_preset=deform_preset or 'auto',
                    char_deforms=merged_cd,
                    ref_paths=ref_paths or [],
                    progress=prog, cancel=self._cull_cancel,
                )
                # 각 항목에 고속 HTTP 얼굴 크롭·썸네일 URL 부착
                def enrich(it):
                    it['face_url'] = self._srv.url_face(it['path'], it.get('face_box'), 320)
                    it['thumb_url'] = self._srv.url_thumb(it['path'], 440)
                    it['raw_url'] = self._srv.url_raw(it['path'], 1600)
                if mode == 'group':
                    for g in res.get('groups', []):
                        for it in g['items']:
                            enrich(it)
                else:
                    for it in res.get('items', []):
                        enrich(it)
                res['cancelled'] = self._cull_cancel.is_set()
                res['feedback'] = selector.status()['feedback']
                self._push('onCullDone', res)
            except Exception as e:
                _log_error('얼굴 셀렉 분석', e)
                self._push('onCullDone', dict(error=str(e)))
            finally:
                self._culling = False

        threading.Thread(target=work, daemon=True, name='CullWorker').start()
        return dict(ok=True, total=len(files))

    def cull_cancel(self):
        self._cull_cancel.set()
        return True

    def cull_feedback(self, path, label):
        """유저 합격('good') / 못생김 탈락('bad') / 취소(None) 기록 → 안목 실시간 학습."""
        import selector
        fb = selector.record_feedback(path, label)
        return dict(ok=True, feedback=fb)

    def cull_save_session(self, picks_list, rejects_list, bcuts_list=None):
        """셀렉 A컷/B컷/탈락 상태를 디스크(edits.json)에 자동 저장해 재시작해도 100% 복구."""
        self._edits['cull_picks'] = list(picks_list or [])
        self._edits['cull_bcuts'] = list(bcuts_list or [])
        self._edits['cull_rejects'] = list(rejects_list or [])
        self._write_edits()
        return True

    def cull_load_session(self):
        return dict(
            picks=list(self._edits.get('cull_picks') or []),
            bcuts=list(self._edits.get('cull_bcuts') or []),
            rejects=list(self._edits.get('cull_rejects') or []),
        )

    def cull_rebuild_profile(self):
        """7~12월 '이미지\\업로드용' 기준으로 안목 프로필 재학습."""
        if self._culling or self._running:
            return dict(ok=False, why='다른 작업이 끝난 뒤 실행해 주세요')
        self._culling = True

        def work():
            def prog(done, total, kept, sec):
                self._push('onCullProfileProgress', dict(done=done, total=total, kept=kept, elapsed=round(sec, 1)))
            try:
                st = __import__('selector').build_taste_profile(progress=prog, sample_aes=100)
                self._push('onCullProfileDone', dict(ok=True, stats=st, status=__import__('selector').status()))
            except Exception as e:
                _log_error('안목 프로필 학습', e)
                self._push('onCullProfileDone', dict(ok=False, error=str(e)))
            finally:
                self._culling = False

        threading.Thread(target=work, daemon=True).start()
        return dict(ok=True)

    def cull_pass_to_retouch(self, kept_paths, rejected_paths=None):
        """셀렉 통과 파일만 활성화 (탈락 파일은 제외 목록에 반영)."""
        excl = set(self._edits.get('excluded') or [])
        for p in (kept_paths or []):
            excl.discard(p)
        for p in (rejected_paths or []):
            excl.add(p)
        self._edits['excluded'] = sorted(excl)
        self._write_edits(immediate=True)
        return dict(ok=True, kept=len(kept_paths or []), excluded=len(excl), sources=self._sources_view())

    def cull_move_rejected(self, paths, folder_name='_탈락'):
        """선택한 파일들을 각 폴더 안의 하위 폴더('_탈락' 또는 '_B컷')로 안전 이동 (실행취소 가능)."""
        if self._culling:
            return dict(ok=False, why='분석이 끝난 뒤에 이동해 주세요')
        sub = (folder_name or '_탈락').strip().replace('/', '').replace('\\', '')
        if not sub or sub in ('.', '..'):
            sub = '_탈락'
        moved, errors = [], []
        for p in (paths or []):
            if not os.path.isfile(p):
                continue
            d, name = os.path.split(p)
            dst_dir = os.path.join(d, sub)
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, name)
            if os.path.exists(dst):
                stem, ext = os.path.splitext(name)
                k = 2
                while os.path.exists(os.path.join(dst_dir, f'{stem} ({k}){ext}')):
                    k += 1
                dst = os.path.join(dst_dir, f'{stem} ({k}){ext}')
            try:
                shutil.move(p, dst)
                moved.append([p, dst])
            except Exception as e:
                errors.append(f'{name}: {e}')
        if moved:
            self._cull_move_log.append(moved)
            excl = set(self._edits.get('excluded') or [])
            for old, _ in moved:
                excl.discard(old)
            self._edits['excluded'] = sorted(excl)
            self._write_edits()
            self._srv.invalidate_disk()
        return dict(
            ok=True,
            moved=len(moved),
            folder=sub,
            moved_paths=[old for old, _ in moved],
            errors=errors,
            can_undo=bool(self._cull_move_log),
            sources=self.rescan(True),
        )

    def cull_undo_move(self):
        if not self._cull_move_log:
            return dict(ok=False, why='되돌릴 이동 기록이 없어요')
        pairs = self._cull_move_log.pop()
        restored, errors = 0, []
        for old, new in reversed(pairs):
            try:
                if os.path.exists(new) and not os.path.exists(old):
                    shutil.move(new, old)
                    restored += 1
            except Exception as e:
                errors.append(str(e))
        return dict(ok=True, restored=restored, errors=errors, can_undo=bool(self._cull_move_log), sources=self.rescan(True))

    def cull_export_reroll(self, items):
        """재생성 권장 목록(.txt)을 첫 번째 파일 폴더에 저장."""
        if not items:
            return dict(ok=False, why='내보낼 항목이 없어요')
        first_p = items[0].get('path', '')
        out_dir = os.path.dirname(first_p) if first_p else HERE
        out_path = os.path.join(out_dir, f'재생성_목록_{time.strftime("%Y%m%d_%H%M")}.txt')
        lines = [f'# 얼굴 품질 재생성 권장 목록 ({len(items)}장) — {time.strftime("%Y-%m-%d %H:%M")}', '']
        for it in items:
            rs = ', '.join(it.get('reasons') or [])
            lines.append(f"- {it.get('name', '')}  [점수 {it.get('score', '?')}]  {rs}")
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        return dict(ok=True, path=out_path, dir=out_dir)

    def cull_export_folders(self, picks, bcuts, rejects, opts=None):
        """채택/B컷/탈락을 _셀렉/(채택|B컷|탈락)/(캐릭터명)/ 폴더로 복사 또는 이동."""
        if self._culling:
            return dict(ok=False, why='분석이 끝난 뒤에 실행해 주세요')
        import selector
        opts = opts or {}
        inc_pick = opts.get('include_pick', True)
        inc_hold = opts.get('include_hold', True)
        inc_rej = opts.get('include_reject', False)
        by_char = opts.get('by_char', True)
        move_mode = (opts.get('mode') == 'move')

        buckets = []
        if inc_pick:
            buckets.append(('채택', list(picks or [])))
        if inc_hold:
            buckets.append(('B컷', list(bcuts or [])))
        if inc_rej:
            buckets.append(('탈락', list(rejects or [])))

        saved, skipped, errors = 0, 0, []
        moved_pairs = []
        out_roots = set()

        for label_dir, paths in buckets:
            for p in paths:
                if not os.path.isfile(p):
                    continue
                d, name = os.path.split(p)
                char_name = selector.char_group_key(p) if by_char else ''
                parts = [d, '_셀렉', label_dir]
                if by_char and char_name and char_name != '기타':
                    safe_ch = ''.join(ch for ch in char_name if ch not in '\\/:*?"<>|').strip()
                    if safe_ch:
                        parts.append(safe_ch)
                dst_dir = os.path.join(*parts)
                os.makedirs(dst_dir, exist_ok=True)
                out_roots.add(os.path.join(d, '_셀렉'))
                dst = os.path.join(dst_dir, name)
                try:
                    src_size = os.path.getsize(p)
                    if os.path.exists(dst):
                        if os.path.getsize(dst) == src_size:
                            if move_mode:
                                os.remove(p)
                            skipped += 1
                            continue
                        stem, ext = os.path.splitext(name)
                        k = 2
                        while os.path.exists(os.path.join(dst_dir, f'{stem} ({k}){ext}')):
                            k += 1
                        dst = os.path.join(dst_dir, f'{stem} ({k}){ext}')
                    if move_mode:
                        shutil.move(p, dst)
                        moved_pairs.append([p, dst])
                    else:
                        shutil.copy2(p, dst)
                    saved += 1
                except Exception as e:
                    errors.append(f'{name}: {e}')

        if moved_pairs:
            self._cull_move_log.append(moved_pairs)
            excl = set(self._edits.get('excluded') or [])
            for old, _ in moved_pairs:
                excl.discard(old)
            self._edits['excluded'] = sorted(excl)
            self._write_edits()
            self._srv.invalidate_disk()

        first_dir = sorted(out_roots)[0] if out_roots else HERE
        return dict(
            ok=True,
            saved=saved,
            skipped=skipped,
            errors=errors,
            moved=move_mode,
            moved_paths=[old for old, _ in moved_pairs],
            can_undo=bool(self._cull_move_log),
            dir=first_dir,
            sources=self.rescan(True) if moved_pairs else None,
        )

    # ---------------------------------------------------------- NAI API 찐빠보정 (부분 인페인트 / i2i)
    def nai_status(self):
        import nai
        return dict(has_key=nai.has_key(), models=nai.MODELS, default_uc=nai.DEFAULT_UC)

    def nai_save_key(self, key):
        import nai
        nai.save_key(key)
        return dict(ok=True, has_key=nai.has_key())

    def nai_test(self, key=None):
        import nai
        return nai.test_connection(key)

    def nai_meta(self, path):
        import nai
        return nai.extract_meta(path)

    def nai_generate(self, req):
        """req: {path, prompt, uc, strokes, model_id, strength, scale, steps, seed, crop_mode, sampler}"""
        if self._nai_busy:
            return dict(ok=False, why='이미 NAI 수정이 진행 중이에요')
        import nai
        if not nai.has_key():
            return dict(ok=False, why='먼저 NAI API 토큰을 설정해 주세요')
        path = req.get('path')
        if not path or not os.path.isfile(path):
            return dict(ok=False, why='대상 이미지를 찾을 수 없어요')

        self._nai_busy = True

        def work():
            try:
                res = nai.run_fix(
                    image_path=path,
                    prompt=req.get('prompt', ''),
                    uc=req.get('uc', ''),
                    char_prompts=req.get('char_prompts') or [],
                    strokes=req.get('strokes') or [],
                    model_id=req.get('model_id') or 'nai-diffusion-4-5-full',
                    strength=float(req.get('strength', 0.65)),
                    scale=float(req.get('scale', 5.0)),
                    steps=int(req.get('steps', 28)),
                    seed=req.get('seed'),
                    crop_mode=bool(req.get('crop_mode', True)),
                    sampler=req.get('sampler') or 'k_euler_ancestral',
                )
                cid = f'nai_{int(time.time() * 1000) & 0xFFFFFFF}'
                self._nai_cands[cid] = dict(path=path, image=res['image'], seed=res['seed'], mode=res['mode'], model=res['model'])
                while len(self._nai_cands) > 12:
                    self._nai_cands.popitem(last=False)
                url = self._srv.put_pil(cid, res['image'], fmt='JPEG', quality=92)
                self._push('onNaiDone', dict(
                    ok=True,
                    cand_id=cid,
                    url=url,
                    seed=res['seed'],
                    mode=res['mode'],
                    model=res['model'],
                    size=list(res['size']),
                    crop_box=list(res['crop_box']),
                ))
            except Exception as e:
                _log_error('NAI 찐빠보정', e)
                self._push('onNaiDone', dict(ok=False, error=str(e)))
            finally:
                self._nai_busy = False

        threading.Thread(target=work, daemon=True, name='NaiWorker').start()
        return dict(ok=True)

    def nai_apply(self, cand_id):
        """선택한 NAI 수정본을 원본 파일에 저장 (이전\\찐빠보정에 백업)."""
        import nai
        cand = self._nai_cands.get(cand_id)
        if not cand:
            return dict(ok=False, why='적용할 수정본이 만료됐어요. 다시 생성해 주세요.')
        try:
            bk = nai.save_fixed(cand['path'], cand['image'])
            p = cand['path']
            with self._prev_lock:
                self._prev.pop(p, None)
                self._crop_cache.pop(p, None)
            self._srv.invalidate_disk()
            return dict(
                ok=True,
                path=p,
                backup=bk,
                raw_url=self._srv.url_raw(p, 1600),
                thumb_url=self._srv.url_thumb(p, 220),
            )
        except Exception as e:
            _log_error('NAI 적용 저장', e)
            return dict(ok=False, why=str(e))

    # ---------------------------------------------------------- ②-b 포토샵 픽셀 유동화 (Liquify + 광택지우개 + 배경보호 + NAI 배경메우기)
    def liquify_preview(self, path, ops, opts=None):
        """배경 보호(캐릭터만 변형) + 로컬 LaMa 또는 NAI API 빈 배경 메우기 실제 결과를 미리보기 생성."""
        import touch
        opts = opts or {}
        if not path or not os.path.isfile(path):
            return dict(ok=False, why='대상 이미지를 찾을 수 없어요')
        if not ops:
            return dict(ok=False, why='변경된 내용이 없어요')
        char_only = bool(opts.get('char_only', True))
        fill_mode = str(opts.get('fill_mode') or 'lama')
        nai_model = str(opts.get('nai_model') or 'nai-diffusion-4-5-full')
        try:
            with Image.open(path) as raw_im:
                im = ImageOps.exif_transpose(raw_im)
                has_alpha = im.mode == 'RGBA'
                arr = np.asarray(im.convert('RGBA' if has_alpha else 'RGB'))
            out_arr = touch.liquify_apply_rgb(
                arr,
                ops,
                char_only=char_only,
                fill_mode=fill_mode,
                image_path=path,
                nai_model=nai_model,
            )
            cid = f'liq_{int(time.time() * 1000)}'
            self._liq_cands[cid] = dict(path=path, arr=out_arr)
            while len(self._liq_cands) > 4:
                self._liq_cands.popitem(last=False)
            prev_im = Image.fromarray(out_arr[:, :, :3] if out_arr.shape[2] == 4 else out_arr)
            if prev_im.size[0] > 1600:
                prev_im = prev_im.resize((1600, max(1, round(prev_im.size[1] * 1600 / prev_im.size[0]))), Image.LANCZOS)
            url = self._srv.put_pil('liq', prev_im, fmt='JPEG', quality=91)
            return dict(ok=True, cand_id=cid, url=url, fill_mode=fill_mode, char_only=char_only)
        except Exception as e:
            _log_error('픽셀 유동화 배경보호 미리보기', e)
            return dict(ok=False, why=str(e))

    def liquify_apply(self, path, ops, opts=None):
        """포토샵 픽셀 유동화(+광택지우개+배경보호) 연산을 원본 해상도에 저장 (이전\\픽셀유동화 백업 + 메타데이터 유지)."""
        import touch
        opts = opts or {}
        if not path or not os.path.isfile(path):
            return dict(ok=False, why='대상 이미지를 찾을 수 없어요')
        cand_id = opts.get('cand_id')
        cand = self._liq_cands.get(cand_id) if cand_id else None
        pre_arr = cand['arr'] if (cand and cand.get('path') == path) else None
        if not ops and pre_arr is None:
            return dict(ok=False, why='변경된 내용이 없어요')
        char_only = bool(opts.get('char_only', False))
        fill_mode = str(opts.get('fill_mode') or 'lama')
        nai_model = str(opts.get('nai_model') or 'nai-diffusion-4-5-full')
        try:
            bk = touch.liquify_save_file(
                path,
                ops,
                char_only=char_only,
                fill_mode=fill_mode,
                nai_model=nai_model,
                precomputed_arr=pre_arr,
            )
            if cand_id:
                self._liq_cands.pop(cand_id, None)
            with self._prev_lock:
                self._prev.pop(path, None)
                self._crop_cache.pop(path, None)
            self._srv.invalidate_disk()
            return dict(
                ok=True,
                path=path,
                backup=bk,
                raw_url=self._srv.url_raw(path, 1600),
                thumb_url=self._srv.url_thumb(path, 220),
            )
        except Exception as e:
            _log_error('픽셀 유동화 저장', e)
            return dict(ok=False, why=str(e))

    # ---------------------------------------------------------- ② 보정 미리보기
    def preview(self, path, params, maxw=1600, want_before=False, fx=None, quality='full'):
        import head as _hmod, cv2 as _cvr
        if any((fx or {}).get(k) for k in ('erase', 'nose', 'head', 'widen', 'neck', 'faceshape', 'bg')):
            self._pgen += 1
        gen = self._pgen
        try:
            with self._prev_lock:
                try:
                    _fst = os.stat(path)
                    _sig = (_fst.st_mtime_ns, _fst.st_size)
                except OSError:
                    _sig = None
                if path not in self._prev or self._prev[path].get('sig') != _sig:
                    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
                    W, H = im.size
                    if W > PREV_W:
                        im = im.resize((PREV_W, round(H * PREV_W / W)), Image.LANCZOS)
                    while len(self._prev) >= 6:
                        self._prev.popitem(last=False)
                    self._prev[path] = dict(
                        sig=_sig,
                        rgb=np.asarray(im, np.float32) / 255.0,
                        before=self._srv.url_raw(path, PREV_W),
                        size=(W, H),
                        im=im,
                        geo=OrderedDict(),
                    )
                else:
                    self._prev.move_to_end(path)
                c = self._prev[path]

                fx = fx or {}
                geo_on = any(fx.get(k) for k in ('nose', 'head', 'widen', 'neck', 'faceshape', 'bg')) or bool(fx.get('colors'))
                fast = quality == 'fast' and geo_on
                erase = bool(fx.get('erase')) and core.head_available()
                if erase:
                    fast = False
                gkey = json.dumps({k: v for k, v in fx.items() if k != 'show_mask'}, sort_keys=True, ensure_ascii=False, default=str) + ('|fast' if fast else '|full')
                c_full = c
                hit = c['geo'].get(gkey)
                if hit is None and erase:
                    if 'erased' not in c:
                        if 'alpha' not in c:
                            c['alpha'] = _hmod.segment((c['rgb'] * 255 + 0.5).astype(np.uint8))
                        c['erased'] = _hmod.remove_person(c['rgb'], c['alpha'])
                    er = c['erased']
                    hit = (c['rgb'] if er is None else er, None, None, None, None, 'erase_full' if er is None else 'erased', None, None, None, None)
                    c['geo'][gkey] = hit
                if hit is not None:
                    rgb, mask, color_mask, who, nose_info, head_info, shoulders, widen_warn, eyes_auto, head_center = hit
                else:
                    if fast or geo_on:
                        if 'L' not in c:
                            import face
                            c['L'] = face.landmarks(c['im'])
                        if 'alpha' not in c and core.head_available() and any(fx.get(k) for k in ('head', 'widen', 'neck', 'bg')):
                            c['alpha'] = _hmod.segment((c['rgb'] * 255 + 0.5).astype(np.uint8))
                    if fast:
                        if 'fast' not in c or (c['fast'].get('alpha') is None and c.get('alpha') is not None):
                            H0, W0 = c['rgb'].shape[:2]
                            fw = min(W0, 760)
                            fh_ = max(1, round(H0 * fw / W0))
                            r_ = fw / W0
                            im_s = c['im'].resize((fw, fh_), Image.BILINEAR)
                            c['fast'] = dict(
                                rgb=np.asarray(im_s, np.float32) / 255.0,
                                im=im_s,
                                size=c['size'],
                                L=(c['L'] * r_ if isinstance(c.get('L'), np.ndarray) else c.get('L')),
                                alpha=(_cvr.resize(c['alpha'], (fw, fh_), interpolation=_cvr.INTER_AREA) if c.get('alpha') is not None else None),
                            )
                        c = c['fast']
                    per = fx.get('per') or {}
                    import touch as _tc0
                    fx = _tc0.eff_fx(fx, per)
                    moves = any(fx.get(k) for k in ('head', 'widen', 'neck')) or bool(per)
                    if moves and c_full.get('alpha') is not None and 'plate' not in c_full:
                        _hmod.set_mode(None)
                        _hmod._mode.plate_quick = True
                        try:
                            c_full['plate'] = _hmod.make_plate(c_full['rgb'], c_full['alpha'])
                        finally:
                            _hmod._mode.plate_quick = False
                    pl, ph = c_full.get('plate') or (None, None)
                    if pl is not None and fast:
                        if 'plate' not in c:
                            H1, W1 = c['rgb'].shape[:2]
                            c['plate'] = (
                                _cvr.resize(pl, (W1, H1), interpolation=_cvr.INTER_AREA),
                                _cvr.resize(ph.astype(np.uint8), (W1, H1), interpolation=_cvr.INTER_NEAREST) > 0,
                            )
                        pl, ph = c['plate']
                    _hmod.set_mode('fast' if fast else 'preview', c.get('alpha'))
                    _hmod.set_plate(pl if moves else None, ph if moves else None)
                    if per.get('off'):
                        fx = dict(fx, nose=False, faceshape=False, neck=False, head=False, widen=False)
                    if per.get('widen_off'):
                        fx = dict(fx, widen=False)
                    try:
                        rgb = c['rgb']
                        nose_info, mask, color_mask, who, eyes_auto = None, None, None, None, None
                        colors = fx.get('colors') or {}
                        if colors and core.nose_available():
                            import recolor, face
                            who = recolor.character_of(path, list(colors))
                            prof = colors.get(who) if who else None
                            has_cloth = any(cc.get('on', True) for cc in (prof or {}).get('clothes') or [])
                            if prof and ((prof.get('hair') or {}).get('on') or (prof.get('eyes') or {}).get('on') or has_cloth):
                                if 'L' not in c:
                                    c['L'] = face.landmarks(c['im'])
                                wpx = float(c['rgb'].shape[1])
                                e_fix = [[float(v) * wpx for v in e[:3]] for e in (per.get('eyes') or []) if e] or None
                                h_pts = [(float(p[0]) * wpx, float(p[1]) * wpx, int(p[2])) for p in (per.get('hair_pts') or []) if p and len(p) >= 3] or None
                                import ai as _ai
                                ctx = None
                                if _ai.available():
                                    if 'ai' not in c_full:
                                        c_full['ai'] = _ai.Ctx(c_full['rgb'])
                                    ctx = c_full['ai']
                                if ctx is not None and (prof.get('hair') or {}).get('on'):
                                    hh, ww = c['rgb'].shape[:2]
                                    c_full['hair_auto'] = [[x_ / wpx, y_ / wpx, l_] for x_, y_, l_ in _ai.hair_points(ctx.eyes(ww, hh), c['L'], (ww, hh))]
                                if (prof.get('eyes') or {}).get('on'):
                                    if ctx is not None and ctx.eyes():
                                        eyes_auto = ctx.circles_n()
                                    elif c['L'] is not None:
                                        eyes_auto = [[x_ / wpx, y_ / wpx, r_ / wpx] for x_, y_, r_ in recolor.eye_guess(c['L'])]
                                if c['L'] is not None or ctx is not None or e_fix:
                                    al = None
                                    if ((prof.get('hair') or {}).get('on') or has_cloth) and core.head_available():
                                        import head
                                        if 'alpha' not in c:
                                            c['alpha'] = head.segment((c['rgb'] * 255 + 0.5).astype(np.uint8))
                                        al = c['alpha']
                                    elif (prof.get('hair') or {}).get('on') and ctx is None:
                                        prof = dict(prof, hair=dict(prof['hair'], on=False))
                                    rgb, ms = recolor.apply_profile(rgb, c['L'], prof, al, eyes_fix=e_fix, ai_ctx=ctx, hair_pts=h_pts)
                                    if ms:
                                        color_mask = np.max(np.stack([(m > 0.5).astype(np.float32) for m in ms.values()]), 0)
                        if fx.get('nose') and core.nose_available():
                            import nose, face
                            if 'L' not in c:
                                c['L'] = face.landmarks(c['im'])
                            if c['L'] is None:
                                nose_info = 'noface'
                            else:
                                rgb, mask, n = nose.remove_shine(rgb, c['L'], float(fx.get('nose_amt', 1)), float(fx.get('nose_sens', 1)))
                                nose_info = f'fixed:{n}' if mask is not None else 'none'
                        head_info, shoulders, widen_warn, head_center = None, None, None, None
                        use_nai_bg = bool(fx.get('use_nai_bg')) and (not fast)
                        nai_model_bg = str(fx.get('nai_model') or 'nai-diffusion-4-5-full')
                        fsv = [float(fx.get(k, 0) or 0) for k in ('face_w', 'face_jaw', 'face_gap', 'face_eye', 'face_mid')]
                        if fx.get('faceshape') and any(abs(x_) > 0.001 for x_ in fsv):
                            import face, faceshape
                            if 'L' not in c:
                                c['L'] = face.landmarks(c['im'])
                            if c['L'] is not None:
                                rgb = faceshape.apply(rgb, c['L'], *fsv)
                        if fx.get('neck') and float(fx.get('neck_amt', 0)) > 0 and core.head_available():
                            import face, head
                            if 'L' not in c:
                                c['L'] = face.landmarks(c['im'])
                            if c['L'] is not None:
                                rgb = head.neck(rgb, c['L'], float(fx['neck_amt']), alpha=None)
                        if fx.get('head') and float(fx.get('head_amt', 0)) > 0 and core.head_available():
                            import head, face
                            if 'L' not in c:
                                c['L'] = face.landmarks(c['im'])
                            hc_fix = per.get('head_c')
                            if c['L'] is None and not hc_fix:
                                head_info = 'noface'
                            else:
                                if 'alpha' not in c:
                                    c['alpha'] = head.segment((c['rgb'] * 255 + 0.5).astype(np.uint8))
                                fill_fn_h = None
                                if use_nai_bg:
                                    import nai as _nai_bg
                                    _al_h = c['alpha']
                                    fill_fn_h = lambda rf, hb: _nai_bg.inpaint_background(rf, hb, alpha=_al_h, image_path=path, model_id=nai_model_bg)
                                rgb, hinfo = head.liquify(
                                    rgb,
                                    c['L'],
                                    float(fx['head_amt']),
                                    alpha=c['alpha'],
                                    fill=fx.get('head_fill', True) is not False,
                                    crown=float(fx.get('head_top', 0.05)),
                                    center_fix=hc_fix,
                                    fill_fn=fill_fn_h,
                                )
                                head_center = (hinfo or {}).get('center_px')
                                head_info = 'done'
                        elif isinstance(c.get('L'), np.ndarray):
                            import head
                            fc0 = c['L'][head.FACE_OVAL_IDX].astype(np.float32).mean(0)
                            head_center = (float(fc0[0]), float(fc0[1]))
                        w_split = bool(fx.get('widen_split'))
                        w_base = float(fx.get('widen_amt', 0) or 0)
                        w_l = float(fx.get('widen_l', w_base) or 0) if w_split else w_base
                        w_r = float(fx.get('widen_r', w_base) or 0) if w_split else w_base
                        if fx.get('widen') and max(w_l, w_r) > 0 and core.head_available():
                            import head, face
                            if 'L' not in c:
                                c['L'] = face.landmarks(c['im'])
                            sh_fix = per.get('sh')
                            if c['L'] is not None or sh_fix:
                                al = c.get('alpha') if head_info != 'done' else None
                                fill_fn_w = None
                                if use_nai_bg:
                                    import nai as _nai_bg
                                    _al_w = al if al is not None else head.segment((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
                                    fill_fn_w = lambda rf, hb: _nai_bg.inpaint_background(rf, hb, alpha=_al_w, image_path=path, model_id=nai_model_bg)
                                rgb, winfo = head.widen(
                                    rgb,
                                    c['L'],
                                    w_base,
                                    alpha=al,
                                    sh_fix=sh_fix,
                                    amount_l=w_l,
                                    amount_r=w_r,
                                    fill_fn=fill_fn_w,
                                )
                                shoulders = (winfo or {}).get('shoulders')
                                widen_warn = (winfo or {}).get('warn')
                        import touch
                        if touch.has_ops(per):
                            al_t = c.get('alpha') if (head_info != 'done' and not fx.get('widen')) else None
                            rgb = touch.apply(rgb, per, al_t, c.get('L') if isinstance(c.get('L'), np.ndarray) else None)
                            head_info = head_info or 'touched'
                        if fx.get('bg') and core.head_available() and (float(fx.get('bg_blur', 0)) > 0 or float(fx.get('bg_desat', 0)) > 0):
                            import head, depth
                            al_bg = c.get('alpha') if (head_info not in ('done', 'touched') and not fx.get('widen')) else None
                            if al_bg is None:
                                al_bg = head.segment((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
                            rgb = depth.apply(rgb, al_bg, float(fx.get('bg_blur', 0.5)), float(fx.get('bg_desat', 0.25)))
                    finally:
                        _hmod.set_mode(None)
                        _hmod.set_plate(None)
                        c = c_full
                    if gen != self._pgen and not fast:
                        return dict(stale=True)
                    while len(c['geo']) >= 6:
                        c['geo'].popitem(last=False)
                    c['geo'][gkey] = (rgb, mask, color_mask, who, nose_info, head_info, shoulders, widen_warn, eyes_auto, head_center)

                p = core.clean_params(params)
                out = rgb if core.is_identity(p) else core.grade(rgb, p)
                nose_only = mask
                if fx.get('show_mask'):
                    import cv2 as _cv
                    rgb0 = c['fast']['rgb'] if fast else c['rgb']
                    base = rgb0 if core.is_identity(p) else core.grade(rgb0, p)
                    diff = (np.abs(out - base).max(-1) > 0.08).astype(np.uint8)
                    k = max(9, int(out.shape[1] * 0.025)) | 1
                    diff = _cv.morphologyEx(diff, _cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    diff = _cv.morphologyEx(diff, _cv.MORPH_CLOSE, _cv.getStructuringElement(_cv.MORPH_ELLIPSE, (k, k)))
                    cnts, _ = _cv.findContours(diff, _cv.RETR_EXTERNAL, _cv.CHAIN_APPROX_SIMPLE)
                    cnts = [cc for cc in cnts if _cv.contourArea(cc) > out.shape[0] * out.shape[1] * 0.0015]
                    if cnts:
                        region = np.zeros(diff.shape, np.uint8)
                        _cv.drawContours(region, cnts, -1, 1, -1)
                        o8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
                        tint = o8.copy()
                        tint[region > 0] = (0.75 * tint[region > 0] + 0.25 * np.array([255, 59, 48])).astype(np.uint8)
                        _cv.drawContours(tint, cnts, -1, (255, 46, 64), max(2, out.shape[1] // 500))
                        out = tint.astype(np.float32) / 255
                    if nose_only is None:
                        mask = None
                if mask is not None and fx.get('show_mask'):
                    import cv2 as _c
                    hard = (mask > 0.3).astype(np.uint8)
                    k = max(2, round(rgb.shape[1] / 600))
                    edge = _c.dilate(hard, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) - _c.dilate(hard, np.ones((3, 3), np.uint8))
                    ys, xs = np.nonzero(hard)
                    out = out.copy()
                    out[edge > 0] = [1.0, 0.18, 0.25]
                    if len(xs):
                        o8 = (out * 255).astype(np.uint8)
                        hard_n = (nose_only > 0.3).astype(np.uint8) if nose_only is not None else np.zeros_like(hard)
                        n_, lab_, st_, cen_ = _c.connectedComponentsWithStats(hard_n, 8)
                        small = (rgb.shape[0] * rgb.shape[1]) * 0.002
                        for i in range(1, n_):
                            if st_[i, 4] > small:
                                continue
                            r = int(max(st_[i, 2], st_[i, 3]) / 2 + 8 * k)
                            _c.circle(o8, tuple(int(v) for v in cen_[i]), r, (255, 46, 64), max(1, k))
                        out = o8.astype(np.float32) / 255

                o_im = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
                if o_im.size[0] > maxw:
                    o_im = o_im.resize((maxw, max(1, round(o_im.size[1] * maxw / o_im.size[0]))), Image.BILINEAR)
                after = self._srv.put_pil('prev', o_im, fmt='JPEG', quality=89)
                shn = None
                wr = float(rgb.shape[1])
                if shoulders:
                    shn = [[shoulders['l'][0] / wr, shoulders['l'][1] / wr], [shoulders['r'][0] / wr, shoulders['r'][1] / wr]]
                hcn = None
                if head_center:
                    hcn = [head_center[0] / wr, head_center[1] / wr]
                return dict(
                    after=after,
                    before=c['before'] if want_before else None,
                    w=c['size'][0],
                    h=c['size'][1],
                    nose=nose_info,
                    head=head_info,
                    who=who,
                    widen_warn=widen_warn,
                    fast=fast,
                    sh=shn,
                    head_c=hcn,
                    sh_unsure=bool(shoulders and shoulders.get('unsure')),
                    eyes=eyes_auto,
                    hair=c_full.get('hair_auto'),
                    hair_ai=_ai_ok(),
                )
        except Exception as e:
            _log_error('미리보기', e)
            return dict(error=str(e))

    # ---------------------------------------------------------- 배치 처리
    def start(self, params, opts):
        if self._running:
            return False
        fc = self._settings.get('folder_cfg', {})
        excl = self._excluded_set()
        groups = {}
        for src in self._sources:
            if not src['on']:
                continue
            cfg = fc.get(src['path'])
            key = src['path'] if cfg else None
            if key not in groups:
                if cfg:
                    o = dict(opts)
                    o.update({k: v for k, v in (cfg.get('fx') or {}).items() if k in FOLDER_FX_KEYS})
                    groups[key] = dict(params=cfg.get('params') or params, opts=o, jobs=[], name=src['name'], preset=cfg.get('preset'))
                else:
                    groups[key] = dict(params=params, opts=opts, jobs=[], name=None, preset=None)
            groups[key]['jobs'] += [(f, src['path']) for f in src['files'] if f not in excl]
        groups = [g for g in groups.values() if g['jobs']]
        if not groups:
            return False
        per = self._edits.get('per') or {}
        for g in groups:
            g['opts'] = dict(g['opts'], per_image={f: per[f] for f, _ in g['jobs'] if f in per})
        self._cancel.clear()
        self._running = True
        threading.Thread(target=self._run_groups, args=(groups,), daemon=True).start()
        return True

    def _run_groups(self, groups):
        total = sum(len(g['jobs']) for g in groups)
        if len(groups) == 1:
            g = groups[0]
            return self._run(g['jobs'], g['params'], g['opts'])
        done_before = [0]
        agg = None
        rem = []
        keys = ('done', 'skipped', 'failed', 'nose_fixed', 'nose_noface', 'head_done', 'widen_done', 'recolored')
        base = {k: 0 for k in keys}
        last = [0.0]

        def prog(st):
            now = time.time()
            if now - last[0] > 0.25:
                last[0] = now
                d = {k: base[k] + st.get(k, 0) for k in keys}
                d.update(n=done_before[0] + st['n'], total=total, current=st.get('current', ''), eta=None, elapsed=time.time() - t0)
                self._push('onProgress', d)

        t0 = time.time()
        try:
            self._push('onProgress', dict(n=0, total=total, done=0, skipped=0, failed=0, current='준비 중…', eta=None, elapsed=0))
            for g in groups:
                if self._cancel.is_set():
                    break
                st = self._engine.run_batch(g['jobs'], g['params'], g['opts'], prog, self._cancel)
                rem.append((g['params'], g['opts'], st.pop('outputs', []), st.get('review')))
                done_before[0] += len(g['jobs'])
                for k in keys:
                    base[k] += st.get(k, 0)
                if agg is None:
                    agg = st
                    agg['groups'] = []
                else:
                    for k in ('errors', 'noface_files', 'review'):
                        agg[k] = (agg.get(k) or []) + (st.get(k) or [])
                agg['groups'].append(f"{g['name'] or '공통 설정'}: {g['preset'] or ''} {len(g['jobs'])}장".replace('  ', ' '))
            agg.update({k: base[k] for k in keys})
            self._remember_run(rem)
            agg['outputs_n'] = len((self._last_run or {}).get('items', []))
            agg['total'] = total
            agg['elapsed'] = time.time() - t0
            agg['cancelled'] = self._cancel.is_set()
            root = groups[0]['jobs'][0][1]
            o = groups[0]['opts']
            agg['open'] = (root if os.path.isdir(root) else os.path.dirname(root)) if o.get('mode') == 'inplace' \
                else os.path.dirname(core.out_path_for(groups[0]['jobs'][0][0], root, 'new', o.get('out_dir')))
            agg.pop('t0', None)
            self._push('onFinished', agg)
        except Exception as e:
            self._push('onFinished', dict(error=str(e), trace=traceback.format_exc()))
        finally:
            with self._prev_lock:
                self._prev.clear()
            self._running = False

    def _run(self, jobs, params, opts):
        last = [0.0]

        def prog(st):
            now = time.time()
            if now - last[0] > 0.25 or st['n'] == st['total']:
                last[0] = now
                self._push('onProgress', {k: st[k] for k in ('n', 'total', 'done', 'skipped', 'failed', 'current', 'eta', 'elapsed', 'nose_fixed', 'nose_noface', 'head_done', 'widen_done', 'recolored')})

        try:
            self._push('onProgress', dict(n=0, total=len(jobs), done=0, skipped=0, failed=0, current='준비 중…', eta=None, elapsed=0))
            st = self._engine.run_batch(jobs, params, opts, prog, self._cancel)
            self._remember_run([(params, opts, st.pop('outputs', []), st.get('review'))])
            st['outputs_n'] = len((self._last_run or {}).get('items', []))
            root = jobs[0][1]
            if opts.get('mode') == 'inplace':
                st['open'] = root if os.path.isdir(root) else os.path.dirname(root)
            else:
                st['open'] = os.path.dirname(core.out_path_for(jobs[0][0], root, 'new', opts.get('out_dir'))) if os.path.isfile(root) \
                    else (os.path.join(opts['out_dir'], os.path.basename(root)) if opts.get('out_dir') else root.rstrip('\\/') + '_보정')
            st.pop('t0', None)
            self._push('onFinished', st)
        except Exception as e:
            self._push('onFinished', dict(error=str(e), trace=traceback.format_exc()))
        finally:
            with self._prev_lock:
                self._prev.clear()
            self._running = False

    def cancel(self):
        self._cancel.set()
        return True

    # ---------------------------------------------------------- ③ 얼굴 중앙 자르기 (애니 얼굴 AI 폴백 추가!)
    def _detect_crop_face(self, im):
        import face
        L = face.landmarks(im)
        if L is not None:
            return core.face_box(L)
        # MediaPipe가 놓친 애니/측면 얼굴은 anime_face.onnx로 정확히 폴백
        try:
            import selector
            arr = np.asarray(im)
            fb = selector.detect_primary_face(arr, conf=0.35)
            if fb is not None:
                return dict(cx=float((fb[0] + fb[2]) * 0.5), cy=float((fb[1] + fb[3]) * 0.5), fh=float(fb[3] - fb[1]))
        except Exception:
            pass
        return None

    def crop_view(self, path, maxw=1600):
        try:
            c = self._crop_cache.get(path)
            if c is None:
                im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
                W, H = im.size
                fc = self._detect_crop_face(im)
                c = dict(W=W, H=H, face=fc)
                while len(self._crop_cache) >= 60:
                    self._crop_cache.popitem(last=False)
                self._crop_cache[path] = c
            else:
                self._crop_cache.move_to_end(path)
            return dict(img=self._srv.url_raw(path, maxw), W=c['W'], H=c['H'], face=c['face'])
        except Exception as e:
            return dict(error=str(e))

    def start_crop(self, overrides, opts):
        if self._running:
            return False
        excl = self._excluded_set()
        jobs = []
        for s in self._sources:
            if s['on']:
                jobs += [(f, s['path']) for f in s['files'] if f not in excl]
        if not jobs:
            return False
        self._cancel.clear()
        self._running = True
        threading.Thread(target=self._run_crop, args=(jobs, overrides or {}, opts), daemon=True).start()
        return True

    def _run_crop(self, jobs, overrides, o):
        from concurrent.futures import ThreadPoolExecutor
        FW, FH = int(o['fw']), int(o['fh'])
        tag = f'_{FW}x{FH}'
        st = dict(n=0, total=len(jobs), done=0, skipped=0, failed=0, current='', eta=None, elapsed=0, errors=[], noface_files=[])
        t0 = time.time()
        lk = threading.Lock()
        last = [0.0]

        def one(job):
            src, root = job
            if self._cancel.is_set():
                return
            try:
                im, meta = core.open_image(src)
                W, H = im.size
                c = overrides.get(src)
                if c:
                    c = core.clamp_crop(W, H, FW, FH, c)
                else:
                    fc = self._detect_crop_face(im.convert('RGB'))
                    if fc is None:
                        with lk:
                            st['noface_files'].append(os.path.relpath(src, root if os.path.isdir(root) else os.path.dirname(root)))
                    c = core.auto_crop(W, H, fc, FW, FH, o.get('mode', 'native'), float(o.get('frac', 0.5)), float(o.get('vpos', 0.5)))
                out = core.do_crop(im, c, FW, FH)
                dst = os.path.join(root.rstrip('\\/') + tag, os.path.relpath(src, root)) if os.path.isdir(root) \
                    else os.path.join(os.path.dirname(root).rstrip('\\/') + tag, os.path.basename(src))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                core.save_image(out, dst, meta, True)
                kind = 'done'
            except Exception as e:
                kind = 'failed'
                with lk:
                    st['errors'].append(f'{os.path.basename(src)}: {e}')
            with lk:
                st[kind] += 1
                st['n'] += 1
                st['current'] = os.path.basename(src)
                el = time.time() - t0
                st['elapsed'] = el
                st['eta'] = el / st['n'] * (st['total'] - st['n'])
                if time.time() - last[0] > 0.25:
                    last[0] = time.time()
                    self._push('onProgress', {k: st[k] for k in ('n', 'total', 'done', 'skipped', 'failed', 'current', 'eta', 'elapsed')})

        try:
            self._push('onProgress', dict(st, current='준비 중…'))
            with ThreadPoolExecutor(max_workers=3) as ex:
                list(ex.map(one, jobs))
            root = jobs[0][1]
            st['open'] = (root.rstrip('\\/') + tag) if os.path.isdir(root) else os.path.dirname(root).rstrip('\\/') + tag
            st['cancelled'] = self._cancel.is_set()
            st['elapsed'] = time.time() - t0
            self._push('onFinished', st)
        except Exception as e:
            self._push('onFinished', dict(error=str(e)))
        finally:
            self._running = False

    # ---------------------------------------------------------- 이름 정리 (per/crop_ov/excluded 키 자동 이관!)
    def rename_preview(self):
        files = []
        for s in self._sources:
            if s['on']:
                files += s['files']
        return core.rename_plan(files)

    def _migrate_path_keys(self, pairs):
        """파일 이름이 바뀔 때 per / crop_ov / excluded 키도 같이 옮겨 유실 방지."""
        if not pairs:
            return
        per = self._edits.get('per') or {}
        cov = self._edits.get('crop_ov') or {}
        excl = set(self._edits.get('excluded') or [])
        changed = False
        for old, new in pairs:
            if old in per:
                per[new] = per.pop(old)
                changed = True
            if old in cov:
                cov[new] = cov.pop(old)
                changed = True
            if old in excl:
                excl.discard(old)
                excl.add(new)
                changed = True
        if changed:
            self._edits['excluded'] = sorted(excl)
            self._write_edits(immediate=True)

    def rename_apply(self, recursive=True):
        plan = [p for p in self.rename_preview() if p['status'] == 'ok']
        done, errors = [], []
        for p in plan:
            dst = os.path.join(p['dir'], p['new'])
            try:
                os.rename(p['path'], dst)
                done.append([p['path'], dst])
            except Exception as e:
                errors.append(f"{p['old']}: {e}")
        if done:
            log = os.path.join(HERE, '이름정리_기록')
            os.makedirs(log, exist_ok=True)
            with open(os.path.join(log, time.strftime('%Y%m%d_%H%M%S') + '.json'), 'w', encoding='utf-8') as f:
                json.dump(done, f, ensure_ascii=False, indent=0)
            self._migrate_path_keys(done)
        with self._prev_lock:
            self._prev.clear()
            self._crop_cache.clear()
        self._srv.invalidate_disk()
        return dict(done=len(done), errors=errors, sources=self.rescan(recursive))

    def rename_undo(self, recursive=True):
        log = os.path.join(HERE, '이름정리_기록')
        fs = sorted(f for f in os.listdir(log) if f.endswith('.json')) if os.path.isdir(log) else []
        if not fs:
            return dict(done=0, errors=['되돌릴 기록이 없어요'], sources=self._sources_view())
        path = os.path.join(log, fs[-1])
        pairs = json.load(open(path, encoding='utf-8'))
        restored, errors = [], []
        for old, new in reversed(pairs):
            try:
                if os.path.exists(old):
                    errors.append(f'{os.path.basename(old)}: 같은 이름이 이미 있어서 건너뜀')
                    continue
                os.rename(new, old)
                restored.append([new, old])
            except Exception as e:
                errors.append(f'{os.path.basename(new)}: {e}')
        os.replace(path, path + '.되돌림')
        self._migrate_path_keys(restored)
        with self._prev_lock:
            self._prev.clear()
            self._crop_cache.clear()
        self._srv.invalidate_disk()
        return dict(done=len(restored), errors=errors, sources=self.rescan(recursive))

    def has_rename_log(self):
        log = os.path.join(HERE, '이름정리_기록')
        return os.path.isdir(log) and any(f.endswith('.json') for f in os.listdir(log))

    # ---------------------------------------------------------- ④ 결과 검수 (통합 탭, HTTP 스트리밍)
    def _remember_run(self, groups_out):
        items, gs = [], []
        for gi, (params, opts, outs, review) in enumerate(groups_out):
            gs.append(dict(params=params, opts={k: v for k, v in opts.items() if k != 'pairs'}))
            for o in outs or []:
                nm = os.path.join(os.path.basename(os.path.dirname(o['src'])), os.path.basename(o['src']))
                items.append(dict(o, g=gi, warn=any(str(r).startswith(nm) for r in review or [])))
        if not items:
            return
        items.sort(key=lambda x: (not x['warn'], x['dst']))
        self._last_run = dict(items=items, groups=gs, t=time.time())
        self._write_last_run()

    def review_list(self):
        lr = self._last_run or {}
        out = []
        for i, it in enumerate(lr.get('items', [])):
            dst, orig = it.get('dst', ''), it.get('orig', '')
            if not os.path.exists(dst):
                continue
            out.append(dict(
                i=i,
                src=it.get('src', dst),
                dst=dst,
                orig=orig,
                name=os.path.basename(dst),
                folder=os.path.basename(os.path.dirname(dst)),
                warn=bool(it.get('warn')),
                edited=it.get('edited'),
                approved=bool(it.get('approved')),
                after_thumb=self._srv.url_thumb(dst, 320),
                before_thumb=self._srv.url_thumb(orig, 320) if os.path.exists(orig) else '',
                after_raw=self._srv.url_raw(dst, 1800),
                before_raw=self._srv.url_raw(orig, 1800) if os.path.exists(orig) else '',
            ))
        return out

    def review_approve(self, i, on=True):
        try:
            it = self._last_run['items'][int(i)]
            it['approved'] = bool(on)
            self._write_last_run()
            return dict(ok=True)
        except Exception as e:
            return dict(ok=False, why=str(e))

    def review_redo(self, i, kind):
        if self._running:
            return dict(ok=False, why='처리가 끝난 뒤에 할 수 있어요')
        try:
            lr = self._last_run
            it = lr['items'][int(i)]
            g = lr['groups'][it['g']]
            if not os.path.exists(it['orig']):
                return dict(ok=False, why='원본 파일을 못 찾았어요: ' + it['orig'])
            o = dict(g['opts'])
            if kind == 'plain':
                for k in ('nose', 'head', 'widen', 'neck', 'faceshape'):
                    o[k] = False
            o['pairs'] = [(it['orig'], it['dst'])]
            self._running = True
            try:
                st = self._engine.run_batch([], g['params'], o, lambda s_: None, threading.Event())
            finally:
                self._running = False
            if st.get('failed'):
                return dict(ok=False, why='; '.join(st.get('errors') or []))
            it['edited'] = 'plain' if kind == 'plain' else None
            self._write_last_run()
            self._srv.invalidate_disk()
            return dict(
                ok=True,
                after_thumb=self._srv.url_thumb(it['dst'], 320),
                after_raw=self._srv.url_raw(it['dst'], 1800),
            )
        except Exception as e:
            _log_error('다시 처리', e)
            return dict(ok=False, why=str(e))

    def _push(self, fn, data):
        try:
            if self._win is not None:
                self._win.evaluate_js(f'{fn}({json.dumps(data, ensure_ascii=False)})')
        except Exception:
            pass

    def open_folder(self, path):
        if path and os.path.exists(path):
            if sys.platform == 'win32':
                os.startfile(path)
            else:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', path])
        return True

    # ---------------------------------------------------------- 창 제어
    def win_close(self):
        _note_close('앱 안 닫기 버튼')
        self._cancel.set()
        self._cull_cancel.set()
        self.flush_all()
        threading.Thread(target=self._win.destroy, daemon=True).start()

    def win_min(self):
        self._win.minimize()

    def win_max(self):
        if sys.platform == 'win32':
            try:
                import ctypes
                from ctypes import wintypes
                u32 = ctypes.windll.user32
                hwnd = wintypes.HWND(int(str(self._win.native.Handle.ToInt64())))
                if self._max and getattr(self, '_prev_rect', None):
                    x, y, w, h = self._prev_rect
                    u32.SetWindowPos(hwnd, None, x, y, w, h, 0x0014)
                else:
                    r = wintypes.RECT()
                    u32.GetWindowRect(hwnd, ctypes.byref(r))
                    self._prev_rect = (r.left, r.top, r.right - r.left, r.bottom - r.top)

                    class MI(ctypes.Structure):
                        _fields_ = [('cbSize', wintypes.DWORD), ('rcMonitor', wintypes.RECT), ('rcWork', wintypes.RECT), ('dwFlags', wintypes.DWORD)]
                    u32.MonitorFromWindow.restype = wintypes.HMONITOR
                    mi = MI()
                    mi.cbSize = ctypes.sizeof(MI)
                    u32.GetMonitorInfoW(u32.MonitorFromWindow(hwnd, 2), ctypes.byref(mi))
                    wk = mi.rcWork
                    u32.SetWindowPos(hwnd, None, wk.left, wk.top, wk.right - wk.left, wk.bottom - wk.top, 0x0014)
                self._max = not self._max
                return self._max
            except Exception as e:
                _log_error('창 최대화', e)
        if self._max:
            self._win.restore()
        else:
            self._win.maximize()
        self._max = not self._max
        return self._max

    def win_resize(self, w, h):
        self._win.resize(int(max(1024, w)), int(max(640, h)))

    def win_size(self):
        return [self._win.width, self._win.height]


def _app_identity():
    if sys.platform != 'win32':
        return
    try:
        import taskbar
        taskbar.set_process_id()
    except Exception as e:
        _log_error('앱 ID', e)
    try:
        import shortcut
        d, s = shortcut.paths()
        shortcut.make(s)
    except Exception:
        pass


def _tag_window(win):
    try:
        import taskbar
        hwnd = int(str(win.native.Handle.ToInt64()))
        taskbar.tag_window(hwnd)
    except Exception as e:
        _log_error('작업 표시줄 아이콘', e)


def _set_icon(win):
    try:
        import ctypes
        hwnd = int(str(win.native.Handle.ToInt64()))
        ico = os.path.join(HERE, 'icon.ico')
        u32 = ctypes.windll.user32
        u32.LoadImageW.restype = ctypes.c_void_p
        big = u32.LoadImageW(None, ico, 1, 256, 256, 0x10)
        small = u32.LoadImageW(None, ico, 1, 32, 32, 0x10)
        u32.SendMessageW(ctypes.c_void_p(hwnd), 0x80, 1, ctypes.c_void_p(big))
        u32.SendMessageW(ctypes.c_void_p(hwnd), 0x80, 0, ctypes.c_void_p(small))
    except Exception:
        pass


def _round_corners(win):
    try:
        import ctypes
        hwnd = int(str(win.native.Handle.ToInt64()))
        pref = ctypes.c_int(2)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), 4)
    except Exception:
        pass


def _fit_to_screen(win):
    try:
        import ctypes
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(str(win.native.Handle.ToInt64())))

        class MI(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.DWORD), ('rcMonitor', wintypes.RECT), ('rcWork', wintypes.RECT), ('dwFlags', wintypes.DWORD)]
        u32.MonitorFromWindow.restype = wintypes.HMONITOR
        mon = u32.MonitorFromWindow(hwnd, 2)
        mi = MI()
        mi.cbSize = ctypes.sizeof(MI)
        if not u32.GetMonitorInfoW(mon, ctypes.byref(mi)):
            return
        wk = mi.rcWork
        ww, wh = wk.right - wk.left, wk.bottom - wk.top
        r = wintypes.RECT()
        u32.GetWindowRect(hwnd, ctypes.byref(r))
        w, h = r.right - r.left, r.bottom - r.top
        nw, nh = min(w, int(ww * 0.96)), min(h, int(wh * 0.96))
        x = wk.left + (ww - nw) // 2
        y = wk.top + (wh - nh) // 2
        u32.SetWindowPos(hwnd, None, x, y, nw, nh, 0x0014)
    except Exception as e:
        _log_error('창 크기 맞추기', e)


_CLOSE = {'why': None}


def _note_close(why):
    if not _CLOSE['why']:
        _CLOSE['why'] = why


def _log_line(msg):
    try:
        with open(os.path.join(HERE, '오류.log'), 'a', encoding='utf-8') as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def _watch_engine(win):
    def failed(sender, args):
        kind = str(args.ProcessFailedKind)
        reason = ''
        try:
            reason = str(args.Reason)
        except Exception:
            pass
        _log_line(f'화면 엔진 문제: {kind} {reason}')
        if 'Browser' in kind:
            _note_close(f'화면 엔진(WebView2) 꺼짐: {kind}')
            return
        try:
            sender.Reload()
            _log_line('화면 다시 불러옴')
        except Exception as e:
            _log_error('화면 다시 불러오기', e)

    def hook():
        try:
            win.native.browser.webview.CoreWebView2.ProcessFailed += failed
        except Exception as e:
            _log_error('화면 엔진 감시 걸기', e)

    def later():
        try:
            win.events.loaded.wait(60)
            import System
            win.native.Invoke(System.Action(hook))
        except Exception as e:
            _log_error('화면 엔진 감시 걸기', e)
    threading.Thread(target=later, daemon=True).start()


def _crash_log():
    try:
        import faulthandler
        f = open(os.path.join(HERE, '오류.log'), 'a', encoding='utf-8')
        f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 앱 시작 v{APP_VERSION}\n")
        f.flush()
        faulthandler.enable(f, all_threads=True)
        globals()['_crash_file'] = f
        if sys.stderr is None:
            os.environ.setdefault('GLOG_minloglevel', '2')
            os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
            os.dup2(f.fileno(), 2)
    except Exception:
        pass
    sys.excepthook = lambda t, e, tb: _log_error('처리 안 된 오류', e)
    try:
        threading.excepthook = lambda a: _log_error(f'작업 스레드 {a.thread.name if a.thread else ""}', a.exc_value)
    except Exception:
        pass


def main():
    _crash_log()
    _app_identity()
    import webview
    from webview.dom import DOMEventHandler
    api = Api()
    win = webview.create_window(
        '보정 작업실',
        os.path.join(HERE, 'ui', 'index.html'),
        js_api=api,
        width=1440,
        height=900,
        min_size=(1024, 640),
        frameless=True,
        easy_drag=False,
        background_color='#F5F5F7',
        text_select=False,
        hidden=(sys.platform == 'win32'),
    )
    api._win = win

    def on_drop(e):
        try:
            files = e.get('dataTransfer', {}).get('files', [])
            paths = [f.get('pywebviewFullPath') for f in files if f.get('pywebviewFullPath')]
            if paths:
                api._push('onDropped', paths)
        except Exception:
            pass

    def bind(w):
        w.events.shown.wait(20)
        if sys.platform == 'win32':
            try:
                _tag_window(w)
                _set_icon(w)
                _round_corners(w)
                _fit_to_screen(w)
            finally:
                w.show()
        else:
            _round_corners(w)
            _set_icon(w)
        try:
            w.events.closing += lambda: (_note_close('창 바깥에서 닫힘'), api.flush_all())
        except Exception:
            pass
        if sys.platform == 'win32':
            _watch_engine(w)
        noop = lambda e: None
        w.dom.document.events.dragenter += DOMEventHandler(noop, True, False)
        w.dom.document.events.dragover += DOMEventHandler(noop, True, False, debounce=500)
        w.dom.document.events.drop += DOMEventHandler(on_drop, True, False)

    import atexit, gpu
    atexit.register(api.flush_all)
    atexit.register(gpu.unmark)
    atexit.register(lambda: _log_line(f"앱 종료: {_CLOSE['why'] or '정상 종료'}"))
    ico = os.path.join(HERE, 'icon.ico')
    try:
        webview.start(bind, win, gui='edgechromium' if sys.platform == 'win32' else None, debug=False, icon=ico)
    except TypeError:
        webview.start(bind, win, gui='edgechromium' if sys.platform == 'win32' else None, debug=False)


if __name__ == '__main__':
    main()
