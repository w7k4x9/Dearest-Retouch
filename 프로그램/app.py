"""보정 작업실 — 색감 보정 + 2배 AI 확대 (데스크톱 앱).
실행: python app.py   (또는 '보정 작업실 실행.bat')"""
import os, sys, io, json, base64, threading, time, traceback, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core

SETTINGS = os.path.join(HERE, '설정.json')
import updater
APP_VERSION = updater.local_info().get('version', '0.0.0')
_NOA = dict(hair=dict(on=True, color='#673b30', strength=1.0, mode='pick', src_hue=25.0, src_tol=30.0),
            eyes=dict(on=True, color='#8fc4ca', strength=1.0))
_SHEP = dict(hair=dict(on=False, color='#2b2b33', strength=1.0, mode='all', src_hue=None, src_tol=30.0),
             eyes=dict(on=True, color='#4884cf', strength=1.0))
PREV_W = 1600     # 미리보기 그림 가로 크기 (원본이 더 크면 이 크기로 줄여서 계산)
FOLDER_FX_KEYS = ('erase', 'nose', 'nose_amt', 'nose_sens', 'head', 'head_amt', 'head_top', 'head_fill', 'widen', 'widen_amt', 'bg', 'bg_blur', 'bg_desat', 'faceshape', 'face_w', 'face_jaw', 'face_gap', 'face_eye', 'face_mid', 'neck', 'neck_amt')
DEFAULT_COLORS = {'노아': _NOA, '노이': _NOA, '셰퍼드': _SHEP, '하운드': _SHEP}


def _log_error(where, e):
    """오류를 프로그램\\오류.log 에 남김 (문의할 때 이 파일을 보내면 됨)"""
    try:
        with open(os.path.join(HERE, '오류.log'), 'a', encoding='utf-8') as f:
            f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {where}: {e}\n{traceback.format_exc()}")
    except Exception:
        pass


def _b64jpg(im, q=88):
    buf = io.BytesIO()
    im.convert('RGB').save(buf, 'JPEG', quality=q)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def _load_settings():
    try:
        with open(SETTINGS, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def _ai_ok():
    try:
        import ai
        return ai.available()
    except Exception:
        return False


class Api:
    def __init__(self):
        self._win = None
        self._engine = core.Engine()
        self._sources = []          # [{id, path, name, files, on}]
        self._next_id = 1
        self._thumbs = {}
        self._prev = {}             # path -> (float rgb, before data url)
        self._cancel = threading.Event()
        self._running = False
        self._settings = _load_settings()
        self._lock = threading.Lock()
        # 지난번에 그래픽카드를 쓰다가 꺼졌으면 → 이번부터 CPU 로 (설정에서 다시 켤 수 있음)
        import gpu
        self._gpu_notice = None
        if gpu.crashed_last_time():
            if self._settings.get('use_gpu', True):
                self._settings['use_gpu'] = False
                self._write()
                self._gpu_notice = '지난번에 그래픽카드로 작업하다 프로그램이 꺼져서, 그래픽카드 대신 CPU 로 바꿨어요. 조금 느리지만 안 꺼져요.'
            gpu.unmark()
        gpu.USE = bool(self._settings.get('use_gpu', True))
        try:                        # 1.9.9 눈·머리카락 AI 모델이 없으면 뒤에서 받아 둠 (약 230MB, 처음 한 번)
            import ai
            ai.ensure_models(background=True)
        except Exception:
            pass
        # 1.5.5: 프리셋이 얼굴·몸·배경 설정까지 기억하게 됨 → 지금 쓰던 프리셋에 지금 얼굴·몸 설정을 한 번 이어 붙임
        if 'preset_fx' not in self._settings:
            last = self._settings.get('last') or {}
            pn, lfx = last.get('preset'), last.get('fx') or {}
            pf = {}
            if pn and pn in self._settings.get('user_presets', {}) and lfx:
                keys = ('erase', 'nose', 'nose_amt', 'nose_sens', 'head', 'head_amt', 'head_top', 'head_fill', 'widen', 'widen_amt',
                        'bg', 'bg_blur', 'bg_desat', 'faceshape', 'face_w', 'face_jaw', 'face_gap', 'face_eye', 'face_mid', 'neck', 'neck_amt')
                pf[pn] = {k: lfx[k] for k in keys if k in lfx}
            self._settings['preset_fx'] = pf
            self._write()
        self._max = False
        self._crop_cache = {}

    # ---------------------------------------------------------- 상태
    def get_state(self):
        s = self._settings
        return dict(
            version=APP_VERSION,
            presets={k: core.clean_params(v) for k, v in core.PRESETS.items()},
            user_presets={k: core.clean_params(v) for k, v in s.get('user_presets', {}).items()},
            preset_fx=s.get('preset_fx', {}),
            last=s.get('last', {}),
            colors=s.get('colors', DEFAULT_COLORS),
            use_gpu=bool(s.get('use_gpu', True)),
            gpu_notice=self._gpu_notice,
        )

    def set_gpu(self, on):
        """그래픽카드 사용 켜기/끄기 (작업 중이 아닐 때)"""
        import gpu, head
        if self._running:
            return dict(ok=False, why='작업이 끝난 뒤에 바꿀 수 있어요')
        self._settings['use_gpu'] = bool(on)
        self._write()
        gpu.USE = bool(on)
        self._engine.reset_device()
        try: head.reset_sessions()
        except Exception: pass
        return dict(ok=True, device=self.device())

    def per_get(self, path):
        return (self._settings.get('per') or {}).get(path)

    def per_set(self, path, data):
        """이 장 손보기 내용 저장 (처리할 때 그 장에만 들어감). 비어 있으면 지움"""
        d = self._settings.setdefault('per', {})
        if data and 'd' in data:
            data = dict(data); data['d'] = {k: float(v) for k, v in (data.get('d') or {}).items() if abs(float(v or 0)) > 1e-6}
            if not data['d']:
                data.pop('d')
        if data and any(data.get(k) for k in ('pins', 'push', 'erase', 'fix', 'off', 'widen_off', 'sh', 'eyes', 'hair_pts', 'd')):
            d[path] = data
        else:
            d.pop(path, None)
        self._write()
        return sorted(d.keys())

    def per_list(self):
        return sorted((self._settings.get('per') or {}).keys())

    def save_last(self, data):
        self._settings['last'] = data
        self._write()

    def _write(self):
        try:
            with open(SETTINGS, 'w', encoding='utf-8') as f:
                json.dump(self._settings, f, ensure_ascii=False, indent=1)
        except Exception:
            pass

    def save_preset(self, name, params, fx=None):
        """색감 + (있으면) 얼굴·몸·배경 설정까지 한 세트로 저장 → 프리셋 하나 누르면 전부 들어감"""
        name = (name or '').strip()
        if not name:
            return False
        self._settings.setdefault('user_presets', {})[name] = core.clean_params(params)
        if isinstance(fx, dict):
            self._settings.setdefault('preset_fx', {})[name] = fx
        self._write()
        return True

    def delete_preset(self, name):
        self._settings.get('user_presets', {}).pop(name, None)
        self._settings.get('preset_fx', {}).pop(name, None)
        self._write()
        return True

    def device(self):
        try:
            return self._engine.upscaler().device
        except Exception as e:
            return f'사용 불가 ({e})'

    # ---------------------------------------------------------- 소스
    def _sources_view(self):
        fc = self._settings.get('folder_cfg', {})
        return [dict(id=s['id'], path=s['path'], name=s['name'], count=len(s['files']), on=s['on'],
                     is_file=os.path.isfile(s['path']), cfg=fc.get(s['path'])) for s in self._sources]

    def set_folder_cfg(self, sid, cfg):
        """폴더마다 따로 쓸 설정 (프리셋·조정값·얼굴/몸). cfg=None 이면 '공통 설정'으로 되돌림. 폴더 경로로 기억해둬요."""
        fc = self._settings.setdefault('folder_cfg', {})
        for src in self._sources:
            if src['id'] == sid:
                if cfg:
                    fc[src['path']] = cfg
                else:
                    fc.pop(src['path'], None)
        self._write()
        return self._sources_view()

    def add_paths(self, paths, recursive=True):
        for p in paths or []:
            p = os.path.normpath(p)
            if not os.path.exists(p) or any(s['path'] == p for s in self._sources):
                continue
            files = core.list_images(p, recursive)
            if not files:
                continue
            self._sources.append(dict(id=self._next_id, path=p, name=os.path.basename(p) or p, files=files, on=True))
            self._next_id += 1
        return self._sources_view()

    def rescan(self, recursive=True):
        for s in self._sources:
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

    def list_files(self, sid):
        for s in self._sources:
            if s['id'] == sid:
                root = s['path'] if os.path.isdir(s['path']) else os.path.dirname(s['path'])
                return [dict(path=f, name=os.path.basename(f), rel=os.path.relpath(f, root)) for f in s['files']]
        return []

    def suggest_version(self, recursive=True):
        roots = [s['path'] for s in self._sources if s['on']]
        return core.next_version(roots, recursive) if roots else '1.0.0'

    # ---------------------------------------------------------- 미리보기
    def thumb(self, path):
        if path in self._thumbs:
            return self._thumbs[path]
        try:
            im = Image.open(path)
            im.draft('RGB', (320, 320))
            im = im.convert('RGB')
            im.thumbnail((240, 240), Image.BILINEAR)
            url = _b64jpg(im, 80)
        except Exception:
            url = ''
        self._thumbs[path] = url
        return url

    def pick_hue(self, path, fx_, fy_):
        """미리보기 이미지에서 (비율 좌표) 주변 색의 색상(hue) 반환"""
        c = self._prev.get(path)
        if not c:
            return None
        import recolor
        h, w = c['rgb'].shape[:2]
        x, y = int(fx_ * w), int(fy_ * h)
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
        self._write()
        return True

    # ---------------------------------------------------------- 업데이트
    def check_update(self):
        return updater.check()

    def apply_update(self):
        if self._running:
            return dict(ok=False, error='처리 중에는 업데이트할 수 없어요')
        def run():
            r = updater.apply(lambda m: self._push('onUpdateProgress', m))
            self._push('onUpdateDone', r)
        threading.Thread(target=run, daemon=True).start()
        return dict(ok=True)

    def restart_app(self):
        _note_close('업데이트 후 다시 켜기')
        try:
            import gpu; gpu.unmark()     # 정상 재시작: 꺼짐 표시 지우기
            updater.restart()
        finally:
            threading.Thread(target=self._win.destroy, daemon=True).start()

    def head_status(self):
        return dict(ok=core.head_available())

    # ---------------------------------------------------------- 자르기
    def crop_view(self, path, maxw=1600):
        try:
            c = self._crop_cache.get(path)
            if c is None:
                import face
                im = Image.open(path).convert('RGB')
                W, H = im.size
                L = face.landmarks(im)
                fc = core.face_box(L) if L is not None else None
                sm = im if W <= maxw else im.resize((maxw, round(H * maxw / W)), Image.LANCZOS)
                c = dict(img=_b64jpg(sm, 85), W=W, H=H, face=fc)
                if len(self._crop_cache) > 40:
                    self._crop_cache.pop(next(iter(self._crop_cache)))
                self._crop_cache[path] = c
            return c
        except Exception as e:
            return dict(error=str(e))

    def start_crop(self, overrides, opts):
        if self._running:
            return False
        jobs = []
        for s in self._sources:
            if s['on']:
                jobs += [(f, s['path']) for f in s['files']]
        if not jobs:
            return False
        self._cancel.clear(); self._running = True
        threading.Thread(target=self._run_crop, args=(jobs, overrides or {}, opts), daemon=True).start()
        return True

    def _run_crop(self, jobs, overrides, o):
        from concurrent.futures import ThreadPoolExecutor
        import face
        FW, FH = int(o['fw']), int(o['fh'])
        tag = f'_{FW}x{FH}'
        st = dict(n=0, total=len(jobs), done=0, skipped=0, failed=0, current='', eta=None, elapsed=0, errors=[], noface_files=[])
        t0 = time.time(); lk = threading.Lock(); last = [0.0]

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
                    L = face.landmarks(im.convert('RGB'))
                    fc = core.face_box(L) if L is not None else None
                    if fc is None:
                        with lk: st['noface_files'].append(os.path.relpath(src, root if os.path.isdir(root) else os.path.dirname(root)))
                    c = core.auto_crop(W, H, fc, FW, FH, o.get('mode', 'native'), float(o.get('frac', 0.5)), float(o.get('vpos', 0.5)))
                out = core.do_crop(im, c, FW, FH)
                if os.path.isdir(root):
                    dst = os.path.join(root.rstrip('\\/') + tag, os.path.relpath(src, root))
                else:
                    dst = os.path.join(os.path.dirname(root).rstrip('\\/') + tag, os.path.basename(src))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                core.save_image(out, dst, meta, True)
                kind = 'done'
            except Exception as e:
                kind = 'failed'
                with lk: st['errors'].append(f'{os.path.basename(src)}: {e}')
            with lk:
                st[kind] += 1; st['n'] += 1; st['current'] = os.path.basename(src)
                el = time.time() - t0; st['elapsed'] = el; st['eta'] = el / st['n'] * (st['total'] - st['n'])
                if time.time() - last[0] > 0.25:
                    last[0] = time.time(); self._push('onProgress', {k: st[k] for k in ('n', 'total', 'done', 'skipped', 'failed', 'current', 'eta', 'elapsed')})
        try:
            self._push('onProgress', dict(st, current='준비 중…'))
            with ThreadPoolExecutor(max_workers=3) as ex:
                list(ex.map(one, jobs))
            root = jobs[0][1]
            st['open'] = (root.rstrip('\\/') + tag) if os.path.isdir(root) else os.path.dirname(root).rstrip('\\/') + tag
            st['cancelled'] = self._cancel.is_set(); st['elapsed'] = time.time() - t0
            self._push('onFinished', st)
        except Exception as e:
            self._push('onFinished', dict(error=str(e)))
        finally:
            self._running = False

    # ---------------------------------------------------------- 이름 정리
    def rename_preview(self):
        files = []
        for s in self._sources:
            if s['on']:
                files += s['files']
        return core.rename_plan(files)

    def rename_apply(self, recursive=True):
        plan = [p for p in self.rename_preview() if p['status'] == 'ok']
        done, errors = [], []
        for p in plan:
            dst = os.path.join(p['dir'], p['new'])
            try:
                os.rename(p['path'], dst); done.append([p['path'], dst])
            except Exception as e:
                errors.append(f"{p['old']}: {e}")
        if done:
            log = os.path.join(HERE, '이름정리_기록')
            os.makedirs(log, exist_ok=True)
            with open(os.path.join(log, time.strftime('%Y%m%d_%H%M%S') + '.json'), 'w', encoding='utf-8') as f:
                json.dump(done, f, ensure_ascii=False, indent=0)
        self._thumbs.clear(); self._prev.clear(); self._crop_cache.clear()
        return dict(done=len(done), errors=errors, sources=self.rescan(recursive))

    def rename_undo(self, recursive=True):
        log = os.path.join(HERE, '이름정리_기록')
        fs = sorted(f for f in os.listdir(log) if f.endswith('.json')) if os.path.isdir(log) else []
        if not fs:
            return dict(done=0, errors=['되돌릴 기록이 없어요'], sources=self._sources_view())
        path = os.path.join(log, fs[-1])
        pairs = json.load(open(path, encoding='utf-8'))
        n, errors = 0, []
        for old, new in reversed(pairs):
            try:
                if os.path.exists(old):
                    errors.append(f'{os.path.basename(old)}: 같은 이름이 이미 있어서 건너뜀'); continue
                os.rename(new, old); n += 1
            except Exception as e:
                errors.append(f'{os.path.basename(new)}: {e}')
        os.replace(path, path + '.되돌림')
        self._thumbs.clear(); self._prev.clear(); self._crop_cache.clear()
        return dict(done=n, errors=errors, sources=self.rescan(recursive))

    def has_rename_log(self):
        log = os.path.join(HERE, '이름정리_기록')
        return os.path.isdir(log) and any(f.endswith('.json') for f in os.listdir(log))

    def nose_status(self):
        ok = core.nose_available()
        return dict(ok=ok, why=None if ok else core._NOSE_ERR)

    def preview(self, path, params, maxw=1600, want_before=False, fx=None, quality='full'):
        """fx: {nose, nose_amt, nose_sens, show_mask}
        quality: 'fast' = 작은 크기 + AI 메우기 대신 빠른 메우기 (슬라이더 움직이는 동안 바로 보이게)
                 'full' = 실제 결과와 같은 방식 (손을 멈추면 이어서 다시 그림)
        얼굴·몸·배경 결과는 설정이 같으면 기억해 둬서, 색감 슬라이더만 바꿀 땐 다시 계산하지 않아요."""
        import head as _hmod, cv2 as _cvr
        if any((fx or {}).get(k) for k in ('erase', 'nose', 'head', 'widen', 'neck', 'faceshape', 'bg')):
            self._pgen = getattr(self, '_pgen', 0) + 1     # 새 요청이 오면 진행 중이던 정밀 미리보기는 버림
        gen = getattr(self, '_pgen', 0)
        try:
            with self._lock:
                if path not in self._prev:
                    # 항상 같은 크기로 기억 (예전엔 프리셋 썸네일(360px)이 먼저 불리면 미리보기 전체가 360px로 뭉개졌음)
                    im = Image.open(path).convert('RGB')
                    W, H = im.size
                    if W > PREV_W:
                        im = im.resize((PREV_W, round(H * PREV_W / W)), Image.LANCZOS)
                    self._prev = {k: v for k, v in list(self._prev.items())[-6:]}
                    self._prev[path] = dict(rgb=np.asarray(im, np.float32) / 255.0, before=_b64jpg(im), size=(W, H), im=im)
                c = self._prev[path]
            fx = fx or {}
            geo_on = any(fx.get(k) for k in ('nose', 'head', 'widen', 'neck', 'faceshape', 'bg')) or bool(fx.get('colors'))
            fast = quality == 'fast' and geo_on
            erase = bool(fx.get('erase')) and core.head_available()
            if erase:
                fast = False     # 인물 제거는 그림마다 한 번 만들어 기억해 두니 빠른 미리보기가 따로 필요 없음
            gkey = json.dumps({k: v for k, v in fx.items() if k != 'show_mask'}, sort_keys=True, ensure_ascii=False, default=str) + ('|fast' if fast else '|full')
            c_full = c
            hit = c.setdefault('geo', {}).get(gkey)
            if hit is None and erase:
                # 인물 제거: 인물을 지우고 빈자리를 배경으로 채운 그림 (다른 얼굴·몸 보정은 하지 않음)
                if 'erased' not in c:
                    if 'alpha' not in c:
                        c['alpha'] = _hmod.segment((c['rgb'] * 255 + 0.5).astype(np.uint8))
                    c['erased'] = _hmod.remove_person(c['rgb'], c['alpha'])
                er = c['erased']
                hit = (c['rgb'] if er is None else er, None, None, None, None, 'erase_full' if er is None else 'erased', None, None, None)
                c.setdefault('geo', {})[gkey] = hit
            if hit is not None:
                rgb, mask, color_mask, who, nose_info, head_info, shoulders, widen_warn, eyes_auto = hit
            else:
                if fast or geo_on:
                    # 오려내기·얼굴 찾기는 그림마다 한 번만
                    if 'L' not in c:
                        import face
                        c['L'] = face.landmarks(c['im'])
                    if 'alpha' not in c and core.head_available() and any(fx.get(k) for k in ('head', 'widen', 'neck', 'bg')):
                        c['alpha'] = _hmod.segment((c['rgb'] * 255 + 0.5).astype(np.uint8))
                if fast:
                    if 'fast' not in c or (c['fast'].get('alpha') is None and c.get('alpha') is not None):
                        H0, W0 = c['rgb'].shape[:2]
                        fw = min(W0, 760); fh_ = max(1, round(H0 * fw / W0)); r_ = fw / W0
                        im_s = c['im'].resize((fw, fh_), Image.BILINEAR)
                        c['fast'] = dict(rgb=np.asarray(im_s, np.float32) / 255.0, im=im_s, size=c['size'],
                                         L=(c['L'] * r_ if isinstance(c.get('L'), np.ndarray) else c.get('L')),
                                         alpha=(_cvr.resize(c['alpha'], (fw, fh_), interpolation=_cvr.INTER_AREA) if c.get('alpha') is not None else None))
                    c = c['fast']
                per = fx.get('per') or {}
                import touch as _tc0
                fx = _tc0.eff_fx(fx, per)        # 이 장만 ± 를 모든 장 값에 더함
                # 깨끗한 배경판: 그림마다 한 번(정밀 크기로) 만들고, 빠른 미리보기는 줄여서 같이 씀 → 미리보기 = 저장 결과
                moves = any(fx.get(k) for k in ('head', 'widen', 'neck')) or bool(per)
                if moves and c_full.get('alpha') is not None and 'plate' not in c_full:
                    _hmod.set_mode(None)
                    _hmod._mode.plate_quick = True      # 미리보기용은 한 번에(빠르게), 실제 저장은 조각내 선명하게
                    try:
                        c_full['plate'] = _hmod.make_plate(c_full['rgb'], c_full['alpha'])
                    finally:
                        _hmod._mode.plate_quick = False
                pl, ph = c_full.get('plate') or (None, None)
                if pl is not None and fast:
                    if 'plate' not in c:
                        H1, W1 = c['rgb'].shape[:2]
                        c['plate'] = (_cvr.resize(pl, (W1, H1), interpolation=_cvr.INTER_AREA),
                                      _cvr.resize(ph.astype(np.uint8), (W1, H1), interpolation=_cvr.INTER_NEAREST) > 0)
                    pl, ph = c['plate']
                _hmod.set_mode('fast' if fast else 'preview', c.get('alpha'))
                _hmod.set_plate(pl if moves else None, ph if moves else None)
                if per.get('off'):          # 이 장은 얼굴·몸 보정 빼기
                    fx = dict(fx, nose=False, faceshape=False, neck=False, head=False, widen=False)
                if per.get('widen_off'):
                    fx = dict(fx, widen=False)
                try:
                    rgb = c['rgb']
                    nose_info, mask, color_mask, who = None, None, None, None
                    eyes_auto = None
                    colors = fx.get('colors') or {}
                    if colors and core.nose_available():
                        import recolor, face
                        who = recolor.character_of(path, list(colors))
                        prof = colors.get(who) if who else None
                        has_cloth = any(c.get('on', True) for c in (prof or {}).get('clothes') or [])
                        if prof and ((prof.get('hair') or {}).get('on') or (prof.get('eyes') or {}).get('on') or has_cloth):
                            if 'L' not in c:
                                c['L'] = face.landmarks(c['im'])
                            # 이 장에서 직접 잡은 눈·머리 점 (화면 너비 기준 0..1 → 픽셀)
                            wpx = float(c['rgb'].shape[1])
                            e_fix = [[float(v) * wpx for v in e[:3]] for e in (per.get('eyes') or []) if e] or None
                            h_pts = [(float(p[0]) * wpx, float(p[1]) * wpx, int(p[2])) for p in (per.get('hair_pts') or []) if p and len(p) >= 3] or None
                            import ai as _ai
                            ctx = None
                            if _ai.available():
                                if 'ai' not in c_full:
                                    c_full['ai'] = _ai.Ctx(c_full['rgb'])     # 눈 위치·SAM 은 그림마다 한 번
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
                    head_info = None
                    shoulders = None
                    widen_warn = None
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
                        if c['L'] is None:
                            head_info = 'noface'
                        else:
                            if 'alpha' not in c:
                                c['alpha'] = head.segment((c['rgb'] * 255 + 0.5).astype(np.uint8))
                            rgb, _ = head.liquify(rgb, c['L'], float(fx['head_amt']), alpha=c['alpha'], fill=fx.get('head_fill', True) is not False, crown=float(fx.get('head_top', 0.15)))
                            head_info = 'done'
                    if fx.get('widen') and float(fx.get('widen_amt', 0)) > 0 and core.head_available():
                        import head, face
                        if 'L' not in c:
                            c['L'] = face.landmarks(c['im'])
                        if c['L'] is not None:
                            al = c.get('alpha') if not head_info == 'done' else None
                            rgb, winfo = head.widen(rgb, c['L'], float(fx['widen_amt']), alpha=al, sh_fix=per.get('sh'))
                            shoulders = (winfo or {}).get('shoulders')
                            widen_warn = (winfo or {}).get('warn')
                    import touch
                    if touch.has_ops(per):
                        # 이 장 손보기(핀·밀기·광택 지우개)는 얼굴·몸 보정 다음에
                        al_t = c.get('alpha') if (head_info != 'done' and not fx.get('widen')) else None
                        rgb = touch.apply(rgb, per, al_t, c.get('L') if isinstance(c.get('L'), np.ndarray) else None)
                        head_info = head_info or 'touched'
                    if fx.get('bg') and core.head_available() and (float(fx.get('bg_blur', 0)) > 0 or float(fx.get('bg_desat', 0)) > 0):
                        # 배경 흐림(인물 모드): 머리·어깨를 바꿨으면 바뀐 그림에서 다시 오려냄
                        import head, depth
                        al_bg = c.get('alpha') if (head_info not in ('done', 'touched') and not fx.get('widen')) else None
                        if al_bg is None:
                            al_bg = head.segment((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
                        rgb = depth.apply(rgb, al_bg, float(fx.get('bg_blur', 0.5)), float(fx.get('bg_desat', 0.25)))

                finally:
                    _hmod.set_mode(None)
                    _hmod.set_plate(None)
                    c = c_full
                if gen != getattr(self, '_pgen', 0) and not fast:
                    return dict(stale=True)
                g = c['geo']
                while len(g) >= 6:
                    g.pop(next(iter(g)))
                g[gkey] = (rgb, mask, color_mask, who, nose_info, head_info, shoulders, widen_warn, eyes_auto)
            p = core.clean_params(params)
            out = rgb if core.is_identity(p) else core.grade(rgb, p)
            nose_only = mask
            region = None
            if fx.get('show_mask'):
                # 색감 보정만 한 원본과 비교해서 그 외 기능(머리·어깨·색 바꾸기·코)으로 달라진 곳을 덩어리로 묶음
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
                    tint = o8.copy(); tint[region > 0] = (0.75 * tint[region > 0] + 0.25 * np.array([255, 59, 48])).astype(np.uint8)
                    _cv.drawContours(tint, cnts, -1, (255, 46, 64), max(2, out.shape[1] // 500))
                    out = tint.astype(np.float32) / 255
                if nose_only is None:
                    mask = None
            if mask is not None and fx.get('show_mask'):
                import cv2
                hard = (mask > 0.3).astype(np.uint8)
                k = max(2, round(rgb.shape[1] / 600))
                edge = cv2.dilate(hard, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) - cv2.dilate(hard, np.ones((3, 3), np.uint8))
                ys, xs = np.nonzero(hard)
                out = out.copy()
                out[edge > 0] = [1.0, 0.18, 0.25]
                if len(xs):   # 작은 점이라 잘 보이게 바깥에 원도 그림
                    import cv2 as _c
                    o8 = (out * 255).astype(np.uint8)
                    hard_n = (nose_only > 0.3).astype(np.uint8) if nose_only is not None else np.zeros_like(hard)
                    n_, lab_, st_, cen_ = _c.connectedComponentsWithStats(hard_n, 8)
                    small = (rgb.shape[0] * rgb.shape[1]) * 0.002     # 코 광택 같은 작은 점만 동그라미
                    for i in range(1, n_):
                        if st_[i, 4] > small:
                            continue
                        r = int(max(st_[i, 2], st_[i, 3]) / 2 + 8 * k)
                        _c.circle(o8, tuple(int(v) for v in cen_[i]), r, (255, 46, 64), max(1, k))
                    out = o8.astype(np.float32) / 255
            # 어깨 점은 화면(바뀐 곳)에서 끌 수 있는 점으로 그려요
            o_im = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
            if o_im.size[0] > maxw:          # 프리셋 썸네일 같은 작은 요청은 결과만 줄여서
                o_im = o_im.resize((maxw, max(1, round(o_im.size[1] * maxw / o_im.size[0]))), Image.BILINEAR)
            after = _b64jpg(o_im)
            shn = None
            if shoulders:
                wr = float(rgb.shape[1])
                shn = [[shoulders['l'][0] / wr, shoulders['l'][1] / wr], [shoulders['r'][0] / wr, shoulders['r'][1] / wr]]
            return dict(after=after, before=c['before'] if want_before else None, w=c['size'][0], h=c['size'][1], nose=nose_info, head=head_info, who=who, widen_warn=widen_warn, fast=fast, sh=shn, sh_unsure=bool(shoulders and shoulders.get('unsure')), eyes=eyes_auto, hair=c_full.get('hair_auto'), hair_ai=_ai_ok())
        except Exception as e:
            _log_error('미리보기', e)
            return dict(error=str(e))

    # ---------------------------------------------------------- 배치
    def start(self, params, opts):
        if self._running:
            return False
        # 폴더마다 따로 정한 설정이 있으면 그 폴더는 그 설정으로 (같은 설정끼리 묶어서 차례로 처리)
        fc = self._settings.get('folder_cfg', {})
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
            groups[key]['jobs'] += [(f, src['path']) for f in src['files']]
        groups = [g for g in groups.values() if g['jobs']]
        if not groups:
            return False
        per = self._settings.get('per') or {}
        for g in groups:
            g['opts'] = dict(g['opts'], per_image={f: per[f] for f, _ in g['jobs'] if f in per})
        self._cancel.clear()
        self._running = True
        threading.Thread(target=self._run_groups, args=(groups,), daemon=True).start()
        return True

    def _run_groups(self, groups):
        """설정 묶음별로 차례로 처리하고, 진행률·결과는 하나로 합쳐서 보여줌"""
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
                d.update(n=done_before[0] + st['n'], total=total, current=st.get('current', ''), eta=None,
                         elapsed=time.time() - t0)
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
            agg['outputs_n'] = len((self._settings.get('last_run') or {}).get('items', []))
            agg['total'] = total
            agg['elapsed'] = time.time() - t0
            agg['cancelled'] = self._cancel.is_set()
            root = groups[0]['jobs'][0][1]
            o = groups[0]['opts']
            if o.get('mode') == 'inplace':
                agg['open'] = root if os.path.isdir(root) else os.path.dirname(root)
            else:
                agg['open'] = os.path.dirname(core.out_path_for(groups[0]['jobs'][0][0], root, 'new', o.get('out_dir')))
            agg.pop('t0', None)
            self._push('onFinished', agg)
        except Exception as e:
            self._push('onFinished', dict(error=str(e), trace=traceback.format_exc()))
        finally:
            self._running = False

    def cancel(self):
        self._cancel.set()
        return True

    # ---------------------------------------------------------- 결과 훑어보기 · 손으로 고치기
    def _remember_run(self, groups_out):
        """방금 처리한 장 목록을 기억 (앱을 껐다 켜도 '지난 결과 훑어보기' 가능)"""
        items, gs = [], []
        for gi, (params, opts, outs, review) in enumerate(groups_out):
            gs.append(dict(params=params, opts={k: v for k, v in opts.items() if k != 'pairs'}))
            for o in outs or []:
                nm = os.path.join(os.path.basename(os.path.dirname(o['src'])), os.path.basename(o['src']))
                items.append(dict(o, g=gi, warn=any(str(r).startswith(nm) for r in review or [])))
        if not items:
            return
        items.sort(key=lambda x: (not x['warn'], x['dst']))
        self._settings['last_run'] = dict(items=items, groups=gs, t=time.time())
        self._write()

    def review_list(self):
        lr = self._settings.get('last_run') or {}
        return [dict(i=i, name=os.path.basename(it['dst']), folder=os.path.basename(os.path.dirname(it['dst'])), warn=bool(it.get('warn')), edited=it.get('edited'))
                for i, it in enumerate(lr.get('items', [])) if os.path.exists(it['dst'])]

    def review_thumb(self, i, which='after', size=320):
        try:
            it = self._settings['last_run']['items'][int(i)]
            p = it['dst'] if which == 'after' else it['orig']
            key = (p, os.path.getmtime(p), size)
            tc = self.__dict__.setdefault('_rv_thumbs', {})
            if key not in tc:
                im = Image.open(p)
                im.draft('RGB', (size * 2, size * 2))
                im = im.convert('RGB')
                im.thumbnail((size, size), Image.LANCZOS)
                if len(tc) > 600:
                    tc.clear()
                tc[key] = _b64jpg(im, 84)
            return tc[key]
        except Exception:
            return ''

    def review_redo(self, i, kind):
        """kind: 'plain' = 얼굴·몸 보정만 빼고 다시 (색감·배경·확대는 그대로) / 'full' = 그때 설정 그대로 다시"""
        if self._running:
            return dict(ok=False, why='처리가 끝난 뒤에 할 수 있어요')
        try:
            lr = self._settings['last_run']; it = lr['items'][int(i)]; g = lr['groups'][it['g']]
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
            self._write()
            return dict(ok=True)
        except Exception as e:
            _log_error('다시 처리', e)
            return dict(ok=False, why=str(e))

    def edit_open(self, i, maxw=1600):
        """손으로 고치기 시작: 보정된 결과 그림을 열고 캐릭터를 한 번 오려 둠"""
        import head
        it = self._settings['last_run']['items'][int(i)]
        im = Image.open(it['dst']).convert('RGB')
        W, H = im.size
        sm = im.resize((maxw, round(H * maxw / W)), Image.LANCZOS) if W > maxw else im
        rgb = np.asarray(sm, np.float32) / 255.0
        alpha = head.segment((rgb * 255 + 0.5).astype(np.uint8)) if core.head_available() else None
        self._ed = dict(i=int(i), rgb=rgb, alpha=alpha)
        return dict(before=_b64jpg(sm), w=W, h=H)

    def edit_render(self, strokes, char_only=True):
        import head
        e = getattr(self, '_ed', None)
        if not e:
            return dict(error='열린 그림이 없어요')
        try:
            head.set_mode('fast', e['alpha'])
            try:
                out = head.brush_apply(e['rgb'], e['alpha'], strokes, char_only)
            finally:
                head.set_mode(None)
            return dict(after=_b64jpg(Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))))
        except Exception as ex:
            _log_error('손으로 고치기', ex)
            return dict(error=str(ex))

    def edit_save(self, strokes, char_only=True):
        """원래 크기로 다시 계산해서 결과 파일에 덮어씀 (AI 메우기까지)"""
        import head
        e = getattr(self, '_ed', None)
        if not e:
            return dict(ok=False, why='열린 그림이 없어요')
        try:
            it = self._settings['last_run']['items'][e['i']]
            dst = it['dst']
            im, meta = core.open_image(dst)
            a_ch = im.getchannel('A') if im.mode == 'RGBA' else None
            rgb = np.asarray(im.convert('RGB'), np.float32) / 255.0
            alpha = head.segment((rgb * 255 + 0.5).astype(np.uint8)) if (char_only and core.head_available()) else None
            out = head.brush_apply(rgb, alpha, strokes, char_only)
            res = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
            if a_ch is not None:
                res.putalpha(a_ch)
            tmp = dst + '.보정중' + os.path.splitext(dst)[1]
            core.save_image(res, tmp, meta, False)
            os.replace(tmp, dst)
            it['edited'] = 'manual'
            self._write()
            return dict(ok=True)
        except Exception as ex:
            _log_error('손으로 고치기 저장', ex)
            return dict(ok=False, why=str(ex))

    def _push(self, fn, data):
        try:
            self._win.evaluate_js(f'{fn}({json.dumps(data, ensure_ascii=False)})')
        except Exception:
            pass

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
            st['outputs_n'] = len((self._settings.get('last_run') or {}).get('items', []))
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
            self._running = False

    def open_folder(self, path):
        if path and os.path.exists(path):
            if sys.platform == 'win32':
                os.startfile(path)
            else:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', path])
        return True

    # ---------------------------------------------------------- 창
    def win_close(self):
        _note_close('앱 안 닫기 버튼')
        self._cancel.set()
        threading.Thread(target=self._win.destroy, daemon=True).start()

    def win_min(self):
        self._win.minimize()

    def win_max(self):
        # 테두리 없는 창은 윈도우 '최대화'를 하면 작업 표시줄(시작 버튼)까지 덮어요 → 작업 영역(작업 표시줄 뺀 곳)에 직접 맞춰요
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
                    r = wintypes.RECT(); u32.GetWindowRect(hwnd, ctypes.byref(r))
                    self._prev_rect = (r.left, r.top, r.right - r.left, r.bottom - r.top)

                    class MI(ctypes.Structure):
                        _fields_ = [('cbSize', wintypes.DWORD), ('rcMonitor', wintypes.RECT), ('rcWork', wintypes.RECT), ('dwFlags', wintypes.DWORD)]
                    u32.MonitorFromWindow.restype = wintypes.HMONITOR
                    mi = MI(); mi.cbSize = ctypes.sizeof(MI)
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
        self._win.resize(int(max(980, w)), int(max(640, h)))

    def win_size(self):
        return [self._win.width, self._win.height]


def _app_identity():
    """작업 표시줄에서 파이썬이 아니라 '보정 작업실' 로 보이게 (고정 가능)"""
    if sys.platform != 'win32':
        return
    try:
        import taskbar
        taskbar.set_process_id()
    except Exception as e:
        _log_error('앱 ID', e)
    try:   # 시작 메뉴 바로가기 (pywin32 가 있을 때만; 없어도 창에 직접 붙이는 방식으로 고정은 됨)
        import shortcut
        d, s = shortcut.paths()
        shortcut.make(s)
    except Exception:
        pass


def _tag_window(win):
    """작업 표시줄에 고정할 때 쓰일 앱 ID·실행 명령·팔레트 아이콘을 창에 붙임"""
    try:
        import taskbar
        hwnd = int(str(win.native.Handle.ToInt64()))
        taskbar.tag_window(hwnd)
    except Exception as e:
        _log_error('작업 표시줄 아이콘', e)


def _set_icon(win):
    """창·작업 표시줄 아이콘"""
    try:
        import ctypes
        hwnd = int(str(win.native.Handle.ToInt64()))
        ico = os.path.join(HERE, 'icon.ico')
        u32 = ctypes.windll.user32
        u32.LoadImageW.restype = ctypes.c_void_p
        big = u32.LoadImageW(None, ico, 1, 256, 256, 0x10)     # IMAGE_ICON, LR_LOADFROMFILE
        small = u32.LoadImageW(None, ico, 1, 32, 32, 0x10)
        u32.SendMessageW(ctypes.c_void_p(hwnd), 0x80, 1, ctypes.c_void_p(big))    # WM_SETICON, ICON_BIG
        u32.SendMessageW(ctypes.c_void_p(hwnd), 0x80, 0, ctypes.c_void_p(small))  # ICON_SMALL
    except Exception:
        pass


def _round_corners(win):
    """윈도우 11: 둥근 모서리"""
    try:
        import ctypes
        hwnd = int(str(win.native.Handle.ToInt64()))
        pref = ctypes.c_int(2)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), 4)
    except Exception:
        pass


def _fit_to_screen(win):
    """창이 화면(작업 표시줄 뺀 영역)보다 크면 줄이고 가운데로. 125~150% 배율 노트북에서 아래가 잘리던 문제"""
    try:
        import ctypes
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(str(win.native.Handle.ToInt64())))

        class MI(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.DWORD), ('rcMonitor', wintypes.RECT), ('rcWork', wintypes.RECT), ('dwFlags', wintypes.DWORD)]
        u32.MonitorFromWindow.restype = wintypes.HMONITOR
        mon = u32.MonitorFromWindow(hwnd, 2)                  # MONITOR_DEFAULTTONEAREST
        mi = MI(); mi.cbSize = ctypes.sizeof(MI)
        if not u32.GetMonitorInfoW(mon, ctypes.byref(mi)):
            return
        wk = mi.rcWork
        ww, wh = wk.right - wk.left, wk.bottom - wk.top
        r = wintypes.RECT(); u32.GetWindowRect(hwnd, ctypes.byref(r))
        w, h = r.right - r.left, r.bottom - r.top
        nw, nh = min(w, int(ww * 0.96)), min(h, int(wh * 0.96))
        x = wk.left + (ww - nw) // 2
        y = wk.top + (wh - nh) // 2
        u32.SetWindowPos(hwnd, None, x, y, nw, nh, 0x0014)   # SWP_NOZORDER | SWP_NOACTIVATE
    except Exception as e:
        _log_error('창 크기 맞추기', e)


_CLOSE = {'why': None}


def _note_close(why):
    """앱이 왜 닫히는지 기억 (꺼짐 원인을 오류.log 로 구분하려고)"""
    if not _CLOSE['why']:
        _CLOSE['why'] = why


def _log_line(msg):
    try:
        with open(os.path.join(HERE, '오류.log'), 'a', encoding='utf-8') as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def _watch_engine(win):
    """화면(WebView2) 쪽 프로세스가 죽으면 기록하고, 그림 그리는 쪽이면 화면을 다시 불러와 살림.
    .NET 쪽 처리 안 된 오류도 오류.log 에 남김."""
    def failed(sender, args):
        kind = str(args.ProcessFailedKind)
        try:
            reason = str(args.Reason)
        except Exception:
            reason = ''
        _log_line(f'화면 엔진 문제: {kind} {reason}')
        if 'Browser' in kind:
            _note_close(f'화면 엔진(WebView2) 꺼짐: {kind}')
            return
        try:
            sender.Reload()       # 화면이 하얗게 멈추는 대신 다시 그림 (작업 목록은 파이썬 쪽에 남아 있음)
            _log_line('화면 다시 불러옴')
        except Exception as e:
            _log_error('화면 다시 불러오기', e)

    def hook():
        try:
            win.native.browser.webview.CoreWebView2.ProcessFailed += failed
        except Exception as e:
            _log_error('화면 엔진 감시 걸기', e)

    def later():
        # CoreWebView2 는 화면이 다 뜬 뒤에 생기고, 창을 만든 스레드에서만 건드릴 수 있어요
        try:
            win.events.loaded.wait(60)
            import System
            win.native.Invoke(System.Action(hook))
        except Exception as e:
            _log_error('화면 엔진 감시 걸기', e)
    threading.Thread(target=later, daemon=True).start()
    try:
        import System
        def unhandled(sender, args):
            _log_line(f'.NET 처리 안 된 오류: {args.ExceptionObject}')
        System.AppDomain.CurrentDomain.UnhandledException += unhandled
    except Exception:
        pass


def _crash_log():
    """갑자기 꺼질 때(파이썬 밖에서 터지는 오류 포함) 원인을 오류.log 에 남김"""
    try:
        import faulthandler
        f = open(os.path.join(HERE, '오류.log'), 'a', encoding='utf-8')
        f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 앱 시작 v{APP_VERSION}\n"); f.flush()
        faulthandler.enable(f, all_threads=True)
        globals()['_crash_file'] = f
        if sys.stderr is None:
            # pythonw 로 켜면 화면 없는 프로그램이라 부품(mediapipe 등)이 죽기 직전 남기는 말이 사라짐 → 오류.log 로
            os.environ.setdefault('GLOG_minloglevel', '2')       # 평소 경고 줄은 빼고 오류만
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
    try:   # 어깨 찾기용 자세 인식 모델이 없으면 뒤에서 받아둠 (받는 동안엔 실루엣 방식)
        import shoulder
        shoulder.download_async()
    except Exception as e:
        _log_error('자세 인식 모델 받기', e)
    import webview
    from webview.dom import DOMEventHandler
    api = Api()
    win = webview.create_window('보정 작업실', os.path.join(HERE, 'ui', 'index.html'), js_api=api,
                                width=1360, height=860, min_size=(900, 560), frameless=True, easy_drag=False,
                                background_color='#ECECEC', text_select=False,
                                hidden=(sys.platform == 'win32'))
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
        w.events.shown.wait(20)        # 창 핸들이 생길 때까지 (숨긴 채로 한 번 만들어짐)
        # 창을 보이기 전에 작업 표시줄 정보를 붙여야 고정할 때 팔레트 아이콘으로 고정돼요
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
            w.events.closing += lambda: _note_close('창 바깥에서 닫힘 (작업 표시줄·Alt+F4 등)')
        except Exception:
            pass
        if sys.platform == 'win32':
            _watch_engine(w)
        noop = lambda e: None
        w.dom.document.events.dragenter += DOMEventHandler(noop, True, True)
        w.dom.document.events.dragover += DOMEventHandler(noop, True, True, debounce=500)
        w.dom.document.events.drop += DOMEventHandler(on_drop, True, True)

    import atexit, gpu
    atexit.register(gpu.unmark)          # 정상으로 닫으면 '그래픽카드 쓰다 꺼짐' 표시를 지움
    atexit.register(lambda: _log_line(f"앱 종료: {_CLOSE['why'] or '이유 모름 (창이 스스로 닫힘)'}"))
    ico = os.path.join(HERE, 'icon.ico')
    try:   # 창·작업 표시줄 아이콘 (이걸 안 주면 파이썬 아이콘이 들어감)
        webview.start(bind, win, gui='edgechromium' if sys.platform == 'win32' else None, debug=False, icon=ico)
    except TypeError:
        webview.start(bind, win, gui='edgechromium' if sys.platform == 'win32' else None, debug=False)


if __name__ == '__main__':
    main()
