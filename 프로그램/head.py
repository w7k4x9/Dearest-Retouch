"""머리 크기 줄이기.
1) 캐릭터 영역을 애니 전용 분할 모델(isnetis)로 오려내고
2) 턱 끝을 기준으로 머리 쪽만 작게 줄이고(목·몸으로 갈수록 자연스럽게 원래 크기)
3) 머리가 줄어서 드러난 빈 배경은 LaMa 로 새로 채워요. 배경을 늘려서 채우지 않아서 직선이 휘지 않아요."""
import os, threading
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SEG_MODEL = os.path.join(HERE, 'models', 'anime_seg.onnx')
LAMA_MODEL = os.path.join(HERE, 'models', 'lama.onnx')
_sess = {}
_lock = threading.Lock()
_mode = threading.local()   # 미리보기 모드: 'fast'(빠른 메우기·오려내기 재사용) / 'preview'(조각 나누기 없이) / None(실제 저장)


def set_mode(mode, alpha=None):
    _mode.v = mode
    _mode.alpha = alpha


def set_plate(plate=None, hole=None):
    """그림마다 한 번 만든 '깨끗한 배경판'(캐릭터를 통째로 지우고 메운 배경)을 등록.
    등록돼 있으면 모든 변형(머리·목·어깨·핀·밀기)이 이 배경판 위에 캐릭터 층만 옮겨 올려요."""
    _mode.plate = plate
    _mode.plate_hole = hole


def make_plate(rgb, alpha, fast=False):
    """캐릭터(머리카락 옅은 끝까지)를 넉넉하게 통째로 지우고 배경만 보고 메운 배경판.
    움직인 근처만 조금씩 메우면 남은 머리카락을 보고 AI 가 머리를 이어 그려서 '유령 머리'가 생겨요."""
    h, w = alpha.shape[:2]
    m = clean_matte(alpha)
    r = max(4, int(round(0.012 * max(h, w))))
    base = ((alpha > 0.03) | (m > 0.02)).astype(np.uint8)
    hole = cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    if hole.mean() > 0.92:
        return None, None                      # 인물이 화면을 꽉 채움: 배경판을 만들 재료가 없음
    if fast:
        plate = _pushpull(rgb, hole)
    else:
        # 한 번에 메우기: 그림 전체 맥락을 봐서 벽·창틀이 자연스럽게 이어짐 (조각내 메우기는 큰 구멍에서 회색 얼룩이 생겼음)
        plate = inpaint(rgb, hole)
    return plate.astype(np.float32), hole


def remove_person(rgb, alpha):
    """인물 제거: 인물(머리카락 옅은 끝까지)을 넉넉하게 지우고 그 자리를 배경으로 채운 그림.
    그림 전체를 정사각형으로 맞춰(비율 그대로, 빈 곳은 거울로 채움) LaMa 에 한 번에 넣어요.
    예전 배경판처럼 직사각형을 512 정사각형으로 눌러 넣으면 배경이 찌그러진 채로 채워져 흐리고 줄무늬가 생겼어요.
    인물이 화면을 거의 다 덮으면(배경 재료가 없음) None."""
    h, w = alpha.shape[:2]
    m = clean_matte(alpha)
    r = max(4, int(round(0.012 * max(h, w))))
    base = ((alpha > 0.03) | (m > 0.02)).astype(np.uint8)
    hole = cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    if hole.mean() > 0.92 or not hole.any():
        return None
    S = max(h, w)
    pad = ((0, S - h), (0, S - w))
    im = np.pad(rgb.astype(np.float32), pad + ((0, 0),), mode='reflect')
    hm = np.pad(hole.astype(np.float32), pad, mode='reflect')
    i5 = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    m5 = (cv2.resize(hm, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.01).astype(np.float32)
    out = _run(LAMA_MODEL, {'image': np.ascontiguousarray(i5.transpose(2, 0, 1)[None].astype(np.float32)),
                            'mask': np.ascontiguousarray(m5[None, None])})[0][0].transpose(1, 2, 0)
    if out.max() > 2: out = out / 255.0
    out = cv2.resize(np.clip(out, 0, 1).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)[:h, :w]
    soft = np.maximum(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5), hole)[..., None]
    return np.clip(rgb * (1 - soft) + out * soft, 0, 1).astype(np.float32)


def _plate_for(rgb):
    P = getattr(_mode, 'plate', None)
    if P is None or P.shape[:2] != rgb.shape[:2]:
        return None, None
    return P, _mode.plate_hole


def _fast():
    return getattr(_mode, 'v', None) == 'fast'


def _reuse():
    """미리보기(빠른·정밀 둘 다): 처음에 오린 캐릭터·찾은 어깨·머리 범위를 다시 계산하지 않고 재사용"""
    return getattr(_mode, 'v', None) in ('fast', 'preview')


def _cheap_fill():
    """AI(LaMa) 대신 주변 색으로 메우기: 빠른 미리보기, 그리고 그래픽카드가 꺼져 있을 때의 정밀 미리보기
    (CPU 로 LaMa 를 돌리면 한 번에 수 초~수십 초라 미리보기가 컴퓨터를 붙잡아요. 실제 저장은 항상 AI 로 메움)"""
    m = getattr(_mode, 'v', None)
    if m == 'fast':
        return True
    if m == 'preview':
        try:
            import gpu
            return not gpu.USE
        except Exception:
            return True
    return False


def _pushpull(rgb, mask, unknown=None):
    """빈 곳을 주변 색으로 매끈하게 메움 (피라미드 방식, 아주 빠름). unknown: 색을 가져오면 안 되는 곳(캐릭터)"""
    w = (~(mask if unknown is None else (mask | unknown))).astype(np.float32)
    lv = []
    c = rgb.astype(np.float32) * w[..., None]
    ww = w
    while min(c.shape[:2]) > 4:
        lv.append((c, ww))
        H, W = c.shape[:2]
        size = ((W + 1) // 2, (H + 1) // 2)
        c = cv2.resize(c, size, interpolation=cv2.INTER_AREA)
        ww = cv2.resize(ww, size, interpolation=cv2.INTER_AREA)
    col = c / np.maximum(ww, 1e-6)[..., None]
    for c_l, w_l in reversed(lv):
        up = cv2.resize(col, (c_l.shape[1], c_l.shape[0]), interpolation=cv2.INTER_LINEAR)
        known = c_l / np.maximum(w_l, 1e-6)[..., None]
        a = np.clip(w_l * 1.0, 0, 1)[..., None]
        col = known * a + up * (1 - a)
    res = rgb.copy()
    res[mask] = np.clip(col[mask], 0, 1)
    return res


def available():
    return os.path.exists(SEG_MODEL) and os.path.exists(LAMA_MODEL)


def reset_sessions():
    """그래픽카드 사용을 켜고 끌 때 모델을 새로 불러오게"""
    with _lock:
        _sess.clear()


def _session(path):
    with _lock:
        if path not in _sess:
            import onnxruntime as ort
            import gpu
            provs = gpu.gpu_providers()
            so = ort.SessionOptions()
            s = None
            for p in provs + ['CPUExecutionProvider']:
                try:
                    if p == 'DmlExecutionProvider':
                        so.enable_mem_pattern = False
                        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    s = ort.InferenceSession(path, so, providers=[p]); break
                except Exception:
                    continue
            _sess[path] = (s, threading.Lock())
        return _sess[path]


def _run(path, feeds):
    """모델 실행. 그래픽카드(DirectML 등)에서 실패하면 CPU 로 바꿔서 다시 실행."""
    import gpu
    s, lk = _session(path)
    try:
        if gpu.uses_gpu(s):
            gpu.mark()
            with gpu.LOCK:
                return s.run(None, feeds)
        with lk:
            return s.run(None, feeds)
    except Exception:
        if 'CPUExecutionProvider' == s.get_providers()[0]:
            raise
        import onnxruntime as ort
        with _lock:
            cpu = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
            _sess[path] = (cpu, threading.Lock())
        with _sess[path][1]:
            return cpu.run(None, feeds)


def segment(rgb_u8, size=1024):
    """캐릭터 알파 (H,W) float 0..1"""
    h, w = rgb_u8.shape[:2]
    a0 = getattr(_mode, 'alpha', None)
    if _reuse() and a0 is not None and a0.shape == (h, w):
        return a0                      # 미리보기: 처음에 오린 것 재사용
    r = size / max(h, w); nh, nw = int(h * r), int(w * r)
    img = np.zeros((size, size, 3), np.float32)
    ph, pw = (size - nh) // 2, (size - nw) // 2
    img[ph:ph + nh, pw:pw + nw] = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    m = _run(SEG_MODEL, {'img': np.ascontiguousarray(img.transpose(2, 0, 1)[None])})[0][0, 0]
    return np.clip(cv2.resize(m[ph:ph + nh, pw:pw + nw], (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)


def inpaint(rgb, mask):
    """rgb float 0..1, mask bool. 마스크 주변을 정사각형으로 잘라 512 로 LaMa 돌린 뒤 마스크 부분만 붙임."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return rgb
    if _cheap_fill():                  # 미리보기: AI 대신 주변 색으로 메움
        return _pushpull(rgb, mask.astype(bool))
    h, w = mask.shape
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * 1.6) + 32
    side = min(side, max(h, w))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    X0 = int(np.clip(cx - side // 2, 0, max(0, w - side))); Y0 = int(np.clip(cy - side // 2, 0, max(0, h - side)))
    X1, Y1 = min(w, X0 + side), min(h, Y0 + side)
    crop = rgb[Y0:Y1, X0:X1]; cm = mask[Y0:Y1, X0:X1].astype(np.float32)
    ch, cw = crop.shape[:2]
    im512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
    m512 = (cv2.resize(cm, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.01).astype(np.float32)
    out = _run(LAMA_MODEL, {'image': np.ascontiguousarray(im512.transpose(2, 0, 1)[None].astype(np.float32)),
                            'mask': np.ascontiguousarray(m512[None, None])})[0][0]
    out = out.transpose(1, 2, 0)
    if out.max() > 2: out = out / 255.0
    out = cv2.resize(np.clip(out, 0, 1).astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(cm, (0, 0), 1.5)
    soft = np.maximum(soft, cm)[..., None]
    res = rgb.copy()
    res[Y0:Y1, X0:X1] = crop * (1 - soft) + out * soft
    return res


def inpaint_tiled(rgb, mask, win=640):
    """얇고 긴 빈자리(머리 둘레 띠 등)용: 빈자리를 따라 원래 해상도에 가까운 조각으로 나눠 LaMa 로 채움.
    한 번에 크게 줄여서 채우면 흐려지기 때문."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return rgb
    h, w = mask.shape
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    if max(x1 - x0, y1 - y0) * 1.6 + 32 <= win:
        return inpaint(rgb, mask)
    win = min(win, max(h, w))
    step = int(win * 0.7)
    res = rgb.copy()
    left = mask.copy()
    for Y0 in list(range(max(0, y0 - win // 4), max(1, y1 + 1), step)):
        for X0 in list(range(max(0, x0 - win // 4), max(1, x1 + 1), step)):
            X0c = int(np.clip(X0, 0, max(0, w - win))); Y0c = int(np.clip(Y0, 0, max(0, h - win)))
            sub = left[Y0c:Y0c + win, X0c:X0c + win]
            if sub.sum() < 20:
                continue
            # 이 조각 가운데 부분의 빈자리만 채우고(가장자리는 다음 조각이 채움), 채운 곳은 다음 조각의 재료가 됨
            core = np.zeros_like(sub)
            mgn = win // 8
            core[mgn:win - mgn, mgn:win - mgn] = True
            if X0c == 0: core[:, :mgn] = True
            if Y0c == 0: core[:mgn, :] = True
            if X0c + win >= w: core[:, -mgn:] = True
            if Y0c + win >= h: core[-mgn:, :] = True
            m = np.zeros_like(left); m[Y0c:Y0c + win, X0c:X0c + win] = sub
            filled = _inpaint_box(res, m, X0c, Y0c, min(w, X0c + win), min(h, Y0c + win))
            done = np.zeros_like(left); done[Y0c:Y0c + win, X0c:X0c + win] = sub & core
            soft = cv2.GaussianBlur(done.astype(np.float32), (0, 0), 1.5)
            soft = np.maximum(soft, done)[..., None]
            res = res * (1 - soft) + filled * soft
            left &= ~done
    if left.sum() > 20:
        res = inpaint(res, left)
    return res


def _inpaint_box(rgb, mask, X0, Y0, X1, Y1):
    crop = rgb[Y0:Y1, X0:X1]; cm = mask[Y0:Y1, X0:X1].astype(np.float32)
    ch, cw = crop.shape[:2]
    im512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
    m512 = (cv2.resize(cm, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.01).astype(np.float32)
    out = _run(LAMA_MODEL, {'image': np.ascontiguousarray(im512.transpose(2, 0, 1)[None].astype(np.float32)),
                            'mask': np.ascontiguousarray(m512[None, None])})[0][0]
    out = out.transpose(1, 2, 0)
    if out.max() > 2: out = out / 255.0
    out = cv2.resize(np.clip(out, 0, 1).astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
    res = rgb.copy()
    res[Y0:Y1, X0:X1] = out
    return res


def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _palette(lab, sel, k=6):
    pts = lab[sel]
    if len(pts) < 50:
        return None
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 20000, replace=False)]
    k = min(k, len(pts))
    _, _, c = cv2.kmeans(pts.astype(np.float32), k, None,
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    return c


def _pdist(lab, centers):
    d = np.full(lab.shape[:2], 1e9, np.float32)
    for c in centers:
        d = np.minimum(d, np.linalg.norm((lab - c) * [0.6, 1, 1], axis=-1))
    return d


def _hair_match(rgb, alpha, sure_top, body):
    """정수리 머리카락 색과 비슷하고, 몸(옷) 색보다는 머리카락 쪽에 더 가까운 곳 0..1"""
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    hc = _palette(lab, sure_top & (alpha > 0.6))
    if hc is None:
        return None
    dh = _pdist(lab, hc)
    m = 1 - _ss((dh - 9.0) / 8.0)
    bc = _palette(lab, body & (alpha > 0.6))
    if bc is not None:
        db = _pdist(lab, bc)
        m = m * _ss((db - dh + 2.0) / 6.0)          # 옷 색에 더 가까우면 제외
    return cv2.morphologyEx(m.astype(np.float32), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


_wm_cache = {}
_hold_cache = {}
_dbg = {}
NECK_HOLD = True


def _skin_mask(rgb, L, alpha, fh):
    """얼굴 아래쪽 피부색(그늘 포함)과 같은 곳 (uint8 0/1)"""
    try:
        h, w = alpha.shape
        chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
        up = (top - chin) / (np.linalg.norm(top - chin) + 1e-6)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        vf = ((xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]) / fh
        lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
        fm = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fm, [np.round(L[_FACE_OVAL, :2]).astype(np.int32)], 1)
        pc = _palette(lab, (fm > 0) & (vf > 0.05) & (vf < 0.45) & (alpha > 0.6), k=6)
        if pc is None:
            return None
        sk = ((_pdist(lab, pc) < 10.0) & (alpha > 0.5)).astype(np.uint8)
        k = max(3, int(0.02 * fh)) | 1
        return cv2.morphologyEx(sk, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    except Exception:
        return None


def hair_hold(rgb, alpha, L):
    """머리카락 고정 지도 0..1 (몸 보정이 머리카락을 끌고 가지 않게). 정수리 머리카락 색 기준."""
    try:
        key = (rgb.shape, np.round(np.asarray(L)[[1, 10, 152]], 1).tobytes(), hash(np.ascontiguousarray(rgb[::9, ::9]).tobytes()))
        if key in _hold_cache:
            return _hold_cache[key]
        h, w = rgb.shape[:2]
        chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
        fh = float(np.linalg.norm(top - chin)); up = (top - chin) / (fh + 1e-6); rt = np.array([-up[1], up[0]], np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        vv = ((xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]) / fh
        uu = np.abs((xx - chin[0]) * rt[0] + (yy - chin[1]) * rt[1]) / fh
        fm = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fm, [np.round(L[_FACE_OVAL, :2]).astype(np.int32)], 1)
        # 머리카락 아닌 쪽 색: 옷 + 얼굴 아래쪽 피부(그늘 포함) → 목 그늘을 검은 머리로 잘못 잡지 않게
        skin = (fm > 0) & (vv < 0.45) & (vv > 0.05)
        # 몸 보정용은 '확실한 머리카락'만: 머리 색에 아주 가깝고, 피부·옷 색과는 분명히 다른 곳
        lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
        hc = _palette(lab, (vv > 1.05) & (uu < 1.1) & (alpha > 0.6))
        bc = _palette(lab, (((vv < -0.8) & (vv > -2.0) & (uu < 1.8)) | skin) & (alpha > 0.6), k=8)
        if hc is None or bc is None:
            r = None
        else:
            dh = _pdist(lab, hc); db = _pdist(lab, bc)
            hair = ((dh < 9.0) & (db - dh > 3.0) & (alpha > 0.3)).astype(np.uint8)
            hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # 정수리 머리와 이어진 덩어리만 (팔·옷 무늬처럼 떨어진 곳 제외)
            n_, lab_ = cv2.connectedComponents(cv2.dilate(hair, np.ones((5, 5), np.uint8)), connectivity=8)
            topm = ((vv > 1.05) & (uu < 1.1)) & (lab_ > 0)
            keep = np.unique(lab_[topm]); keep = keep[keep > 0]
            hair = (np.isin(lab_, keep) & (hair > 0)).astype(np.float32)
            hair[fm > 0] = 0                 # 얼굴 피부는 머리카락이 아님
            r = np.clip(cv2.GaussianBlur(cv2.dilate(hair, np.ones((5, 5), np.uint8)), (0, 0), max(1.5, 0.015 * fh)), 0, 1)
        if len(_hold_cache) > 6:
            _hold_cache.clear()
        _hold_cache[key] = r
        return r
    except Exception:
        return None


def weight_map(shape, L, rgb=None, alpha=None):
    if _reuse():
        key = (shape, np.round(np.asarray(L)[[1, 10, 152]], 1).tobytes(), rgb is not None, alpha is not None)
        if key not in _wm_cache:
            if len(_wm_cache) > 8:
                _wm_cache.clear()
            _wm_cache[key] = _weight_map(shape, L, rgb, alpha)
        return _wm_cache[key]
    return _weight_map(shape, L, rgb, alpha)


def _weight_map(shape, L, rgb=None, alpha=None):
    """머리 전체(얼굴+머리카락) = 1 로 똑같이 줄이고, 목 쪽으로만 서서히 0. 어깨·옷·손은 최대한 0.
    - 확실한 구역: 눈썹 위로는 옆으로 넓게, 그 아래는 얼굴·귀 폭까지
    - 애매한 구역(얼굴 옆 ~ 턱 아래 옆): 정수리 머리카락과 같은 색만 포함 (긴 옆머리 O, 어깨·옷깃 X)"""
    h, w = shape
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(chin - top))
    up = (top - chin) / (fh + 1e-6); rt = np.array([-up[1], up[0]], np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - chin[0], yy - chin[1]
    u = np.abs(dx * rt[0] + dy * rt[1]) / fh
    v = (dx * up[0] + dy * up[1]) / fh
    above = _ss((v + 0.02) / 0.1) * (1 - _ss((v - 2.6) / 0.3))
    wide = _ss((v - 0.55) / 0.3)                                    # 눈썹 근처부터 넓게
    width = 0.62 + 1.05 * wide
    w_sure = (1 - _ss((u - width) / 0.2)) * above
    w_neck = (1 - _ss(-v / 0.5)) * (1 - _ss((u - 0.28) / 0.18)) * (v <= 0.1)
    wm = np.maximum(w_sure, w_neck)
    if rgb is not None and alpha is not None:
        sure_top = (v > 1.05) & (u < 1.1)
        body = (v < -0.8) & (v > -2.0) & (u < 1.8)
        hm = _hair_match(rgb, alpha, sure_top, body)
        if hm is not None:
            zone = (1 - _ss((u - 1.6) / 0.25)) * (1 - _ss(-v / 0.6)) * (1 - _ss((v - 2.6) / 0.3))
            # 정수리 머리카락과 '이어진' 덩어리만: 옷처럼 색만 비슷하고 떨어진 건 제외
            cand = ((hm > 0.5) & (alpha > 0.5) & (zone > 0.05)).astype(np.uint8)
            r = max(2, int(round(fh * 0.015)))
            cand_e = cv2.erode(cand, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            n, lab_cc = cv2.connectedComponents(cand_e, connectivity=4)
            seed = (w_sure > 0.8) & (v > 0.6) & (cand_e > 0)
            keep_ids = np.unique(lab_cc[seed]); keep_ids = keep_ids[keep_ids > 0]
            kept = np.isin(lab_cc, keep_ids).astype(np.uint8)
            kept = cv2.dilate(kept, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 3, 2 * r + 3))) & cand
            # 머리카락 끝(배경과 섞여 색이 애매한 가닥)까지: 이어진 덩어리 둘레로 조금 더
            r2 = max(3, int(round(fh * 0.03)))
            fringe = cv2.dilate(kept, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1)))
            kept = np.maximum(kept, fringe & ((alpha > 0.08) & (zone > 0.3)).astype(np.uint8))
            hm = np.maximum(hm, kept.astype(np.float32))
            # 목 높이 아래 옆쪽은 머리카락이 이어질 때만, 그래도 어깨 넓이 밖은 제외
            wm = np.maximum(wm, kept.astype(np.float32) * hm * zone)
    return wm.astype(np.float32), chin, fh


def shrink(rgb, L, amount, alpha=None):
    """rgb float32 0..1, L 랜드마크, amount 0..0.3 (줄이는 비율). 반환 (결과, 정보 dict)"""
    if L is None or amount <= 0.001:
        return rgb, None
    h, w = rgb.shape[:2]
    u8 = (rgb * 255 + 0.5).astype(np.uint8)
    if alpha is None:
        alpha = segment(u8)
    wm, a, fh = weight_map((h, w), L, rgb, alpha)
    wm = wm * np.clip(cv2.dilate(alpha, np.ones((5, 5), np.uint8)) * 1.5, 0, 1)   # 캐릭터 영역 안에서만
    # 목 쪽 전환(턱 아래)만 부드럽게 두고, 나머지는 '줄이거나/안 줄이거나'로 또렷하게
    chin_, top_ = L[152].astype(np.float32), L[10].astype(np.float32)
    upv = (top_ - chin_) / (fh + 1e-6)
    yy0, xx0 = np.mgrid[0:h, 0:w].astype(np.float32)
    vv = ((xx0 - chin_[0]) * upv[0] + (yy0 - chin_[1]) * upv[1]) / fh
    hard = _ss((wm - 0.35) / 0.3)
    wm = np.where(vv < 0.05, wm, hard).astype(np.float32)
    wm = cv2.GaussianBlur(wm, (0, 0), max(1.5, fh * 0.008))
    # 머리가 사진 위쪽에 잘려 있으면: 위 가장자리 근처는 덜 움직이게(살짝 늘어남) → 일자로 끊기지 않음
    top_row = (alpha[:3] > 0.5) & (wm[:3] > 0.5)
    if top_row.sum() > max(10, 0.05 * fh):
        band = max(8.0, 0.45 * fh)
        yy1 = np.arange(h, dtype=np.float32)[:, None]
        wm = wm * _ss(yy1 / band)
    # 역매핑: 결과 픽셀 q ← 원본 p,  q = a + (p-a)*(1-amount*w(p))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = xx.copy(), yy.copy()
    for _ in range(4):
        wp = cv2.remap(wm, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        s = 1 - amount * wp
        px = a[0] + (xx - a[0]) / s
        py = a[1] + (yy - a[1]) / s
    # 배경판 먼저: 머리 전체를 지우고 배경만 새로 그림 (머리카락을 참고하지 못하게 해서 유령 머리카락 방지)
    old_c = cv2.dilate((alpha > 0.04).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    hole = cv2.dilate((old_c & (wm > 0.02)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    plate = inpaint(rgb, hole) if hole.any() else rgb
    # 가는 머리카락에 섞인 원래 배경색을 빼서 순수한 머리카락 색만 옮김 (어두운 배경에서 검은 테두리 방지)
    a3 = alpha[..., None]
    fg = np.where(a3 > 0.02, (rgb - plate * (1 - a3)) / np.maximum(a3, 0.05), rgb)
    fg = np.clip(fg, 0, 1)
    fg = np.where(a3 > 0.97, rgb, fg)                 # 속은 원본 그대로
    layer = np.dstack([fg * alpha[..., None], alpha])
    warped = cv2.remap(layer, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    wa = warped[..., 3]
    gap = old_c & (wa < (0.97 if tiled else 0.5)) & (wm > 0.02)   # 머리 줄이기: 옛 머리카락 반투명 자국(후광)까지 메움
    out = warped[..., :3] + plate * (1 - wa[..., None])
    # 영향 없는 곳은 원본 그대로
    touched = cv2.dilate(((wm > 0.002) | gap).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    touched = cv2.GaussianBlur(touched, (0, 0), 1.5)[..., None]
    out = rgb * (1 - touched) + out * touched
    return np.clip(out, 0, 1), dict(gap=gap, alpha=alpha)


def apply_pil(im, amount, L=None, alpha=None, fill=True, top=0.0, center_fix=None, fill_fn=None):
    """PIL 에 적용. 반환 (이미지, 상태 'done'|'noface')"""
    import face
    rgb_im = im.convert('RGB')
    if L is None and not center_fix:
        L = face.landmarks(rgb_im)
    if L is None and not center_fix:
        return im, 'noface'
    rgb = np.asarray(rgb_im, np.float32) / 255.0
    out, _ = liquify(rgb, L, amount, alpha=alpha, fill=fill, crown=top, center_fix=center_fix, fill_fn=fill_fn)
    res = Image.fromarray((out * 255 + 0.5).astype(np.uint8))
    if im.mode == 'RGBA':
        res.putalpha(im.getchannel('A'))
    return res, 'done'


# ------------------------------------------------------------------ 어깨 넓히기
_CLEAN_PLATE = True   # 머리 줄이기: 캐릭터 전체를 지운 배경 위에 다시 올리기
_FILL_WIN = 640     # 0 이면 한 번에(빠름), 숫자면 그 크기 조각으로 나눠(선명하지만 느림)


def _solid_inside(alpha, fh):
    """인물 덩어리 안쪽(테두리에서 조금 들어온 곳)을 1 로 꽉 채운 마스크. 머리카락 잔털 같은 바깥 테두리는 건드리지 않음."""
    b = (alpha > 0.5).astype(np.uint8)
    k = max(3, int(fh * 0.03)) | 1
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # 구멍 메우기 (바깥에서 flood fill 해서 안 닿는 곳 = 안쪽 구멍)
    h, w = b.shape
    ff = np.pad(b, 1, constant_values=0).copy()
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    holes = (ff[1:-1, 1:-1] == 0).astype(np.uint8)
    n, lbl, stt, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    small = np.zeros(n, bool); small[1:] = stt[1:, cv2.CC_STAT_AREA] < (0.25 * fh) ** 2   # 작은 구멍만 (팔 사이로 보이는 배경은 그대로)
    b = b | small[lbl].astype(np.uint8)
    e = max(2, int(fh * 0.012))
    b = cv2.erode(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    return cv2.GaussianBlur(b.astype(np.float32), (0, 0), max(1.0, e * 0.5))


def clean_matte(alpha, L=None):
    """분할 AI 알파를 '합성용'으로 정리.
    AI 알파는 배경(타일 등)에 0.3~0.5 같은 애매한 값이 흩어져 있고, 흰 옷·피부 안쪽을 반투명하게 잡기도 해요.
    그대로 합성에 쓰면 ① 배경이 반쯤 인물로 취급돼 같이 휘고 AI 배경이 섞여 뭉개지고 ② 옷·팔이 반투명해져 구멍처럼 비쳐요.
    → 인물 덩어리 안쪽은 1, 바깥은 0, 테두리 몇 픽셀(머리카락 잔털)만 AI 알파 그대로."""
    a = np.clip(alpha.astype(np.float32), 0, 1)
    h, w = a.shape
    b = (a > 0.5).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        return a * 0
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= max(64, 0.03 * areas.max())          # 작은 얼룩(배경 잡티) 버림
    if L is not None:
        for q in (L[1], L[10], L[152]):
            x, y = int(np.clip(q[0], 0, w - 1)), int(np.clip(q[1], 0, h - 1))
            if lbl[y, x] > 0:
                keep[lbl[y, x]] = True
    b = keep[lbl].astype(np.uint8)
    # 안쪽 구멍 메우기 (팔 사이로 보이는 큰 배경은 그대로)
    ff = np.pad(b, 1, constant_values=0).copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    holes = (ff[1:-1, 1:-1] == 0).astype(np.uint8)
    hn, hl, hs, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    small = np.zeros(hn, bool); small[1:] = hs[1:, cv2.CC_STAT_AREA] < (0.03 * max(h, w)) ** 2
    b = b | small[hl].astype(np.uint8)
    r = max(2, int(round(0.004 * max(h, w))))
    core = cv2.erode(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    near = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * r + 1, 6 * r + 1)))
    m = np.where(core > 0, 1.0, np.where(near > 0, a, 0.0)).astype(np.float32)
    m = np.maximum(m, b.astype(np.float32) * np.clip(a * 2, 0, 1))   # 인물로 판정된 곳은 최소한 진하게
    return m


def _gate_from(alpha, kept, fh):
    """kept(=person_only 결과)가 alpha 보다 줄어든 곳 = '사람이 아닌 것 같아서 움직이면 안 되는 곳'.
    그곳만 움직임을 0 으로 만드는 0..1 게이트 (알파를 깎는 대신 움직임을 막음 → 잘못 판정돼도 구멍이 안 남)"""
    if kept is None:
        return None
    ratio = np.where(alpha > 0.3, kept / np.maximum(alpha, 1e-3), 1.0).astype(np.float32)
    g = np.clip(ratio, 0, 1)
    g = cv2.erode(g, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(g, (0, 0), max(2.0, fh * 0.03))


def _composite(rgb, alpha, px, py, wm=None, fh=100.0, tiled=False, layer_alpha=None, fill_fn=None):
    """캐릭터 층을 (px,py) 역매핑으로 옮기고, 캐릭터가 비켜서 드러난 자리만 LaMa 또는 fill_fn(NAI API 등)으로 채워 합성.
    원칙: ① 캐릭터 층의 알파는 정리한 '꽉 찬' 마스크 하나만 씀(옷·팔이 반투명해지지 않음)
          ② 캐릭터가 새로 덮지 않고 빈자리도 아닌 순수 배경 픽셀은 100% 원본 그대로 유지(공간 왜곡 방지)"""
    h, w = rgb.shape[:2]
    m = clean_matte(alpha)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    disp = np.hypot(px - xx, py - yy)
    lay = m if layer_alpha is None else m * layer_alpha.astype(np.float32)
    moved = (disp > 0.3).astype(np.uint8)
    if moved.sum() == 0:
        return rgb
    pad = max(3, int(fh * 0.02))
    moved_zone = cv2.dilate(moved, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))) > 0
    wa = cv2.remap(m, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    old_c = cv2.dilate((m > 0.04).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    gap = old_c & (wa < (0.97 if tiled else 0.5)) & moved_zone
    gap = cv2.morphologyEx(gap.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0   # 테두리 1px 잡티 무시
    P, P_hole = (None, None) if fill_fn is not None else _plate_for(rgb)
    if P is not None:
        # 깨끗한 배경판 위에 올리기: 원래 캐릭터 자리(옅은 끝 포함)는 배경판, 그 밖은 원본 배경
        hs = cv2.GaussianBlur(P_hole.astype(np.float32), (0, 0), 1.5)[..., None]
        plate = rgb * (1 - hs) + P * hs
        gap = gap | (P_hole & moved_zone & (wa < 0.5))
    elif gap.sum() > 40:
        r = max(4, int(fh * 0.04))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        hole = cv2.dilate(gap.astype(np.uint8), ker) > 0
        if fill_fn is not None:
            # 외부 인페인팅(NAI API 등): 순수 빈자리(약간 팽창)만 배경으로 메움
            plate = fill_fn(rgb, hole)
        else:
            if _CLEAN_PLATE:
                # 움직인 근처의 캐릭터 자리를 통째로 지운 '빈 배경'을 만들고 그 위에 옮긴 캐릭터를 올림 → 머리카락이 번지지 않음
                hole = hole | ((cv2.dilate(old_c.astype(np.uint8), ker) > 0) & moved_zone)
            if _cheap_fill():
                # 빠른 메우기: 순수 배경 색만 끌어와서 메움 (캐릭터 색이 섞이면 옛 머리 모양이 '유령'처럼 남음)
                plate = _pushpull(rgb, hole, cv2.dilate((m > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            elif tiled and _FILL_WIN and getattr(_mode, 'v', None) is None:   # 조각내 선명하게 메우기는 실제 저장 때만
                plate = inpaint_tiled(rgb, hole, win=_FILL_WIN)
            else:
                plate = inpaint(rgb, hole)
        # 원래 순수 배경이던 곳은 원본 그대로
        keep_bg = cv2.GaussianBlur(cv2.dilate((m > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]
        plate = rgb * (1 - keep_bg) + plate * keep_bg
    else:
        plate = rgb
    l3 = m[..., None]
    # 테두리(반투명 머리카락)만 배경색을 빼서 순수한 캐릭터 색으로, 안쪽은 원본 그대로
    fg = np.where(l3 > 0.02, (rgb - plate * (1 - l3)) / np.maximum(l3, 0.05), rgb)
    fg = np.where(l3 > 0.97, rgb, np.clip(fg, 0, 1))
    warped = cv2.remap(np.dstack([fg * lay[..., None], lay]), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    wa = warped[..., 3]
    out = warped[..., :3] + plate * (1 - wa[..., None])
    # 캐릭터가 새로 덮은 자리(wa)와 캐릭터가 비켜 드러난 빈자리(gap)만 합성 — 순수 배경은 100% 원본 그대로!
    active_zone = ((wa > 0.01) & moved_zone) | gap
    touched = cv2.dilate(active_zone.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    touched = cv2.GaussianBlur(touched, (0, 0), 1.5)[..., None]
    if _reuse():
        # 미리보기: 오려내기를 다시 돌리지 않는 대신, 옮긴 캐릭터 모양으로 오린 영역도 같이 옮겨 둠 (다음 단계·배경 흐림이 씀)
        _mode.alpha = (m * (1 - touched[..., 0]) + wa * touched[..., 0]).astype(np.float32)
    return np.clip(rgb * (1 - touched) + out * touched, 0, 1)


def brush_field(h, w, strokes):
    """손 유동화 붓 자국 → 역매핑 (mx, my). strokes: [x, y, dx, dy, r, s] (가로 길이로 나눈 비율 좌표)
    붓 가운데일수록 많이, 가장자리로 갈수록 부드럽게 끌린 방향으로 밀어요. 자국을 차례로 겹쳐 적용."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = xx.copy(), yy.copy()
    for st in strokes or []:
        x, y, dx, dy, r, s = [float(v) for v in st[:6]]
        cx, cy, R = x * w, y * w, max(2.0, r * w)
        vx, vy = dx * w * s, dy * w * s
        x0, x1 = int(max(0, cx - R - 1)), int(min(w, cx + R + 2))
        y0, y1 = int(max(0, cy - R - 1)), int(min(h, cy + R + 2))
        if x1 <= x0 or y1 <= y0 or (abs(vx) + abs(vy)) < 1e-4:
            continue
        sx, sy = xx[y0:y1, x0:x1], yy[y0:y1, x0:x1]
        f = np.clip(1 - ((sx - cx) ** 2 + (sy - cy) ** 2) / (R * R), 0, 1) ** 2
        qx, qy = (sx - vx * f).astype(np.float32), (sy - vy * f).astype(np.float32)
        nx = cv2.remap(mx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ny = cv2.remap(my, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mx[y0:y1, x0:x1] = nx; my[y0:y1, x0:x1] = ny
    return mx, my


def brush_apply(rgb, alpha, strokes, char_only=True):
    """손 유동화 적용. char_only 면 캐릭터만 옮기고 배경은 그대로, 비켜서 드러난 곳만 메움 (머리·어깨 보정과 같은 방식)"""
    h, w = rgb.shape[:2]
    if not strokes:
        return rgb
    mx, my = brush_field(h, w, strokes)
    if not char_only or alpha is None:
        return cv2.remap(rgb.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return _composite(rgb.astype(np.float32), alpha, mx, my, None, fh=0.2 * min(h, w))


def widen(rgb, L, amount, alpha=None, sh_fix=None, amount_l=None, amount_r=None, fill_fn=None):
    """어깨 넓히기. amount 0..0.15 (amount_l, amount_r 로 왼쪽/오른쪽 개별 강도 지정 가능, 한쪽 0이면 그쪽 제외).
    어깨 점(직접 핀 → 자세 인식 AI → 실루엣)을 찾아서, 어깨선 방향으로(몸이 기울면 기운 대로),
    목에 이어진 그 캐릭터 몸만 넓혀요. 넓어지며 드러난 틈만 AI(LaMa/NAI)로 메워요."""
    al_amt = min(max(0.0, float(amount if amount_l is None else amount_l)), MAX_WIDEN)
    ar_amt = min(max(0.0, float(amount if amount_r is None else amount_r)), MAX_WIDEN)
    amt_max = max(al_amt, ar_amt)
    if (L is None and not sh_fix) or amt_max <= 0.001:
        return rgb, None
    import shoulder
    h, w = rgb.shape[:2]
    if alpha is None:
        alpha = segment((rgb * 255 + 0.5).astype(np.uint8))
    if L is not None:
        chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
        fh = float(np.linalg.norm(chin - top))
        up = (top - chin) / (fh + 1e-6)
        sh = shoulder.find(rgb, L, alpha)
    else:
        fl_t, fr_t = [np.array([float(q[0]) * w, float(q[1]) * w], np.float32) for q in sh_fix[:2]]
        span_t = max(20.0, float(np.linalg.norm(fr_t - fl_t)))
        d_t = (fr_t - fl_t) / span_t
        up = np.array([d_t[1], -d_t[0]], np.float32)
        if up[1] > 0:
            up = -up
        fh = max(30.0, span_t * 0.45)
        chin = (fl_t + fr_t) * 0.5 + up * (0.55 * fh)
        top = chin + up * fh
        sh = None
    if sh_fix:
        # 사용자가 그림에서 직접 옮긴 어깨 점 (가로 길이로 나눈 비율 좌표)
        fl, fr = [(float(q[0]) * w, float(q[1]) * w) for q in sh_fix[:2]]
        sh = dict({k: v for k, v in (sh or {}).items() if k != 'bad'}, l=fl, r=fr, src='직접')
    warn = None
    if sh is not None and 'bad' in sh:
        # 어깨를 확실히 못 찾았으면 기계적으로 넓히지 않아요 (엉뚱한 곳·땋은 머리가 휘는 원인)
        warn = sh['bad'] + ' → 이 장은 어깨를 안 넓혔어요. 어깨 핀 지정에서 점을 옮기면 적용돼요'
        return rgb, dict(alpha=alpha, shoulders=dict(sh.get('cand') or {}, unsure=True) if sh.get('cand') else None, warn=warn)
    if sh is None:
        return rgb, dict(alpha=alpha, shoulders=None, warn='어깨를 못 찾아서 안 넓혔어요')
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if sh is not None:
        pl, pr = np.array(sh['l'], np.float32), np.array(sh['r'], np.float32)
        d = (pr - pl) / (np.linalg.norm(pr - pl) + 1e-6)          # 어깨선 방향
        n = np.array([d[1], -d[0]], np.float32)
        if n @ up < 0: n = -n                                       # 머리 쪽
        c = (pl + pr) / 2
        s_ch = max(float((chin - c) @ n), 0.2 * fh)                 # 어깨선 → 턱 높이
        s = (xx - c[0]) * n[0] + (yy - c[1]) * n[1]
        # 어깨 점은 관절이라 보이는 어깨 윗선보다 낮아요 → 어깨선보다 조금 위부터 넓히기 시작 (턱·목 윗부분은 그대로)
        wm = _ss((0.7 * s_ch - s) / (0.55 * s_ch))
    else:
        d = np.array([1.0, 0.0], np.float32)
        v = ((xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]) / fh
        wm = _ss((-v - 0.15) / 0.5)
        band = (v < -0.5) & (v > -1.4) & (alpha > 0.5)
        c = np.array([float(np.median(xx[band])) if band.sum() > 200 else float(chin[0]), float(chin[1])], np.float32)
    # 목에 이어진 그 캐릭터 몸만 (떨어져 있는 다른 사람·물건은 제외)
    body = (alpha > 0.5).astype(np.uint8)
    nk = chin - up * 0.3 * fh
    nx_, ny_ = int(np.clip(nk[0], 0, w - 1)), int(np.clip(nk[1], 0, h - 1))
    _, lbl = cv2.connectedComponents(body, connectivity=8)
    if lbl[ny_, nx_] > 0:
        mine = (lbl == lbl[ny_, nx_]).astype(np.float32)
        mine = np.maximum(mine, alpha * (cv2.dilate(mine, np.ones((15, 15), np.uint8)) > 0))   # 반투명 가장자리 포함
    else:
        mine = alpha
    wm = wm * np.clip(cv2.dilate(mine, np.ones((9, 9), np.uint8)) * 1.5, 0, 1)
    wm = cv2.GaussianBlur(wm.astype(np.float32), (0, 0), max(2.0, fh * 0.02))
    if sh is not None:
        # 어깨를 '부풀리는' 게 아니라 어깨 끝부터 바깥을 통째로 옆으로 옮겨요(팔·옆구리는 모양 그대로 평행 이동).
        # 목 옆~어깨 끝 사이(승모근 선)만 가로로 늘어나서 어깨선이 길어지고, 팔 위쪽이 불룩해지지 않아요.
        half = float(np.linalg.norm(pr - pl)) / 2
        A = amt_max * half                                  # 양쪽 어깨 끝이 각각 바깥으로 움직이는 기준 거리
        # 몸 띠: 두 어깨 점보다 조금 바깥까지(어깨선과 수직인 방향으로 위아래 끝까지). 이 밖의 문틀·벽·소품은 안 밀어요
        outv = 0.38 * half
        pl_o, pr_o = pl - d * outv, pr + d * outv
        big = 4.0 * max(h, w)
        quad = np.array([pl_o + n * big, pr_o + n * big, pr_o - n * big, pl_o - n * big], np.float32)
        band = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(band, np.round(quad).astype(np.int32), 1)
        band = cv2.GaussianBlur(band.astype(np.float32), (0, 0), max(3.0, half * 0.06))
        alpha_full = alpha                                  # 합성은 깎지 않은 알파로 (깎으면 그 자리 옷·팔에 구멍이 남)
        kept = person_only(alpha, L, fh, thin=True, hands=sh.get('hands') or []) if L is not None else alpha
        gate = _gate_from(alpha, kept, fh)                  # 문틀·막대처럼 사람 아닌 곳은 '안 움직이게'만
        alpha = kept * np.clip(band * 1.3, 0, 1)            # (어깨 윗선 찾기용)
        mine = mine * np.clip(band * 1.3, 0, 1)
        body_w = cv2.GaussianBlur(np.clip(cv2.dilate(mine, np.ones((15, 15), np.uint8)), 0, 1).astype(np.float32), (0, 0), max(3.0, half * 0.08))
        if gate is not None:
            body_w = body_w * gate
        if L is not None:
            hold = hair_hold(rgb, alpha_full, L)
            if hold is not None:
                body_w = body_w * (1 - hold)      # 머리카락(땋은 머리 등)은 어깨 넓히기에서 안 움직여요
        hands = [np.array(q, np.float32) for q in (sh.get('hands') or [])]

        # 부풀리기(포토샵 유동화 '부풀리기' 붓): 어깨 관절이 아니라 '보이는 어깨 둥근 부분' 위에 붓을 대요.
        # 관절 점에서 머리 쪽으로 올라가 실루엣이 끝나는 곳(어깨 윗선)을 찾고, 그 사이 가운데쯤이 붓 중심.
        def cap_of(q):
            step = max(1.0, half / 200)
            t_ = 0.0
            while t_ < 1.2 * half:
                x_, y_ = q + n * (t_ + step)
                if not (0 <= x_ < w and 0 <= y_ < h) or alpha[int(y_), int(x_)] < 0.5:
                    break
                t_ += step
            return q + n * (t_ * 0.45), t_
        R = 0.6 * half
        caps = []
        skipped = []
        arms = [(np.array(e_, np.float32), np.array(w_, np.float32)) for e_, w_ in (sh.get('arms') or [])]

        def seg_dist(pnt, a_, b_):
            ab = b_ - a_
            t_ = float(np.clip((pnt - a_) @ ab / (ab @ ab + 1e-6), 0, 1))
            return float(np.linalg.norm(pnt - (a_ + t_ * ab)))
        for q, sgn, amt_s in ((pl, -1.0, al_amt), (pr, 1.0, ar_amt)):
            if amt_s <= 0.001:
                continue
            cq, top_d = (q, 0.0) if sh_fix else cap_of(q)
            # 아래팔이 어깨 앞을 지나가면(팔을 들어 안경을 만지거나 문을 잡는 등) 그쪽은 부풀리지 않음 — 단 직접 핀을 지정했을 때는 적용
            if (not sh_fix) and any(seg_dist(cq, e_, w_) < 0.8 * R for e_, w_ in arms):
                skipped.append('왼쪽' if sgn < 0 else '오른쪽')
                continue
            s_b_i = float(min(1.1, amt_s * half / (0.286 * R) * 0.6))
            a_out_i = amt_s * half * 0.45
            caps.append((cq, sgn, s_b_i, a_out_i))
        if skipped:
            warn = (warn + ' · ' if warn else '') + f"그림 {'·'.join(skipped)} 어깨는 팔이 가리고 있어서 안 넓힘"
        if not caps:
            return rgb, dict(alpha=alpha, shoulders=sh, warn=warn)

        def disp(X, Y):
            Dx = np.zeros_like(X); Dy = np.zeros_like(Y)
            for cq, sgn, s_b_i, a_out_i in caps:
                ox, oy = X - cq[0], Y - cq[1]
                r2 = (ox * ox + oy * oy) / (R * R)
                k_ = np.clip(1 - r2, 0, 1) ** 2
                Dx += s_b_i * ox * k_ + sgn * a_out_i * k_ * d[0]
                Dy += s_b_i * oy * k_ + sgn * a_out_i * k_ * d[1]
            bw = cv2.remap(body_w, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for hq in hands:      # 어깨 근처에 손이 있으면(문틀을 잡은 손 등) 손은 그대로
                rr_ = max(0.28 * half, hq[2] if len(hq) > 2 else 0)
                d2 = (X - hq[0]) ** 2 + (Y - hq[1]) ** 2
                g_ = np.clip(1 - _ss((np.sqrt(d2) - rr_) / (0.25 * half)), 0, 1)
                bw = bw * (1 - g_)
            return Dx * bw, Dy * bw
        # 결과 위치 x 에 올 원래 위치 s 찾기: s + D(s) = x  (몇 번 되풀이하면 맞춰짐)
        sx_, sy_ = xx.copy(), yy.copy()
        for _ in range(6):
            Dx, Dy = disp(sx_, sy_)
            sx_, sy_ = xx - Dx, yy - Dy
        px, py = sx_.astype(np.float32), sy_.astype(np.float32)
        wmv = np.clip(np.hypot(xx - px, yy - py) / max(1.0, A * 0.05), 0, 1).astype(np.float32)
        out = _composite(rgb, alpha_full, px, py, wmv, fh, fill_fn=fill_fn)
        return out, dict(alpha=alpha, shoulders=sh, warn=warn)
    # (어깨 점을 못 믿을 때) 어깨선 방향 좌표만 늘림 (몸 가운데 기준)
    p = (xx - c[0]) * d[0] + (yy - c[1]) * d[1]
    q_x, q_y = xx - p * d[0], yy - p * d[1]
    ps = p.copy()
    for _ in range(4):
        sx = q_x + ps * d[0]; sy = q_y + ps * d[1]
        wp = cv2.remap(wm, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ps = p / (1 + amt_max * wp)
    px = (q_x + ps * d[0]).astype(np.float32)
    py = (q_y + ps * d[1]).astype(np.float32)
    out = _composite(rgb, alpha, px, py, wm, fh, fill_fn=fill_fn)
    return out, dict(alpha=alpha, shoulders=sh, warn=warn)


def widen_pil(im, amount, L=None, alpha=None, sh_fix=None, amount_l=None, amount_r=None, fill_fn=None):
    import face
    from PIL import Image as _I
    rgb_im = im.convert('RGB')
    if L is None and not sh_fix:
        L = face.landmarks(rgb_im)
    if L is None and not sh_fix:
        return im, 'noface'
    out, info = widen(np.asarray(rgb_im, np.float32) / 255.0, L, amount, alpha=alpha, sh_fix=sh_fix,
                      amount_l=amount_l, amount_r=amount_r, fill_fn=fill_fn)
    res = _I.fromarray((out * 255 + 0.5).astype(np.uint8))
    if im.mode == 'RGBA':
        res.putalpha(im.getchannel('A'))
    if info and info.get('warn'):
        return res, 'warn:' + info['warn']
    return res, 'done'


# ------------------------------------------------------------------ 머리 줄이기 (유동화 방식)
FACE_OVAL_IDX = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
                 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


ANCHOR_V = 0.3
MAX_HEAD, MAX_NECK, MAX_WIDEN = 0.15, 0.25, 0.15   # 슬라이더 안전 범위 (예전 프리셋 값도 여기서 잘림)


def liquify(rgb, L, amount, alpha=None, fill=True, crown=0.0, center_fix=None, fill_fn=None):
    """얼굴 중심(또는 직접 지정한 머리 핀 center_fix) 기준 오므리기 + 정수리 누르기.
    center_fix: [nx, ny] (이미지 가로 너비 기준 비율 좌표). 지정하면 얼굴 인식 실패 컷이나 치우친 머리도 원하는 중심으로 축소.
    fill_fn: 빈 배경을 채울 외부 함수(NAI API 등). None이면 로컬 LaMa."""
    if (L is None and not center_fix) or amount <= 0.001:
        return rgb, None
    amount = min(float(amount), MAX_HEAD)   # 이 이상은 어떤 그림에서도 비율이 무너져요
    h, w = rgb.shape[:2]
    if L is not None:
        chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
        fh = float(np.linalg.norm(top - chin))
        if fh < 8:
            return rgb, None
        up = (top - chin) / fh
    else:
        fc_tmp = np.array([float(center_fix[0]) * w, float(center_fix[1]) * w], np.float32)
        fh = max(32.0, 0.22 * min(h, w))
        up = np.array([0.0, -1.0], np.float32)
        chin = fc_tmp - up * (0.5 * fh)
        top = chin + up * fh
    rt = np.array([-up[1], up[0]], np.float32)
    # 머리(머리카락 포함) 범위
    box = None
    head_wm = None
    try:
        if alpha is None:
            alpha = segment((rgb * 255 + 0.5).astype(np.uint8))
        if L is not None:
            wm, _, _ = weight_map((h, w), L, rgb, alpha)
            head_wm = wm
            ys, xs = np.nonzero(wm > 0.5)
            if len(xs) > 200:
                du = (xs - chin[0]) * rt[0] + (ys - chin[1]) * rt[1]
                dv = (xs - chin[0]) * up[0] + (ys - chin[1]) * up[1]
                u0, u1 = np.percentile(du, [1, 99]); v1 = np.percentile(dv, 99)
                box = (float(u0), float(u1), 0.0, float(v1))
    except Exception:
        box = None
    if box is None:     # 랜드마크로 어림: 머리카락까지 얼굴보다 조금 크게
        if L is not None:
            oval = L[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
                      148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]]
            du = (oval[:, 0] - chin[0]) * rt[0] + (oval[:, 1] - chin[1]) * rt[1]
            box = (float(du.min()) - 0.2 * fh, float(du.max()) + 0.2 * fh, 0.0, 1.35 * fh)
        else:
            box = (-0.8 * fh, 0.8 * fh, 0.0, 1.35 * fh)
    u0, u1, v0, v1 = box
    # 너무 엉뚱한 범위면 얼굴 크기 기준으로 제한
    u0 = max(u0, -1.3 * fh); u1 = min(u1, 1.3 * fh); v1 = float(np.clip(v1, 1.0 * fh, 1.8 * fh))
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2                 # 머리 가운데(턱~정수리 중간)
    a, b = max((u1 - u0) / 2, 0.4 * fh), max((v1 - v0) / 2, 0.4 * fh)
    k = 1.0 - float(np.clip(amount, 0, 0.3))
    def edge_dist(dirv, base):
        ts = []
        for comp, lo, hi in ((0, 0, w - 1), (1, 0, h - 1)):
            d = dirv[comp]
            if abs(d) > 1e-6:
                for lim in (lo, hi):
                    t = (lim - base[comp]) / d
                    if t > 0: ts.append(t)
        return min(ts) if ts else 1e9
    # 오므리는 중심 = 직접 지정한 핀(center_fix) 또는 얼굴 가운데(코 근처)
    if center_fix:
        fc = np.array([float(center_fix[0]) * w, float(center_fix[1]) * w], np.float32)
        cu = float((fc - chin) @ rt); cv = float((fc - chin) @ up)
        cv = float(np.clip(cv, 0.1 * fh, 1.4 * fh))
    else:
        fc = L[FACE_OVAL_IDX].astype(np.float32).mean(0)
        cu = float((fc - chin) @ rt); cv = float((fc - chin) @ up)
        cv = float(np.clip(cv, 0.35 * fh, 0.65 * fh))
    fc_px = chin + cu * rt + cv * up
    # 머리(머리카락 포함) 끝까지의 거리 → 타원 크기. 턱까지는 꼭 들어가게.
    a = float(np.clip(max(abs(cu - u0), abs(u1 - cu), 0.55 * fh), 0.55 * fh, 1.45 * fh))
    b_up = float(np.clip(max(v1 - cv, 0.6 * fh), 0.6 * fh, 1.45 * fh))
    b_dn = max(0.35 * fh, cv / (k * 0.95))
    # 턱 아래 남은 공간이 좁으면(얼굴이 화면을 꽉 채운 컷) 목·가슴이 꼬이지 않게 줄이는 양을 자동으로 낮춰요
    room = edge_dist(-up, chin + cu * rt)
    w_down = float(min(0.55 * fh, 0.8 * room))
    lim = 0.45 * w_down / max(cv, 1.0)
    if amount > lim:
        k = 1.0 - max(0.0, lim)
        if k > 0.995:
            return rgb, dict(skipped='화면이 꽉 차서 줄일 공간이 없음', center_px=(float(fc_px[0]), float(fc_px[1])))
        b_dn = max(0.35 * fh, cv / (k * 0.95))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    du = (xx - chin[0]) * rt[0] + (yy - chin[1]) * rt[1] - cu
    dv = (xx - chin[0]) * up[0] + (yy - chin[1]) * up[1] - cv
    bv = np.where(dv >= 0, b_up, b_dn)
    rho = np.sqrt((du / a) ** 2 + (dv / bv) ** 2)
    r1 = k * 1.02
    # 머리 바깥으로 얼굴 높이의 0.55배 거리 안에서 서서히 원래대로 (배경·어깨는 거의 그대로)
    along_v = np.abs(dv) * a > np.abs(du) * bv
    width = np.where(along_v, np.where(dv >= 0, 0.55 * fh, w_down) / bv, 0.55 * fh / a)
    t = np.clip((rho - r1) / width, 0, 1)
    if head_wm is not None and alpha is not None and not center_fix:
        # (1.8.4 추가) 타원 밖으로 삐져나온 머리카락도 얼굴과 같은 배율로: 줄어든 머리 모양 둘레부터 원래대로
        H = ((head_wm > 0.5) & (alpha > 0.3) & (dv + cv > -0.05 * fh)).astype(np.uint8)
        rc = max(3, int(round(0.04 * fh)))
        H = cv2.morphologyEx(H, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rc + 1, 2 * rc + 1)))
        ro = max(1, int(round(0.015 * fh)))
        H = cv2.morphologyEx(H, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ro + 1, 2 * ro + 1)))
        cx_ = chin[0] + cu * rt[0] + cv * up[0]; cy_ = chin[1] + cu * rt[1] + cv * up[1]
        Hs = cv2.remap(H.astype(np.float32), (cx_ + (xx - cx_) / k).astype(np.float32), (cy_ + (yy - cy_) / k).astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0.5
        R = Hs | (rho <= r1)
        d = cv2.distanceTransform((~R).astype(np.uint8), cv2.DIST_L2, 5)
        wpx = np.where(along_v, np.where(dv >= 0, 0.55 * fh, w_down), 0.55 * fh)
        t = np.minimum(t, np.clip(d / np.maximum(wpx, 1.0), 0, 1))
    t = t * t * (3 - 2 * t)
    g = (1.0 / k) * (1 - t) + 1.0 * t                      # 결과 위치 → 원래 위치 배율
    su, sv = du * g, dv * g
    # 위 끝이 화면에 잘린 그림은 정수리 누르기를 하지 않아요 (1.5.4·1.6.1 과 같음).
    # 잘린 머리를 아래로 누르면 위 끝은 화면에 붙어 있어야 하니 머리 옆 윤곽이 비스듬한 직선으로 꺾여요(1.3.1·1.8.7·1.8.8).
    if crown > 0.001 and alpha is not None and (((alpha[0:2] > 0.5) & ((1 - t[0:2]) > 0.05)).sum() > 0.02 * fh):
        crown = 0.0
    if crown > 0.001:
        # 정수리 누르기: 이마선 위 머리카락(뜬 머리)을 아래로 더 눌러요. 머리숱이 높이 솟을수록 더 많이.
        tall = float(np.clip((v1 - fh) / (0.35 * fh), 0.5, 1.6))
        tp = float(np.clip(crown * tall, 0, 0.45))
        d0 = (fh - cv) * k                          # 결과 그림에서 이마선 높이(가운데 기준)
        ramp = _ss((dv - d0) / (0.15 * fh))
        sv = sv + np.maximum(dv - d0, 0) * tp * ramp * (1 - t) * g
    px = chin[0] + (su + cu) * rt[0] + (sv + cv) * up[0]
    py = chin[1] + (su + cu) * rt[1] + (sv + cv) * up[1]
    # 화면 가장자리는 움직이지 않게(밖에서 끌어올 그림이 없으니 번짐 방지)
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    f = np.clip(edge / max(4.0, 0.3 * fh), 0, 1); f = f * f * (3 - 2 * f)
    if fill and alpha is not None and available():
        # 화면 밖에서 끌어오는 곳은 '빈 곳'이 되고 AI 가 배경으로 채워요.
        # 다만 머리카락이 화면 테두리에 걸려 잘린 쪽은 그 테두리를 고정 (안 그러면 잘린 머리 끝이 일자로 드러남)
        inf = (1 - t) > 0.05
        mg = max(4.0, 0.3 * fh)
        ff = np.ones((h, w), np.float32)
        ffy = np.ones((h, w), np.float32)
        lay_a = alpha
        for side, sl, dist_ in (('top', (slice(0, 2), slice(None)), yy), ('bottom', (slice(h - 2, h), slice(None)), h - 1 - yy),
                                ('left', (slice(None), slice(0, 2)), xx), ('right', (slice(None), slice(w - 2, w)), w - 1 - xx)):
            if ((alpha[sl] > 0.5) & inf[sl]).sum() > 0.02 * fh:
                if side == 'top':
                    dmax = float(np.percentile(np.maximum(yy - py, 0)[: max(2, h // 2)], 99.5))
                    mgt = max(mg, 2.2 * dmax, 0.9 * float(top[1]))
                    fs = np.clip(dist_ / mgt, 0, 1)
                    ffy = np.minimum(ffy, fs * fs * (3 - 2 * fs))
                    continue
                fs = np.clip(dist_ / mg, 0, 1)
                ff = np.minimum(ff, fs * fs * (3 - 2 * fs))
        px = xx + (px - xx) * ff
        py = yy + (py - yy) * ff * ffy
        # 캐릭터만 오므리고 배경은 그대로. 머리 둘레에 드러난 좁은 띠만 AI(LaMa/NAI)로 메움
        wm = (1 - t).astype(np.float32)
        # 인물에 붙은 문틀·소품은 '안 움직이게'
        if L is not None:
            gate = _gate_from(alpha, person_only(alpha, L, fh), fh)
            if gate is not None:
                px = xx + (px - xx) * gate
                py = yy + (py - yy) * gate
        out = _composite(rgb.astype(np.float32), alpha, px.astype(np.float32), py.astype(np.float32), wm, fh,
                         tiled=(fill_fn is None), layer_alpha=lay_a, fill_fn=fill_fn)
        return np.clip(out, 0, 1), dict(center=(float(cu), float(cv)), center_px=(float(fc_px[0]), float(fc_px[1])), amount=round(1 - k, 3), fill=True)
    px = xx + (px - xx) * f
    py = yy + (py - yy) * f
    out = cv2.remap(rgb.astype(np.float32), px.astype(np.float32), py.astype(np.float32),
                    cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 1), dict(center=(float(cu), float(cv)), center_px=(float(fc_px[0]), float(fc_px[1])), a=float(a), b=float(b_up), amount=round(1 - k, 3))


def _straight_edges(a_top, i, j, w):
    """i..j 열 근처 인물 영역의 좌우 가장자리가 위아래로 곧은 세로선인지 (문틀·기둥 = 곧음, 어깨·팔·머리카락 = 비스듬하거나 굽음)"""
    pad = int(0.05 * w)
    x0, x1 = max(0, i - pad), min(w, j + pad + 1)
    sub = a_top[:, x0:x1] > 0.5
    rows = np.nonzero(sub[:, (i - x0):(j - x0 + 1)].mean(1) > 0.5)[0]
    if len(rows) < 0.3 * a_top.shape[0]:
        return False
    lefts, rights = [], []
    for r in rows:
        line = sub[r]
        xi = i - x0
        a = xi
        while a > 0 and line[a - 1]: a -= 1
        b = j - x0
        while b < len(line) - 1 and line[b + 1]: b += 1
        lefts.append(a); rights.append(b)
    lefts, rights = np.array(lefts, np.float32), np.array(rights, np.float32)
    W = sub.shape[1]
    tol = 0.012 * w
    ok = False
    # 진짜 가장자리(창 끝에서 잘린 게 아닌)가 대부분의 줄에 있고, 그 선이 곧게 세로로 뻗어 있으면
    for e, inside in ((lefts, lefts > 0), (rights, rights < W - 1)):
        if inside.mean() > 0.7 and float(np.std(e[inside])) < tol:
            ok = True
    # 그리고 머리 쪽과는 배경으로 떨어져 있어야 함 (띠 양옆이 모두 인물이면 몸통 안쪽)
    both_in = ((lefts > 0) & (rights < W - 1)).mean()
    return ok and both_in > 0.3


def person_only(alpha, L, fh=None, thin=False, hands=()):
    """분할 AI 가 인물 옆의 문틀·기둥·벽 모서리까지 인물로 잡을 때가 있어요.
    '얼굴 옆쪽에서 화면 위부터 턱 높이까지 세로로 꽉 차 있는 좁은 띠'는 사람일 수 없으니 위아래 통째로 배경으로 돌려요.
    (그래야 머리를 줄이거나 어깨를 밀 때 문틀이 같이 휘지 않음)"""
    if alpha is None or L is None:
        return alpha
    h, w = alpha.shape
    if fh is None:
        fh = float(np.linalg.norm(L[10] - L[152]))
    chin_y = int(np.clip(L[152][1], 8, h - 1))
    b = alpha[:chin_y] > 0.5
    cov = b.mean(0)                                          # 열마다 '위에서 턱 높이까지' 인물로 잡힌 비율
    oval = L[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
              148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]]
    hx0, hx1 = float(oval[:, 0].min() - 0.5 * fh), float(oval[:, 0].max() + 0.5 * fh)   # 머리(머리카락 포함) 가로 범위
    col = (cov > 0.6)
    xs = np.arange(w)
    col &= (xs < hx0) | (xs > hx1)
    strip = np.zeros(w, bool)
    i = 0
    while i < w:
        if col[i]:
            j = i
            while j + 1 < w and col[j + 1]:
                j += 1
            if (j - i + 1) < 0.15 * w and _straight_edges(alpha[:chin_y], i, j, w):
                strip[max(0, i - 3):min(w, j + 4)] = True
            i = j + 1
        else:
            i += 1
    keep = np.ones((h, w), np.float32)
    if strip.any():
        keep[:, strip] = 0
    if not thin:
        return (alpha * keep).astype(np.float32) if strip.any() else alpha
    # 몸에 '가늘게' 붙어 나온 것(창틀·선반·문고리 같은 배경 막대)은 사람이 아님:
    # 굵은 덩어리(얼굴·머리·몸통·팔)만 남기고, 머리 둘레는 머리카락 잔털까지, 나머지는 테두리만 되살려요.
    b8 = (alpha > 0.5).astype(np.uint8)
    k = max(5, int(fh * 0.22)) | 1
    core = cv2.morphologyEx(b8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lbl = cv2.connectedComponents(core, connectivity=8)
    labs = set()
    for q in (L[1], L[152], L[10]):
        x, y = int(np.clip(q[0], 0, w - 1)), int(np.clip(q[1], 0, h - 1))
        if lbl[y, x] > 0: labs.add(lbl[y, x])
    if labs:
        corem = np.isin(lbl, list(labs)).astype(np.uint8)
        g_big = int(k * 1.4) | 1
        g_small = max(3, int(k * 0.3)) | 1
        near_big = cv2.dilate(corem, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g_big, g_big)))
        near_small = cv2.dilate(corem, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g_small, g_small)))
        fc = L[FACE_OVAL_IDX].astype(np.float32).mean(0)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        head_zone = (np.hypot(xx - fc[0], yy - fc[1]) < 1.1 * fh).astype(np.uint8)   # 머리카락이 있을 만한 곳
        person = np.where(head_zone > 0, 1, near_small).astype(np.float32)    # 머리 둘레는 건드리지 않음(머리카락 끝 보존)
        for hq in hands:                                                      # 손·손가락도 건드리지 않음
            r_ = max(0.35 * fh, (hq[2] if len(hq) > 2 else 0) * 1.3)
            person = np.maximum(person, (np.hypot(xx - hq[0], yy - hq[1]) < r_).astype(np.float32))
        keep = keep * cv2.GaussianBlur(person, (0, 0), max(1.5, k * 0.08))
    return (alpha * np.clip(keep * 1.1, 0, 1)).astype(np.float32)


_FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
              152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def neck(rgb, L, amount, alpha=None):
    """목 굵게. amount 0..0.5 (목 폭을 그만큼 넓힘). 턱 바로 아래부터 쇄골 위까지만, 목 옆으로만.
    인물만 옮기고 배경은 그대로(넓어지는 쪽이라 빈 곳이 안 생겨서 AI 메우기도 거의 안 해요)."""
    if L is None or amount <= 0.001:
        return rgb
    amount = min(float(amount), MAX_NECK)
    h, w = rgb.shape[:2]
    if alpha is None:
        alpha = segment((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(top - chin))
    if fh < 20:
        return rgb
    up = (top - chin) / (fh + 1e-6)
    rt = np.array([-up[1], up[0]], np.float32)
    # 목 가운데·반폭: 턱 아래 0.3fh 높이에서 실루엣 폭 (얼굴 가로 방향으로)
    nk = chin - up * 0.3 * fh
    ts = np.arange(-1.2 * fh, 1.2 * fh, 1.0)
    pts = nk[None] + ts[:, None] * rt[None]
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    # 목 = 턱 밑의 '피부색' 기둥. 캐릭터 실루엣(머리카락·옷깃 포함)이 아니라 얼굴 피부색(그늘 포함)으로 찾아요.
    sk = _skin_mask(rgb, L, alpha, fh)
    if sk is None:
        _dbg['neck_skip'] = 'noskin'
        return rgb
    ins = np.zeros(len(ts), bool)
    pi = pts[ok].astype(int); ins[ok] = sk[pi[:, 1], pi[:, 0]] > 0
    mid = len(ts) // 2
    if not ins[mid]:
        # 비스듬한 얼굴은 턱끝 바로 밑이 목 가운데가 아님 → 가까운 피부 기둥을 찾아요 (얼굴 높이 절반 안에서)
        near = np.nonzero(ins & (np.abs(ts) < 0.5 * fh))[0]
        if len(near):
            mid = int(near[np.argmin(np.abs(near - mid))])
    if ins[mid]:
        a_ = mid
        while a_ > 0 and ins[a_ - 1]: a_ -= 1
        b_ = mid
        while b_ < len(ts) - 1 and ins[b_ + 1]: b_ += 1
        hw = float(np.clip((ts[b_] - ts[a_]) / 2, 0.18 * fh, 0.45 * fh))
        cen = nk + rt * float((ts[a_] + ts[b_]) / 2)
        if (ts[b_] - ts[a_]) / 2 > 0.6 * fh:
            # 턱 밑이 이미 어깨 폭 = 목이 안 보이는 컷(고개 숙임·머리카락이 덮음). 예전엔 얼굴 폭으로 어림해서
            # 억지로 넓혔는데, 그러면 목 옆 머리카락이 구불구불 휘어요 → 이 장은 건너뜀
            _dbg['neck_skip'] = 'wide'
            return rgb
    else:
        _dbg['neck_skip'] = 'nofind'
        return rgb
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx - cen[0]) * rt[0] + (yy - cen[1]) * rt[1]
    v = (xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]
    amt = float(np.clip(amount, 0, 0.6))
    dmax = amt * hw
    # 위쪽 경계: 턱 밑선 바로 아래부터 곧장 다 넓힘. 목은 턱 뒤로 들어가는 거라 턱선에서 끊기는 게 자연스럽고,
    # 턱 밑에서부터 서서히 넓히면 목 옆선이 중간에 꺾여 보임. 얼굴 옆 칸은 옮겨도 얼굴 살을 끌어오지 않게 얼굴 폭을 옆으로 넓혀 잡음.
    # 위쪽 경계: '턱 높이'가 아니라 '턱선에서 얼마나 떨어졌나'로 잼. 목 옆선은 턱 모서리 밑에서부터 나오니까
    # 턱선 바로 밑에서부터 넓어져야 곧게 이어짐 (예전엔 턱끝 높이부터 넓혀서 목 옆선이 중간에서 꺾였음).
    # 턱선 근처는 이동량이 거리보다 작게 → 턱살을 끌어와 턱이 넓어지는 일 없음.
    fm = np.zeros((h, w), np.uint8)
    cv2.fillPoly(fm, [np.round(L[_FACE_OVAL, :2]).astype(np.int32)], 1)
    dist = cv2.distanceTransform((1 - fm).astype(np.uint8), cv2.DIST_L2, 5)
    rf = max(1.6 * dmax, 0.04 * fh)
    gon = (L[172][:2] + L[397][:2]).astype(np.float32) / 2
    vg = (xx - gon[0]) * up[0] + (yy - gon[1]) * up[1]
    wtop = _ss(dist / rf) * _ss((-vg + 0.05 * fh) / (0.12 * fh))     # 턱선 바로 밑에서 곧장 (목 옆선이 곧게)
    # 아래쪽 경계: 목 옆선이 곧게 내려가다 어깨(승모근)로 벌어지기 시작하는 곳부터 서서히 풀어줌.
    # 곧은 목 옆선 위에서 풀면 거기서 다시 꺾이니까, 실루엣이 벌어지는 곳을 찾아서 거기서 풀기.
    yb = None
    for dv in np.arange(0.15, 1.3, 0.02):
        q = chin - up * dv * fh
        ts2 = np.arange(-1.6 * fh, 1.6 * fh, 1.0)
        pp = q[None] + ts2[:, None] * rt[None]
        ok2 = (pp[:, 0] >= 0) & (pp[:, 0] < w) & (pp[:, 1] >= 0) & (pp[:, 1] < h)
        ins2 = np.zeros(len(ts2), bool); pi2 = pp[ok2].astype(int); ins2[ok2] = alpha[pi2[:, 1], pi2[:, 0]] > 0.5
        c2 = int(np.argmin(np.abs(ts2 - float(np.dot(cen - q, rt)))))
        if not ins2[c2]:
            continue
        a2 = c2
        while a2 > 0 and ins2[a2 - 1]: a2 -= 1
        b2 = c2
        while b2 < len(ts2) - 1 and ins2[b2 + 1]: b2 += 1
        if (ts2[b2] - ts2[a2]) / 2 > max(1.7 * hw, hw + 0.25 * fh):
            yb = dv; break
    yb = 0.7 if yb is None else yb
    wbot = 1 - _ss((-v - yb * fh) / (0.7 * fh))                   # 어깨(승모근) 쪽으로 길게 풀어줌
    wv = wtop * wbot * (-v > -0.5 * fh)
    # 가로 모양: 목 안은 고르게 늘이고(가운데 0 → 옆선 D), 옆선 바깥은 같은 만큼 평행 이동한 뒤 서서히 0.
    # 예전엔 '배율'로 늘여서 옆선 바깥이 가장 많이 밀리고 위아래로 줄어들어 목이 풍선처럼 부풀어 보였어요.
    au = np.abs(u)
    wu = np.where(au < hw, au / max(hw, 1.0), 1 - _ss((au - 1.25 * hw) / (0.9 * hw))).astype(np.float32)
    # 턱 괸 손처럼 목 앞에 손이 있으면 손은 그대로 (자세 인식으로 손 위치)
    try:
        import shoulder
        sh = shoulder.find(rgb, L, alpha) if shoulder.pose_available() else None
        for hq in ((sh or {}).get('hands') or []):
            r_ = max(0.25 * fh, hq[2] * 1.2 if len(hq) > 2 else 0)
            wu = wu * _ss((np.hypot(xx - hq[0], yy - hq[1]) - r_) / (0.2 * fh))
    except Exception:
        pass
    # 머리카락은 목 굵게에서 안 움직여요 (목 옆을 덮은 머리카락이 구불구불 휘던 문제)
    # 그리고 목 옆선이 머리카락에 거의 다 가려 있으면 = 목을 제대로 못 찾은 것 → 이 장은 목 굵게를 건너뛰어요
    if NECK_HOLD:
        # 목 옆에 걸친 머리카락·옷깃(= 캐릭터인데 피부색이 아닌 덩어리)은 제자리에 두고, 목만 그 뒤로 넓어져요.
        # 목 외곽선 같은 가는 선은 덩어리가 아니라서 목과 같이 움직여요.
        k_ = max(3, int(0.03 * fh)) | 1
        nons0 = ((alpha > 0.3) & (sk == 0)).astype(np.uint8)
        nons = cv2.morphologyEx(nons0, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_)))
        nons[fm > 0] = 0
        # 머리에서 내려온 덩어리(턱 모서리 높이보다 위까지 닿는 것)만 통째로 고정. 옷깃처럼 아래에서 올라온 건 목과 같이 움직임
        # (덩어리의 일부만 고정하면 옷깃이 찢어져 보여요)
        n_, lab_ = cv2.connectedComponents(nons, connectivity=8)
        top_ = (vg > 0.0) & (au < 2.0 * hw) & (lab_ > 0)
        keep = np.unique(lab_[top_]); keep = keep[keep > 0]
        hairy = np.isin(lab_, keep).astype(np.uint8)
        # 고정한 머리 덩어리에 붙은 가는 가닥도 같이 고정 (안 그러면 가닥만 떨어져 배경에 떠 보임)
        kd = max(3, int(0.2 * fh)) | 1
        near = cv2.dilate(hairy, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
        n2, lab2 = cv2.connectedComponents(((near > 0) & (nons0 > 0)).astype(np.uint8) | hairy, connectivity=8)
        k2 = np.unique(lab2[hairy > 0]); k2 = k2[k2 > 0]
        hairy = (np.isin(lab2, k2) & ((nons0 > 0) | (hairy > 0))).astype(np.float32)
        hold = np.clip(cv2.GaussianBlur(hairy, (0, 0), max(1.5, 0.012 * fh)) * (au > 0.6 * hw), 0, 1)
        # 고정한 덩어리 '바깥쪽'도 안 움직여요 (안 그러면 덩어리 바깥 테두리 선이 배경 쪽으로 끌려 나와 가닥처럼 떠 보임)
        pos = (u > 0) if rt[0] >= 0 else (u < 0)
        hr = np.maximum.accumulate(hold * pos, axis=1)
        hl = np.maximum.accumulate((hold * ~pos)[:, ::-1], axis=1)[:, ::-1]
        hold = np.maximum(hr, hl)
        wu = wu * (1 - hold)
    D = amt * hw                                        # 옆선이 바깥으로 옮겨가는 거리 (목 폭이 amt 만큼 넓어짐)
    disp = np.sign(u) * D * wv * wu                     # 결과 위치에서 원래 위치까지 (가로 방향)
    # 결과 위치 x 에 올 원래 위치 s 찾기: s + d(s) = x 를 몇 번 되풀이해서 맞춤
    s_ = u - disp
    for _ in range(3):
        dd = cv2.remap(disp.astype(np.float32), (xx + (s_ - u) * rt[0]).astype(np.float32), (yy + (s_ - u) * rt[1]).astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        s_ = u - dd
    px = (xx + (s_ - u) * rt[0]).astype(np.float32)
    py = (yy + (s_ - u) * rt[1]).astype(np.float32)
    wm = np.clip(np.abs(s_ - u) / max(D * 0.05, 1.0), 0, 1).astype(np.float32)
    gate = _gate_from(alpha, person_only(alpha, L, fh), fh)
    if gate is not None:
        px = (xx + (px - xx) * gate).astype(np.float32)
        py = (yy + (py - yy) * gate).astype(np.float32)
    return _composite(rgb.astype(np.float32), alpha, px, py, wm, fh)


def neck_pil(im, amount, L=None, alpha=None):
    from PIL import Image as _I
    rgb_im = im.convert('RGB')
    if L is None:
        import face
        L = face.landmarks(rgb_im)
    if L is None:
        return im, 'noface'
    out = neck(np.asarray(rgb_im, np.float32) / 255.0, L, amount, alpha=alpha)
    res = _I.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
    if im.mode == 'RGBA':
        res.putalpha(im.getchannel('A'))
    return res, 'done'
