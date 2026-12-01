"""어깨 점 찾기.
1) DWPose(오픈소스 사람 자세 인식, ControlNet 에서 애니 그림에 많이 쓰는 모델)로 양쪽 어깨 관절을 찾고
2) 모델이 없거나 자신 없으면, 분할 AI 로 오린 실루엣에서 목 → 어깨로 넓어지는 지점을 찾아요.
반환: dict(l=(x,y), r=(x,y), src='자세 인식'|'실루엣') 또는 None"""
import os
import threading
import urllib.request

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
POSE_MODEL = os.path.join(HERE, 'models', 'dwpose.onnx')
POSE_URL = 'https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx'
_dl = {'state': None}


def pose_available():
    return os.path.exists(POSE_MODEL)


def download_async():
    """자세 인식 모델(약 130MB)이 없으면 백그라운드로 받아둠. 받는 동안엔 실루엣 방식으로 동작."""
    if pose_available() or _dl['state'] == 'downloading':
        return

    def run():
        _dl['state'] = 'downloading'
        tmp = POSE_MODEL + '.part'
        try:
            os.makedirs(os.path.dirname(POSE_MODEL), exist_ok=True)
            with urllib.request.urlopen(POSE_URL, timeout=60) as r, open(tmp, 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if os.path.getsize(tmp) > 50_000_000:
                os.replace(tmp, POSE_MODEL)
                _dl['state'] = 'done'
            else:
                _dl['state'] = 'failed'
        except Exception:
            _dl['state'] = 'failed'
            try:
                os.remove(tmp)
            except Exception:
                pass
    threading.Thread(target=run, daemon=True).start()


def _pose(rgb_u8, bbox):
    """DWPose 로 몸 키포인트 17개 (x,y), 신뢰도"""
    import head
    x0, y0, x1, y1 = bbox
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
    sc = np.array([x1 - x0, y1 - y0], np.float32) * 1.25
    W, H = 288, 384
    asp = W / H
    sc = np.array([sc[0], sc[0] / asp]) if sc[0] > sc[1] * asp else np.array([sc[1] * asp, sc[1]])
    src = np.float32([c - sc / 2, [c[0] + sc[0] / 2, c[1] - sc[1] / 2], [c[0] - sc[0] / 2, c[1] + sc[1] / 2]])
    M = cv2.getAffineTransform(src, np.float32([[0, 0], [W, 0], [0, H]]))
    cr = cv2.warpAffine(rgb_u8, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
    cr = (cr - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    sx, sy = head._run(POSE_MODEL, {'input': np.ascontiguousarray(cr.transpose(2, 0, 1)[None].astype(np.float32))})
    sx, sy = sx[0], sy[0]                              # 몸 17 + 발 6 + 얼굴 68 + 손 42 = 133
    kp = np.stack([sx.argmax(1) / 2.0, sy.argmax(1) / 2.0], 1) / [W, H] * sc + c - sc / 2
    conf = np.minimum(sx.max(1), sy.max(1))
    return kp.astype(np.float32), conf


def _silhouette(alpha, L):
    """오린 실루엣에서: 목 아래로 내려가며 몸 폭을 재고, 폭이 거의 다 넓어진 높이를 어깨로."""
    h, w = alpha.shape
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(top - chin))
    up = (top - chin) / (fh + 1e-6)
    rt = np.array([-up[1], up[0]], np.float32)
    m = (alpha > 0.5).astype(np.uint8)
    neck = chin - up * 0.25 * fh
    nx, ny = int(np.clip(neck[0], 0, w - 1)), int(np.clip(neck[1], 0, h - 1))
    n, lbl = cv2.connectedComponents(m, connectivity=8)
    lab = lbl[ny, nx]
    if lab == 0:
        return None
    body = lbl == lab
    rows = []
    for v in np.linspace(0.3, 1.6, 27):
        cpt = chin - up * v * fh
        ts = np.arange(-2.5 * fh, 2.5 * fh, max(1.0, fh / 200))
        pts = cpt[None] + ts[:, None] * rt[None]
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        if ok.sum() < 10:
            break
        inside = np.zeros(len(ts), bool)
        pi = pts[ok].astype(int)
        inside[ok] = body[pi[:, 1], pi[:, 0]]
        if not inside.any():
            continue
        # 가운데(목 줄기)에서 이어진 구간만
        mid = np.argmin(np.abs(ts))
        if not inside[mid]:
            near = np.nonzero(inside)[0]
            mid = near[np.argmin(np.abs(near - mid))]
        a = mid
        while a > 0 and inside[a - 1]: a -= 1
        b = mid
        while b < len(ts) - 1 and inside[b + 1]: b += 1
        rows.append((v, pts[a], pts[b], ts[b] - ts[a], a == 0 or not ok[a - 1], b == len(ts) - 1 or not ok[b + 1]))
    if len(rows) < 3:
        return None
    widths = np.array([r[3] for r in rows])
    wmax = widths.max()
    if wmax < 1.2 * fh:
        return None
    i = int(np.argmax(widths >= 0.9 * wmax))
    v, pl, pr = rows[i][0], rows[i][1], rows[i][2]
    # 어깨 끝점은 실루엣 가장자리보다 살짝 안쪽(관절 쪽)
    cpt = (pl + pr) / 2
    pl = cpt + (pl - cpt) * 0.85
    pr = cpt + (pr - cpt) * 0.85
    return dict(l=tuple(map(float, pl)), r=tuple(map(float, pr)), src='실루엣')


def _guess(L, shape):
    """아무것도 못 찾았을 때 옮기기 시작할 점: 턱 아래 얼굴 1.2배 폭"""
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(top - chin)); up = (top - chin) / (fh + 1e-6); rt = np.array([-up[1], up[0]], np.float32)
    c = chin - up * 0.8 * fh
    a, b = c - rt * 1.2 * fh, c + rt * 1.2 * fh
    if a[0] > b[0]: a, b = b, a
    return dict(l=tuple(map(float, a)), r=tuple(map(float, b)))


def _hands(kp, cf):
    """손 보호 구역 [(x, y, 반지름)]: 손 키포인트(21개씩)가 잘 잡힌 손만, 없으면 손목 점"""
    out = []
    for rng, wr in ((range(91, 112), 9), (range(112, 133), 10)):
        idx = [i for i in rng if i < len(cf) and cf[i] > 0.3]
        if len(idx) >= 5:
            pts = kp[idx]
            c = pts.mean(0)
            r = float(np.linalg.norm(pts - c, axis=1).max()) * 1.25
            out.append((float(c[0]), float(c[1]), r))
        elif cf[wr] > 0.3:
            out.append((float(kp[wr][0]), float(kp[wr][1]), 0.0))
    return out


def check(sh, L, shape):
    """찾은 어깨 점이 말이 되는지 검사. 이상하면 이유(문장), 괜찮으면 None."""
    if sh is None:
        return '어깨를 못 찾음'
    h, w = shape[:2]
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(top - chin))
    up = (top - chin) / (fh + 1e-6)
    rt = np.array([-up[1], up[0]], np.float32)
    pl, pr = np.array(sh['l'], np.float32), np.array(sh['r'], np.float32)
    span = float(np.linalg.norm(pr - pl))
    if span < 1.0 * fh:
        return '어깨가 너무 좁게 잡힘'
    if span > 4.5 * fh:
        return '어깨가 너무 넓게 잡힘'
    d = (pr - pl) / (span + 1e-6)
    tilt = float(np.degrees(np.arccos(np.clip(abs(d @ rt), 0, 1))))
    tilt_img = float(np.degrees(np.arccos(np.clip(abs(d[0]), 0, 1))))   # 고개만 갸웃한 컷도 있어서 화면 가로와도 비교
    if tilt_img > 20:
        return f'어깨선이 {tilt_img:.0f}° 기울게 잡힘'
    if tilt > 40:
        return f'어깨선이 얼굴에 비해 {tilt:.0f}° 기울게 잡힘'
    if (pl - chin) @ up > -0.05 * fh or (pr - chin) @ up > -0.05 * fh:
        return '어깨가 턱보다 위에 잡힘'
    mid = (pl + pr) / 2
    if abs(float((mid - chin) @ rt)) > 1.2 * fh:
        return '몸 가운데가 얼굴에서 너무 떨어지게 잡힘'
    for q in (pl, pr):
        if q[0] < -0.15 * w or q[0] > 1.15 * w or q[1] < -0.15 * h or q[1] > 1.15 * h:
            return '어깨 점이 그림 밖으로 많이 나감'
    return None


_find_cache = {}


def find(rgb, L, alpha):
    import numpy as _np
    try:
        import head as _h
        same_pic = None if _h._reuse() else hash(_np.ascontiguousarray(rgb[::7, ::7]).tobytes())   # 실제 저장 땐 같은 그림일 때만, 미리보기에선 같은 크기·얼굴이면 재사용
        key = (rgb.shape, _np.round(_np.asarray(L)[[1, 10, 152]], 1).tobytes(), same_pic)
    except Exception:
        key = None
    if key is not None and key in _find_cache:
        return _find_cache[key]
    r = _find_uncached(rgb, L, alpha)
    if key is not None:
        if len(_find_cache) > 8:
            _find_cache.clear()
        _find_cache[key] = r
    return r


def _find_uncached(rgb, L, alpha):
    """rgb float 0..1, L 얼굴 랜드마크, alpha 캐릭터 분할(0..1)."""
    if L is None or alpha is None:
        return None
    h, w = alpha.shape
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(top - chin))
    up = (top - chin) / (fh + 1e-6)
    hands = []
    arms = []
    if pose_available():
        try:
            ys, xs = np.nonzero(alpha > 0.5)
            bb = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) > 500 else (0, 0, w - 1, h - 1)
            kp, cf = _pose((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), bb)
            hands = _hands(kp, cf)
            arms = [(tuple(map(float, kp[e])), tuple(map(float, kp[wr]))) for e, wr in ((7, 9), (8, 10))
                    if cf[e] > 0.3 and cf[wr] > 0.3]   # 아래팔(팔꿈치→손목) 선분
            ls, rs = kp[5], kp[6]                         # 왼쪽·오른쪽 어깨 (그림 속 인물 기준)
            below = ((ls - chin) @ up) < -0.1 * fh and ((rs - chin) @ up) < -0.1 * fh
            wide = np.linalg.norm(ls - rs) > 0.9 * fh
            if cf[5] > 0.3 and cf[6] > 0.3 and below and wide:
                a, b = (rs, ls) if rs[0] < ls[0] else (ls, rs)
                sh = dict(l=tuple(map(float, a)), r=tuple(map(float, b)), src='자세 인식', hands=hands, arms=arms)
                if check(sh, L, alpha.shape) is None:
                    return sh
                pose_cand = sh
        except Exception:
            pass
    sh = _silhouette(alpha, L)
    why = check(sh, L, alpha.shape)
    if why is not None:
        # 믿을 만한 어깨 점이 없음 → 넓히지 않음. 대신 찾은 후보 점은 돌려줘서 '바뀐 곳'에서 직접 옮길 수 있게
        cand = sh if sh is not None else locals().get('pose_cand')
        if cand is None:
            cand = _guess(L, alpha.shape)
        return dict(bad=why, cand=dict(l=cand['l'], r=cand['r']), hands=hands, arms=arms)
    sh['hands'] = hands
    sh['arms'] = arms
    return sh
