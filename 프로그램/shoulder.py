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
    sx, sy = sx[0][:17], sy[0][:17]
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


def find(rgb, L, alpha):
    """rgb float 0..1, L 얼굴 랜드마크, alpha 캐릭터 분할(0..1)."""
    if L is None or alpha is None:
        return None
    h, w = alpha.shape
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(top - chin))
    up = (top - chin) / (fh + 1e-6)
    if pose_available():
        try:
            ys, xs = np.nonzero(alpha > 0.5)
            bb = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) > 500 else (0, 0, w - 1, h - 1)
            kp, cf = _pose((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), bb)
            ls, rs = kp[5], kp[6]                         # 왼쪽·오른쪽 어깨 (그림 속 인물 기준)
            below = ((ls - chin) @ up) < -0.1 * fh and ((rs - chin) @ up) < -0.1 * fh
            wide = np.linalg.norm(ls - rs) > 0.9 * fh
            if cf[5] > 0.3 and cf[6] > 0.3 and below and wide:
                a, b = (rs, ls) if rs[0] < ls[0] else (ls, rs)
                return dict(l=tuple(map(float, a)), r=tuple(map(float, b)), src='자세 인식')
        except Exception:
            pass
    return _silhouette(alpha, L)
