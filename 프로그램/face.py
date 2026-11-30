"""얼굴 랜드마크 (MediaPipe FaceLandmarker). 애니 그림체도 대부분 잡혀요. 못 찾으면 잘라보기/좌우반전으로 재시도."""
import os, threading
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'models', 'face_landmarker.task')
_local = threading.local()


def _det():
    d = getattr(_local, 'det', None)
    if d is None:
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        with open(MODEL, 'rb') as f:
            buf = f.read()
        opt = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_buffer=buf), num_faces=1,
                                           min_face_detection_confidence=0.15, min_face_presence_confidence=0.15)
        d = _local.det = vision.FaceLandmarker.create_from_options(opt)
    return d


def _run(arr):
    import mediapipe as mp
    r = _det().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(arr)))
    if not r.face_landmarks:
        return None
    return np.array([[p.x, p.y] for p in r.face_landmarks[0]], np.float32)


def landmarks(rgb):
    """rgb: PIL RGB. (478,2) 픽셀 좌표 또는 None."""
    W, H = rgb.size
    base = rgb.resize((1216, int(1216 * H / W)))
    a = np.asarray(base); h, w = a.shape[:2]
    tries = [(0, 0, w, h)]
    s = min(h, w)
    for x0 in (0, (w - s) // 2, w - s):
        tries.append((x0, 0, x0 + s, s))
    tries.append((w // 6, 0, w - w // 6, int(h * 0.8)))
    for flip in (False, True):
        for (x0, y0, x1, y1) in tries:
            c = a[y0:y1, x0:x1]
            if flip: c = c[:, ::-1]
            L = _run(c)
            if L is None: continue
            cw, ch = x1 - x0, y1 - y0
            L = L * [cw, ch]
            if flip: L[:, 0] = cw - L[:, 0]
            L += [x0, y0]
            L = L * (W / w)
            try:
                L = jaw_fix(np.asarray(rgb), L)
            except Exception:
                pass
            return L
    return None


# ---------------------------------------------------------------- 턱선 보정
# MediaPipe 는 실사 얼굴로 배운 거라, 애니 얼굴이 많이 기울거나 턱이 길면 '턱끝'을 입 근처로 잡는 일이 있음.
# 그러면 목·턱·머리 보정이 엉뚱한 곳을 건드림 (턱을 목인 줄 알고 넓힘 등).
# 몸 자세 인식(DWPose)의 얼굴 윤곽 17점은 이런 그림에서도 실제 턱선을 잘 따라가서, 둘이 크게 어긋나면 턱선을 그쪽으로 맞춤.
# 눈·코는 MediaPipe 가 더 정확해서 그대로 둠.
_MP_JAW = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389]   # 68점 윤곽 0..16 에 대응
_MP_MOUTH = {61: 48, 291: 54, 0: 51, 17: 57}                                                     # 입꼬리·윗입술·아랫입술
_KEEP = [33, 133, 362, 263, 468, 473, 1, 4, 6, 168, 10, 151, 109, 338, 67, 297, 105, 334]         # 눈·홍채·코·이마는 그대로
_LAST = threading.local()


def _tps(src, dst):
    """src→dst 로 가는 얇은판 보간. 반환: f(pts)->이동량"""
    n = len(src)
    def U(r2):
        return np.where(r2 > 0, 0.5 * r2 * np.log(r2 + 1e-12), 0.0)
    K = U(((src[:, None] - src[None]) ** 2).sum(-1))
    P = np.hstack([np.ones((n, 1)), src])
    A = np.zeros((n + 3, n + 3)); A[:n, :n] = K + np.eye(n) * 1e-3; A[:n, n:] = P; A[n:, :n] = P.T
    b = np.zeros((n + 3, 2)); b[:n] = dst - src
    co = np.linalg.solve(A, b)
    def f(q):
        Kq = U(((q[:, None] - src[None]) ** 2).sum(-1))
        return Kq @ co[:n] + np.hstack([np.ones((len(q), 1)), q]) @ co[n:]
    return f


def jaw_fix(a, L):
    """a: uint8 RGB 배열, L: (478,2). 턱선이 크게 어긋나 있으면 고친 L, 아니면 그대로."""
    _LAST.fixed = False
    import shoulder
    if not shoulder.pose_available():
        return L
    h, w = a.shape[:2]
    io = float(np.linalg.norm(L[468] - L[473])) if len(L) > 473 else float(np.linalg.norm(L[33] - L[263]))
    if io < 8:
        return L
    c = L.mean(0)
    x0, y0 = max(0, c[0] - 3.2 * io), max(0, c[1] - 3.0 * io)
    x1, y1 = min(w - 1, c[0] + 3.2 * io), min(h - 1, c[1] + 4.0 * io)
    kp, cf = shoulder._pose(a, (x0, y0, x1, y1))
    J, cj = kp[23:40], cf[23:40]
    if cj.mean() < 0.45:
        return L
    # 둘이 같은 얼굴을 본 게 맞는지: 눈 위치가 비슷해야 함
    de = (kp[23 + 36:23 + 42].mean(0) + kp[23 + 42:23 + 48].mean(0)) / 2
    me = (L[33] + L[133] + L[362] + L[263]) / 4
    if np.linalg.norm(de - me) > 0.6 * io:
        return L
    err = np.linalg.norm(L[_MP_JAW] - J, axis=1)
    if np.median(err[3:14]) < 0.3 * io and err[8] < 0.35 * io:
        return L                                               # 거의 같음 → MediaPipe 그대로
    src = np.concatenate([L[_MP_JAW], L[list(_MP_MOUTH)], L[_KEEP]]).astype(np.float64)
    dst = np.concatenate([J, kp[[23 + v for v in _MP_MOUTH.values()]], L[_KEEP]]).astype(np.float64)
    ok = np.concatenate([cj > 0.3, cf[[23 + v for v in _MP_MOUTH.values()]] > 0.3, np.ones(len(_KEEP), bool)])
    f = _tps(src[ok], dst[ok])
    keep = np.zeros(len(L), bool); keep[_KEEP] = True
    keep[list(range(468, min(478, len(L))))] = True             # 홍채
    out = L.astype(np.float64).copy()
    out[~keep] += f(out[~keep])
    _LAST.fixed = True
    return out.astype(np.float32)
