"""얼굴형 다듬기 (셀카 앱처럼). 얼굴 랜드마크로 자리를 잡고 그 부분만 부드럽게 유동화해요.
모든 값은 '+면 크게/넓게, -면 작게/좁게', 0 이면 아무것도 안 해요.
- width: 얼굴 너비(관자놀이~광대~볼, 얼굴 옆선 전체)   -0.15..+0.10
- jaw:   턱 너비(입 아래~턱선. + 로 하면 각진 남자 턱)   -0.15..+0.20
- gap:   미간(두 눈 사이 거리)                         -0.20..+0.20
- eye:   눈 크기                                       -0.15..+0.25
- mid:   중안부(눈~윗입술 길이)                         -0.20..+0.15"""
import numpy as np
import cv2

LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _remap(rgb, px, py):
    return np.clip(cv2.remap(rgb.astype(np.float32), px.astype(np.float32), py.astype(np.float32),
                             cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)


def _hscale(rgb, xx, yy, u, rt, scale_w):
    """u 방향(얼굴 가로)으로 scale_w(픽셀별 배율, 1=그대로)만큼 늘이거나 줄임 (결과→원래 위치로 역매핑)"""
    su = u / np.maximum(scale_w, 0.3)
    px = xx + (su - u) * rt[0]
    py = yy + (su - u) * rt[1]
    return _remap(rgb, px, py)


def _forward(rgb, xx, yy, disp):
    """앞으로 미는 변위 D(s): 결과 x = s + D(s). 몇 번 되풀이해서 s 를 찾음."""
    sx, sy = xx.copy(), yy.copy()
    for _ in range(6):
        Dx, Dy = disp(sx, sy)
        sx, sy = xx - Dx, yy - Dy
    return _remap(rgb, sx, sy)


def apply(rgb, L, width=0.0, jaw=0.0, gap=0.0, eye=0.0, mid=0.0):
    vals = [width, jaw, gap, eye, mid]
    if L is None or all(abs(v) < 0.001 for v in vals):
        return rgb
    h, w = rgb.shape[:2]
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(top - chin))
    if fh < 20:
        return rgb
    up = (top - chin) / (fh + 1e-6)
    rt = np.array([-up[1], up[0]], np.float32)
    le, re = L[LEFT_EYE].mean(0).astype(np.float32), L[RIGHT_EYE].mean(0).astype(np.float32)
    eye_c = (le + re) / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx - eye_c[0]) * rt[0] + (yy - eye_c[1]) * rt[1]          # 얼굴 가로 (두 눈 가운데 = 0)
    v = (xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]            # 얼굴 세로 (턱 = 0, 위가 +)
    ou = (L[OVAL] - eye_c) @ rt
    half_w = float(max(-ou.min(), ou.max()))
    v_eye = float((eye_c - chin) @ up)
    v_lip = float((L[0] - chin) @ up)
    v_nose = float((L[2] - chin) @ up)                              # 코 밑
    out = rgb

    if abs(width) > 0.001:
        # 얼굴 옆선 전체(이마 옆~관자놀이~볼)를 가로로. 얼굴 밖은 바깥으로 갈수록 덜.
        wv = _ss((v + 0.15 * fh) / (0.3 * fh)) * (1 - _ss((v - 1.05 * fh) / (0.35 * fh)))
        wu = 1 - _ss((np.abs(u) - 1.15 * half_w) / (0.9 * half_w))
        out = _hscale(out, xx, yy, u, rt, 1 + float(np.clip(width, -0.2, 0.15)) * wv * wu)

    if abs(jaw) > 0.001:
        # 턱: 턱 모서리(귀 아래 각진 곳) 두 군데에 붓을 대고 바깥(+, 각진 남자 턱) 또는 안쪽(-, 갸름한 V라인)으로.
        # 볼·턱 끝(가운데)은 거의 안 움직여서 얼굴이 부어 보이지 않아요.
        A = float(np.clip(jaw, -0.2, 0.25)) * half_w * 0.6
        R = 0.3 * fh
        corners = []
        for gi in (172, 397):
            g = L[gi].astype(np.float32)
            sgn = 1.0 if (g - eye_c) @ rt > 0 else -1.0
            dvec = sgn * rt * 0.9 - up * 0.35                     # 바깥 + 살짝 아래
            dvec = dvec / (np.linalg.norm(dvec) + 1e-6)
            corners.append((g, dvec))

        def disp_jaw(X, Y):
            Dx = np.zeros_like(X); Dy = np.zeros_like(Y)
            for g, dv in corners:
                ox, oy = X - g[0], Y - g[1]
                k_ = np.clip(1 - (ox * ox + oy * oy) / (R * R), 0, 1) ** 2
                Dx += A * k_ * dv[0]; Dy += A * k_ * dv[1]
            return Dx, Dy
        out = _forward(out, xx, yy, disp_jaw)

    if abs(gap) > 0.001:
        # 미간: 두 눈(눈썹 아래~눈 밑)을 덩어리째 가운데 쪽(-) 또는 바깥쪽(+)으로
        gap_half = float(np.linalg.norm(re - le)) / 2
        ews = [float(np.linalg.norm(L[idx].max(0) - L[idx].min(0))) for idx in (LEFT_EYE, RIGHT_EYE)]
        R = 0.9 * max(ews)
        move = float(np.clip(gap, -0.25, 0.25)) * gap_half
        sides = [(le, -1.0 if (le - eye_c) @ rt < 0 else 1.0), (re, -1.0 if (re - eye_c) @ rt < 0 else 1.0)]

        def disp_gap(X, Y):
            Dx = np.zeros_like(X); Dy = np.zeros_like(Y)
            for c, sgn in sides:
                ox, oy = X - c[0], Y - c[1]
                k_ = np.clip(1 - (ox * ox + oy * oy) / (R * R), 0, 1) ** 2
                Dx += sgn * move * k_ * rt[0]; Dy += sgn * move * k_ * rt[1]
            return Dx, Dy
        out = _forward(out, xx, yy, disp_gap)
        le = le + sides[0][1] * move * rt                           # 눈 크기 붓도 옮긴 눈을 따라감
        re = re + sides[1][1] * move * rt

    if abs(eye) > 0.001:
        caps = []
        for idx, ci, c0 in ((LEFT_EYE, 468, le), (RIGHT_EYE, 473, re)):
            pts = L[idx]
            ew = float(np.linalg.norm(pts.max(0) - pts.min(0)))
            c = c0 if (abs(gap) > 0.001 or len(L) <= 473) else L[ci].astype(np.float32)
            caps.append((c, max(6.0, 0.85 * ew)))
        s_b = float(np.clip(eye, -0.2, 0.3)) * 1.5                  # 가운데 확대율 ≈ 1 + s_b

        def disp_eye(X, Y):
            Dx = np.zeros_like(X); Dy = np.zeros_like(Y)
            for c, R in caps:
                ox, oy = X - c[0], Y - c[1]
                k_ = np.clip(1 - (ox * ox + oy * oy) / (R * R), 0, 1) ** 2
                Dx += s_b * ox * k_; Dy += s_b * oy * k_
            return Dx, Dy
        out = _forward(out, xx, yy, disp_eye)

    if abs(mid) > 0.001 and v_eye > v_lip + 5:
        # 중안부(눈~윗입술): - 면 입·턱이 올라가고, + 면 내려가요. 목에서 서서히 원래대로.
        span = v_eye - v_lip
        delta = -float(np.clip(mid, -0.3, 0.2)) * span
        lip_new = v_lip + delta
        vs = np.where(v >= lip_new, v_lip + (v - lip_new) * (span / max(1.0, v_eye - lip_new)), v - delta)
        vs = np.where(v >= v_eye, v, vs)
        wgt = _ss((v + 0.35 * fh) / (0.35 * fh)) * (1 - _ss((np.abs(u) - 1.15 * half_w) / (0.8 * half_w)))
        vs = v + (vs - v) * wgt
        px = xx + (vs - v) * up[0]
        py = yy + (vs - v) * up[1]
        out = _remap(out, px, py)
    return out
