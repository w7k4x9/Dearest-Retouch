"""코 광택(하이라이트) 지우기.
얼굴 랜드마크로 코 영역을 잡고, 그 안에서 주변 피부보다 확 밝게 튀는 작은 점/선만 골라
주변 피부색으로 메워요. 코 선(어두운 선)과 그림자는 건드리지 않아요."""
import numpy as np, cv2
from PIL import Image

# 코 영역 경계 (MediaPipe 478점 기준): 콧대 위쪽부터 콧방울, 코 끝 아래까지
# 콧대 중간(197)부터 코끝·콧방울까지. 눈 사이(168, 6)는 머리카락·눈꼬리가 걸려서 뺌
NOSE_OUTLINE = [197, 195, 5, 4, 1, 19, 94, 2, 97, 98, 326, 327, 129, 358, 64, 294, 48, 278, 49, 279, 209, 429, 198, 420]
NOSE_CORE = [6, 197, 195, 5, 4, 1, 19, 94, 2]


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def shine_mask(rgb, L, sens=1.0):
    """rgb float32 0..1, L (478,2) 같은 좌표계. 반환: (mask float32 HxW, roi box) 또는 (None, None)."""
    h, w = rgb.shape[:2]
    pts = L[NOSE_OUTLINE].astype(np.float32)
    c = pts.mean(0)
    face_w = np.ptp(L[[234, 454], 0])
    nose_w = max(np.ptp(L[[129, 358], 0]), face_w * 0.12, 6)
    pts = (pts - c) * 1.25 + c                                  # 살짝 넓게
    pts = cv2.convexHull(pts.reshape(-1, 1, 2)).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(0) - nose_w * 0.3).astype(int)
    x1, y1 = np.ceil(pts.max(0) + nose_w * 0.3).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, None
    roi = rgb[y0:y1, x0:x1]
    poly = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(poly, [np.round(pts - [x0, y0]).astype(np.int32)], 1)
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2Lab)
    Lc, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # 화이트 톱햇: 구조 요소보다 '작은' 밝은 점만 남음. 그림자 경계의 밝은 면처럼 넓은 영역은 안 걸림
    k = int(max(5, round(nose_w * 0.28))) | 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(Lc, cv2.MORPH_OPEN, se)
    dL = Lc - opened
    chroma = np.sqrt(a * a + b * b)
    ref_c = cv2.morphologyEx(chroma, cv2.MORPH_CLOSE, se)       # 주변 채도
    whiter = _smooth(ref_c - chroma, 0.0, 6.0)                  # 주변보다 하얗게 뜬 곳
    # 광택 = 주변보다 확 밝고(톱햇), 거의 흰색이고(밝기 높고 채도가 주변의 절반 이하), 작은 점·짧은 선
    k2 = int(max(7, round(nose_w * 0.6))) | 1
    skin_L = cv2.medianBlur(np.clip(Lc * 2.55, 0, 255).astype(np.uint8), min(k2, 255)).astype(np.float32) / 2.55
    bright = _smooth(dL, 7.0 / sens, 13.0 / sens) * _smooth(Lc - skin_L, 5.0 / sens, 10.0 / sens)
    white = _smooth(Lc, 84, 91) * _smooth(ref_c - chroma, 4.0 / sens, 9.0 / sens)
    m = bright * white * poly
    bm = (m > 0.3).astype(np.uint8)
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(bm, 8)
    keep = np.zeros_like(bm)
    max_area = (nose_w ** 2) * 0.03 * sens * sens
    max_len = nose_w * 0.24 * sens
    rg = max(2, int(round(nose_w * 0.05)))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rg * 2 + 1, 2 * rg * 2 + 1))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rg + 1, 2 * rg + 1))
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        ln = max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT])
        if not (2 <= area <= max_area and ln <= max_len):
            continue
        # 둘레가 고른 피부여야 진짜 광택: 그림자 경계·코선·배경이 끼면 제외
        x, y, ww, hh = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        p = 3 * rg + 2
        X0, Y0, X1, Y1 = max(0, x - p), max(0, y - p), min(bm.shape[1], x + ww + p), min(bm.shape[0], y + hh + p)
        comp = (lab_cc[Y0:Y1, X0:X1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, k_out) - cv2.dilate(comp, k_in)) > 0
        if ring.sum() < 6:
            continue
        rl = lab[Y0:Y1, X0:X1][ring]
        med = np.median(rl, axis=0)
        d = np.linalg.norm(rl - med, axis=1)
        if (d < 9).mean() < 0.8 or (rl[:, 0] < med[0] - 15).mean() > 0.05:
            continue
        keep[lab_cc == i] = 1
    if keep.sum() == 0:
        return None, None
    grow = max(1, int(round(nose_w * 0.04)))
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    soft = np.maximum(m, keep.astype(np.float32)) * cv2.dilate(keep, np.ones((3, 3), np.uint8))
    soft = cv2.GaussianBlur(soft.astype(np.float32), (0, 0), max(0.6, grow * 0.7))
    full = np.zeros((h, w), np.float32)
    full[y0:y1, x0:x1] = np.clip(soft * 1.3, 0, 1)
    return full, (x0, y0, x1, y1)


def fill(rgb, mask, box, strength=1.0):
    """마스크 부분을 주변 피부로 메움 (광택과 진한 선은 빼고 평균낸 색)."""
    x0, y0, x1, y1 = box
    pad = max(6, (x1 - x0) // 4)
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(rgb.shape[1], x1 + pad), min(rgb.shape[0], y1 + pad)
    roi = rgb[Y0:Y1, X0:X1]
    m = mask[Y0:Y1, X0:X1]
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2Lab)
    hard = (m > 0.05).astype(np.uint8)
    ring = cv2.dilate(hard, np.ones((9, 9), np.uint8)) - cv2.dilate(hard, np.ones((3, 3), np.uint8))
    if ring.sum() < 5:
        return rgb
    skin = np.median(lab[ring > 0], axis=0)
    dist = np.linalg.norm(lab - skin, axis=-1)
    wgt = (1 - np.clip(m * 3, 0, 1)) * _smooth(14.0 - dist, 0.0, 6.0)   # 광택 빼고, 피부색 비슷한 곳만
    sig = max(2.0, (x1 - x0) * 0.08)
    num = cv2.GaussianBlur(roi * wgt[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(wgt.astype(np.float32), (0, 0), sig)[..., None] + 1e-4
    est = num / den
    a = (m * strength)[..., None]
    out = rgb.copy()
    out[Y0:Y1, X0:X1] = roi * (1 - a) + est * a
    return out


def remove_shine(rgb, L, strength=1.0, sens=1.0):
    """반환: (결과 rgb, mask 또는 None, 지운 곳 개수)"""
    if L is None or strength <= 0:
        return rgb, None, 0
    mask, box = shine_mask(rgb, L, sens)
    if mask is None:
        return rgb, None, 0
    n = cv2.connectedComponents((mask > 0.3).astype(np.uint8))[0] - 1
    return fill(rgb, mask, box, strength), mask, n


def apply_pil(im, strength=1.0, sens=1.0, L='auto'):
    """PIL 이미지에 적용. 반환: (이미지, 상태) 상태 = 'fixed' | 'none' | 'noface'"""
    import face
    rgb_im = im.convert('RGB')
    if isinstance(L, str):
        L = face.landmarks(rgb_im)
    if L is None:
        return im, 'noface'
    rgb = np.asarray(rgb_im, np.float32) / 255.0
    out, mask, n = remove_shine(rgb, L, strength, sens)
    if mask is None:
        return im, 'none'
    res = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
    if im.mode == 'RGBA':
        res.putalpha(im.getchannel('A'))
    return res, 'fixed'
