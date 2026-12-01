"""배경 흐림 (아이폰 인물 모드처럼 인물과 배경 사이 뎁스).
애니 분할 AI 로 인물(머리카락 끝까지)을 오리고, 배경만 흐리게 + 채도를 살짝 낮춰요.
- 인물에서 멀어질수록 조금 더 흐려져서 자연스러운 거리감이 나요.
- 배경을 흐릴 때 인물 색이 번지지 않게(후광 없게) 인물을 뺀 채로 흐려요.
- 인물 테두리는 살짝 부드럽게 녹여요."""
import numpy as np
import cv2


def _blur_bg(rgb, keep, sigma):
    """keep(0..1, 배경=1)만 가지고 흐림: 인물 색이 배경으로 번지지 않음"""
    if sigma < 0.3:
        return rgb
    k = keep[..., None]
    num = cv2.GaussianBlur(rgb * k, (0, 0), sigma)
    den = cv2.GaussianBlur(keep, (0, 0), sigma)[..., None]
    out = num / np.maximum(den, 1e-3)
    # 인물에 완전히 둘러싸인 곳(배경 정보가 없는 곳)은 그냥 흐린 원본
    plain = cv2.GaussianBlur(rgb, (0, 0), sigma)
    w = np.clip(den * 4, 0, 1)
    return out * w + plain * (1 - w)


def apply(rgb, alpha, blur=0.5, desat=0.25, edge=0.5):
    """rgb float32 0..1, alpha 0..1 (인물=1). blur 0..1, desat 0..0.6, edge 0..1 (테두리 부드러움)"""
    if alpha is None or (blur <= 0.001 and desat <= 0.001):
        return rgb
    h, w = rgb.shape[:2]
    a = np.clip(alpha.astype(np.float32), 0, 1)
    try:
        # AI 알파의 배경 잡티(0.3~0.5)·옷 안쪽 반투명을 정리: 안 그러면 배경 일부가 안 흐려지고, 흰 옷·팔이 반쯤 흐려져 구멍처럼 보임
        from head import clean_matte
        a = clean_matte(a)
    except Exception:
        pass
    if a.mean() < 0.01 or a.mean() > 0.97:
        return rgb                                   # 인물이 없거나 화면을 꽉 채움
    s = max(h, w)
    # 인물에서 떨어진 거리(그림 크기 대비) → 가까운 배경은 덜, 먼 배경은 더 흐리게
    dist = cv2.distanceTransform(((a < 0.5) * 255).astype(np.uint8), cv2.DIST_L2, 5) / s
    far = np.clip(dist / 0.12, 0, 1)
    far = far * far * (3 - 2 * far)
    keep = 1 - a
    s1 = blur * s * 0.0035                           # 가까운 배경
    s2 = blur * s * 0.009                            # 먼 배경
    near_b = _blur_bg(rgb, keep, s1)
    far_b = _blur_bg(rgb, keep, s2)
    bg = near_b * (1 - far[..., None]) + far_b * far[..., None]
    if desat > 0.001:
        lab = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2Lab)
        lab[..., 1:] *= (1 - desat)
        bg = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    # 인물 테두리: 살짝 녹이기 (머리카락 잔털은 원래 알파가 반투명이라 그대로 살아요)
    if edge > 0.001:
        er = max(0.6, edge * s * 0.0015)
        a_soft = cv2.GaussianBlur(a, (0, 0), er)
        a = np.minimum(a, a_soft * 1.15)              # 바깥으로 번지지 않고 안쪽 테두리만 부드럽게
    a3 = np.clip(a, 0, 1)[..., None]
    # 반투명 테두리(머리카락 끝)에 섞여 있던 '선명한 배경'을 빼고 인물 색만 남김 → 흐린 배경 위에 자연스럽게
    bg_est = _blur_bg(rgb, keep, max(1.5, s * 0.0015))
    fg = (rgb - bg_est * (1 - a3)) / np.maximum(a3, 0.05)
    fg = np.where((a3 > 0.02) & (a3 < 0.97), np.clip(fg, 0, 1), rgb)
    return np.clip(fg * a3 + bg * (1 - a3), 0, 1)
