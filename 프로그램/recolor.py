"""캐릭터별 머리색·눈 색 바꾸기.
- 머리: 캐릭터를 오려낸 뒤(애니 분할 AI), 정수리 머리카락 색을 기준으로 '이어진 머리카락'만 골라요.
        얼굴 피부·옷은 피부/옷 색과 비교해서 빼요. '고른 색만' 모드면 그 색 계열만 바꿔요(예: 회색 브릿지는 그대로).
- 눈:   얼굴 랜드마크의 눈 윤곽 안에서 색이 있는 홍채만 골라요(흰자·눈동자·속눈썹·피부 제외).
- 색 바꾸는 방식: 명암(밝고 어두운 결)은 그대로 두고, 색상은 목표 색으로 옮기고, 채도·밝기는 목표 색에 맞춰 비율로 조정."""
import re
import numpy as np, cv2
from head import _ss, _palette, _pdist, segment

LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def hex2rgb(hx):
    hx = hx.lstrip('#')
    return np.array([int(hx[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def hsv(rgb):
    return cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2HSV)      # H 0..360, S,V 0..1


def from_hsv(h):
    return np.clip(cv2.cvtColor(h.astype(np.float32), cv2.COLOR_HSV2RGB), 0, 1)


def hue_dist(a, b):
    return np.abs(((a - b + 180) % 360) - 180)


def _poly(shape, pts, scale=(1, 1)):
    pts = np.asarray(pts, np.float32); c = pts.mean(0)
    pts = (pts - c) * np.array(scale, np.float32) + c
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m


# ------------------------------------------------------------------ 머리
def hair_mask(rgb, L, alpha=None, src_hue=None, src_tol=30.0):
    """(H,W) 0..1 머리카락 마스크. src_hue 가 있으면 정수리 대신 그 색으로 머리카락을 찾음(모자 써도 OK)."""
    cv2.setRNGSeed(1234)      # 색 묶기(kmeans)가 매번 달라 미리보기와 저장 결과가 조금씩 달랐음 → 항상 같게
    h, w = rgb.shape[:2]
    if alpha is None:
        alpha = segment((rgb * 255 + 0.5).astype(np.uint8))
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(chin - top))
    up = (top - chin) / (fh + 1e-6); rt = np.array([-up[1], up[0]], np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - chin[0], yy - chin[1]
    u = np.abs(dx * rt[0] + dy * rt[1]) / fh
    v = (dx * up[0] + dy * up[1]) / fh
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    # 머리카락 색: 정수리 / 피부 색: 볼·코 / 옷 색: 턱 한참 아래
    Hs = hsv(rgb)
    if src_hue is not None:
        near = (1 - _ss((hue_dist(Hs[..., 0], src_hue) - src_tol) / 12.0)) * _ss((Hs[..., 1] - 0.15) / 0.12)
        near_zone = near * ((v > 0.3) & (u < 1.4) & (alpha > 0.5))
        hc = _palette(lab, near_zone > 0.6)
    else:
        hc = _palette(lab, (v > 1.05) & (u < 1.1) & (alpha > 0.6))
    if hc is None:
        return np.zeros((h, w), np.float32)
    face_in = _poly((h, w), L[FACE_OVAL], (0.8, 0.8)) > 0
    eyes_v = float(np.mean([((L[i] - chin) @ up) / fh for i in LEFT_EYE + RIGHT_EYE]))
    sc = _palette(lab, face_in & (v < eyes_v - 0.08) & (v > 0.15) & (alpha > 0.6), k=3)
    bc = _palette(lab, (v < -0.8) & (v > -2.0) & (u < 1.8) & (alpha > 0.6), k=4)
    dh = _pdist(lab, hc)
    m = 1 - _ss((dh - 10.0) / 8.0)
    if sc is not None:
        m = m * _ss((_pdist(lab, sc) - dh + 1.0) / 5.0)
    if bc is not None:
        m = m * _ss((_pdist(lab, bc) - dh + 2.0) / 6.0)
    # 얼굴(눈썹 아래)은 머리카락 아님, 단 앞머리는 색이 머리카락이면 허용
    face_low = (_poly((h, w), L[FACE_OVAL], (0.92, 0.92)) > 0) & (v < eyes_v + 0.05)
    m = m * (1 - face_low * 0.85)
    zone = (1 - _ss((u - 1.8) / 0.25)) * (1 - _ss(-v / 0.8)) * (1 - _ss((v - 2.8) / 0.3))
    m = m * zone * np.clip(alpha * 1.4, 0, 1)
    # 정수리 머리카락과 이어진 덩어리만
    cand = (m > 0.45).astype(np.uint8)
    r = max(2, int(round(fh * 0.012)))
    cand_c = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab_cc = cv2.connectedComponents(cand_c, connectivity=8)
    if src_hue is not None:
        m = m * (1 - _ss((hue_dist(Hs[..., 0], src_hue) - src_tol - 10) / 15.0))
        # 머리카락이 피부보다 확실히 쨍하면(주황 머리 vs 햇빛 받은 피부) 채도로 피부를 걸러냄
        S = Hs[..., 1]
        crown = (m > 0.5) & (v > 0.9) & (u < 0.9)
        cheek = face_in & (v < eyes_v - 0.08) & (v > 0.15) & (alpha > 0.6)
        if crown.sum() > 50 and cheek.sum() > 50:
            s_hair, s_skin = float(np.median(S[crown])), float(np.percentile(S[cheek], 80))
            if s_hair - s_skin > 0.1:
                cut = (s_hair + s_skin) / 2
                m = m * _ss((S - cut + 0.04) / 0.08)
        cand = (m > 0.45).astype(np.uint8)
        cand_c = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        n, lab_cc = cv2.connectedComponents(cand_c, connectivity=8)
        seed = (v > 0.5) & (u < 1.0) & (cand_c > 0)
    else:
        seed = (v > 1.0) & (u < 1.2) & (cand_c > 0)
    ids = np.unique(lab_cc[seed]); ids = ids[ids > 0]
    kept = np.isin(lab_cc, ids).astype(np.float32)
    kept = cv2.dilate(kept, np.ones((3, 3), np.uint8))
    out = np.clip(m * 1.25, 0, 1) * kept
    return cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.8)


# ------------------------------------------------------------------ 눈
def eye_guess(L):
    """얼굴 랜드마크로 찾은 눈동자 위치 [(cx, cy, r), ...] (그림 왼쪽 눈 먼저). 화면에 '찾은 눈' 원으로 보여줄 때 씀."""
    if L is None:
        return []
    has_iris = len(L) > 477
    out = []
    for idx, ci, ring in ((LEFT_EYE, 468, (469, 470, 471, 472)), (RIGHT_EYE, 473, (474, 475, 476, 477))):
        pts = L[idx]
        ew = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        if ew < 8:
            continue
        if has_iris:
            c = L[ci].astype(np.float32)
            r_mp = float(np.mean([np.linalg.norm(L[j] - c) for j in ring]))
        else:
            c = pts.mean(0).astype(np.float32); r_mp = ew * 0.18
        r_ir = float(np.clip(r_mp, ew * 0.18, ew * 0.3))
        out.append((float(c[0]), float(c[1]), max(r_ir * 1.8, ew * 0.42)))
    return sorted(out, key=lambda e: e[0])


def eye_mask(rgb, L, debug=None, odd=False, per_eye=False, fix=None):
    """fix: 사용자가 직접 잡은 눈 [(cx, cy, r), ...] (픽셀). 있으면 얼굴 인식 대신 그 원 안에서 홍채를 찾아요.
    r 은 홍채를 덮는 원의 반지름. 얼굴을 못 찾은 그림(L=None)도 이걸로 칠할 수 있어요."""
    cv2.setRNGSeed(1234)
    """(H,W) 0..1 홍채 마스크.
    애니 그림은 얼굴 랜드마크의 '눈 윤곽'이 아래 눈꺼풀 쪽으로 잡히는 일이 많아서(반쯤 감은 눈, 기울어진 얼굴),
    윤곽 대신 '눈동자 중심' 랜드마크를 기준으로 홍채를 찾아요.
    1) 눈동자 중심 근처의 색 있는 픽셀로 홍채 색을 정하고
    2) 중심 둘레 원 안에서 그 색과 비슷하고(눈꺼풀·머리카락·피부·흰자 제외) 중심과 이어진 픽셀만 골라요.
    감은 눈(가운데에 색이 거의 없음)은 건너뛰어요."""
    h, w = rgb.shape[:2]
    H = hsv(rgb)
    hue, sat, val = H[..., 0], H[..., 1], H[..., 2]
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    ab = lab[..., 1:]
    chroma = np.hypot(ab[..., 0], ab[..., 1])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fix = [tuple(map(float, f[:3])) for f in (fix or []) if f is not None and len(f) >= 3 and f[2] > 2]
    if fix:
        # 직접 잡은 눈: 피부 색은 눈 둘레(원 바깥 띠)에서 가져와요
        eyes = np.zeros((h, w), np.uint8); band = np.zeros((h, w), bool)
        for fx_, fy_, fr_ in fix:
            dd = np.hypot(xx - fx_, yy - fy_)
            eyes |= (dd < fr_ * 1.3).astype(np.uint8); band |= (dd > fr_ * 1.6) & (dd < fr_ * 3.0)
        face_in = band
        if L is not None:
            face_in = band & (_poly((h, w), L[FACE_OVAL], (0.9, 0.9)) > 0)
            if face_in.sum() < 50:
                face_in = band
    else:
        face_in = _poly((h, w), L[FACE_OVAL], (0.75, 0.75)) > 0
        eyes = np.zeros((h, w), np.uint8)
        for idx in (LEFT_EYE, RIGHT_EYE):
            eyes |= _poly((h, w), L[idx], (1.3, 2.6))
    sc = _palette(lab, face_in & (eyes == 0), k=3)
    colored = _ss((sat - 0.12) / 0.12) * _ss((val - 0.14) / 0.12) * (1 - _ss((val - 0.97) / 0.03) * (sat < 0.15))
    if sc is not None:
        colored = colored * _ss((_pdist(lab, sc) - 8.0) / 6.0)          # 피부·눈두덩 빼기
    # 피부 색 방향(눈꺼풀·그늘·볼은 밝기만 다르고 색 방향은 같음): 그 방향과 가까운 색은 홍채가 아님
    if sc is not None:
        sab = np.asarray(sc, np.float32)[:, 1:]
        s_ang = np.degrees(np.arctan2(sab[:, 1].mean(), sab[:, 0].mean()))
    else:
        s_ang = 60.0                                         # 일반적인 살색 방향
    def _ang_far(v):
        an = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
        dd = np.abs(((an - s_ang + 180) % 360) - 180)
        return _ss((dd - 18) / 14.0)
    skin_far = np.maximum(_ang_far(ab), _ss((6 - chroma) / 3.0) * 0)   # 색 방향이 피부와 다른 정도 0..1
    skin_far = np.where(chroma < 4, 0.0, skin_far).astype(np.float32)
    out = np.zeros((h, w), np.float32)
    has_iris = L is not None and len(L) > 477
    an = np.degrees(np.arctan2(ab[..., 1], ab[..., 0]))

    def angd(x, y):
        return np.abs(((x - y + 180) % 360) - 180)

    # 1) 눈마다 홍채 색 후보 찾기
    eyes_info = []
    if fix:
        srcs = [('fix', f) for f in sorted(fix, key=lambda f: f[0])]
    else:
        srcs = [('lm', e) for e in ((LEFT_EYE, 468, (469, 470, 471, 472)), (RIGHT_EYE, 473, (474, 475, 476, 477)))]
    for kind, src in srcs:
        if kind == 'fix':
            # 원 = 홍채를 덮는 크기. 안쪽 0.55 를 홍채 중심부로 보고, 원 밖으로는 거의 안 나가게
            c = np.array(src[:2], np.float32); R = float(src[2])
            r_ir = R * 0.55; ew = R / 0.42
            pts = np.array([[c[0] - ew / 2, c[1]], [c[0] + ew / 2, c[1]]], np.float32)
        else:
            idx, ci, ring = src
            pts = L[idx]
            ew = float(np.linalg.norm(pts.max(0) - pts.min(0)))
            if ew < 8:
                continue
            if has_iris:
                c = L[ci].astype(np.float32)
                r_mp = float(np.mean([np.linalg.norm(L[j] - c) for j in ring]))
            else:
                c = pts.mean(0).astype(np.float32); r_mp = ew * 0.18
            r_ir = float(np.clip(r_mp, ew * 0.18, ew * 0.3))
            R = max(r_ir * 1.8, ew * 0.42)
        dist = np.hypot(xx - c[0], yy - c[1])
        # 중심 둘레의 색 있는 픽셀을 색끼리 묶고, 피부(눈꺼풀·그늘)와 다르고 진한 묶음을 홍채로
        seed_zone = dist < r_ir * 1.3
        sel = seed_zone & (colored > 0.5) & (skin_far > 0.5)
        if sel.sum() < max(8, 0.08 * seed_zone.sum()):
            if debug is not None: debug.append(('감은 눈/색 없음', int(sel.sum()), int(seed_zone.sum())))
            continue
        pts_ab = ab[sel].astype(np.float32)
        kk = int(min(3, len(pts_ab) // 8))
        c_ab, bs = np.median(pts_ab, 0), float(np.hypot(*np.median(pts_ab, 0))) * len(pts_ab) ** 0.5
        if kk >= 2:
            _, lb, cents = cv2.kmeans(pts_ab, kk, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
            lb = lb.ravel(); best, bs = None, -1.0
            for j in range(kk):
                cnt = int((lb == j).sum())
                if cnt < max(6, 0.15 * len(pts_ab)):
                    continue
                sc_j = float(_ang_far(cents[j]) * np.hypot(*cents[j]) * cnt ** 0.5)   # 흰자(옅은 색)보다 진한 홍채 쪽
                if sc_j > bs:
                    bs, best = sc_j, j
            if best is not None:
                c_ab = np.median(pts_ab[lb == best], 0)
        eyes_info.append(dict(ew=ew, c=c, r_ir=r_ir, R=R, dist=dist, sel=sel, c_ab=c_ab, score=bs, pts=pts))
    if not eyes_info:
        return [] if per_eye else out
    # 2) 두 눈은 같은 색이에요. 더 확실한 눈의 색을 기준으로, 그늘진 눈이 엉뚱한 색(흰자 그늘 등)을 잡았으면 고쳐요
    ref = max(eyes_info, key=lambda e: e['score'])
    ref_ang = float(np.degrees(np.arctan2(ref['c_ab'][1], ref['c_ab'][0])))
    for e in eyes_info:
        c_ab = e['c_ab']
        if not odd and e is not ref and angd(float(np.degrees(np.arctan2(c_ab[1], c_ab[0]))), ref_ang) > 35:
            ok = e['sel'] & (angd(an, ref_ang) < 30)
            if ok.sum() < 6:
                if debug is not None: debug.append(('다른 눈과 색이 달라 건너뜀',))
                continue
            c_ab = np.median(ab[ok], 0)
        c_ch = float(np.hypot(*c_ab))
        if c_ch < 5:
            if debug is not None: debug.append(('회색 눈', c_ch))
            continue
        ew, c, r_ir, R, dist = e['ew'], e['c'], e['r_ir'], e['R'], e['dist']
        # 3) 원 안에서 같은 색 방향 + 너무 흐리지 않은 픽셀
        #    (홍채는 위가 어둡고 아래가 밝은 그라데이션이라 밝기·채도는 넓게 허용)
        c_ang = float(np.degrees(np.arctan2(c_ab[1], c_ab[0])))
        m = colored * skin_far * (dist < R) * (1 - _ss((angd(an, c_ang) - 28) / 12.0)) * _ss((chroma - 0.3 * c_ch) / (0.15 * c_ch + 1))
        m = m * (1 - _ss((dist - R * (0.92 if fix else 0.85)) / (R * (0.08 if fix else 0.15))))
        # 4) 중심과 이어진 덩어리만 (직접 잡은 원은 원 안이 전부 눈이라 머리카락·반사광에 끊긴 조각도 포함)
        n, lbl = cv2.connectedComponents((m > 0.5).astype(np.uint8), connectivity=8)
        near = np.unique(lbl[(dist < (R * 0.95 if fix else r_ir * 1.3)) & (m > 0.5)]); near = near[near > 0]
        if not len(near):
            continue
        keep = cv2.dilate(np.isin(lbl, near).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        m = m * keep
        # 5) 가장자리 테두리: 바로 옆 같은 색 계열은 마저 포함
        hs = hue[m > 0.5]; a_ = np.deg2rad(hs)
        h0 = np.rad2deg(np.arctan2(np.sin(a_).mean(), np.cos(a_).mean())) % 360
        rr = max(1, int(round(ew * 0.03)))
        ringm = cv2.dilate((m > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))).astype(bool)
        fr = ringm & (dist < R) & (hue_dist(hue, h0) < 30)
        m = np.maximum(m, fr * _ss((sat - 0.08) / 0.1) * _ss((val - 0.12) / 0.1))
        if debug is not None: debug.append(('ok', round(c_ch, 1), round(r_ir, 1), int((m > 0.5).sum())))
        out = np.maximum(out, m.astype(np.float32))
        e['mask'] = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)
    if per_eye:
        # 캐릭터의 오른쪽 눈 = 얼굴을 정면으로 봤을 때 그림 왼쪽 (고개를 돌려도 얼굴 방향 기준으로 판단)
        if L is None:      # 직접 잡은 눈만 있을 때: 그림 왼쪽이 캐릭터 오른쪽 눈
            found = sorted([e for e in eyes_info if 'mask' in e], key=lambda e: float(e['c'][0]))
            return [(e['mask'], 'R' if i == 0 and len(found) > 1 else ('L' if len(found) > 1 else 'R')) for i, e in enumerate(found)]
        up = L[10] - L[152]; up = up / (np.linalg.norm(up) + 1e-6)
        rtv = np.array([-up[1], up[0]], np.float32)
        res = []
        found = [e for e in eyes_info if 'mask' in e]
        for e in found:
            others = [o for o in found if o is not e]
            ec = e['pts'].mean(0)
            if others:
                side = 'R' if (ec @ rtv) < (others[0]['pts'].mean(0) @ rtv) else 'L'
            else:   # 한쪽 눈만 보이면 얼굴 가운데(코)와 비교
                side = 'R' if (ec @ rtv) < (L[1] @ rtv) else 'L'
            res.append((e['mask'], side))
        return res
    return cv2.GaussianBlur(out, (0, 0), 0.8)


# ------------------------------------------------------------------ 색 바꾸기
BLENDS = ('shift', 'color', 'hue', 'multiply', 'screen', 'overlay', 'soft', 'lighten', 'darken')


def blend_layer(base, col, mode):
    """포토샵 레이어 혼합 모드처럼: 원래 그림(base) 위에 단색(col) 레이어를 그 모드로 얹은 결과 (0..1 RGB)."""
    b = np.clip(base, 0, 1).astype(np.float32)
    c = np.broadcast_to(np.asarray(col, np.float32).reshape(1, 1, 3), b.shape)
    if mode == 'multiply':
        return b * c
    if mode == 'screen':
        return 1 - (1 - b) * (1 - c)
    if mode == 'overlay':
        return np.where(b < 0.5, 2 * b * c, 1 - 2 * (1 - b) * (1 - c))
    if mode == 'soft':          # 소프트 라이트 (W3C 식)
        d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
        return np.where(c <= 0.5, b - (1 - 2 * c) * b * (1 - b), b + (2 * c - 1) * (d - b))
    if mode == 'lighten':
        return np.maximum(b, c)
    if mode == 'darken':
        return np.minimum(b, c)
    if mode in ('color', 'hue'):
        # 색상(Color): 밝기는 그대로, 색(색조+채도)만 목표 색 / 색조(Hue): 밝기·채도는 그대로, 색조만
        lab = cv2.cvtColor(b, cv2.COLOR_RGB2Lab)
        t = cv2.cvtColor(np.ascontiguousarray(c[:1, :1]), cv2.COLOR_RGB2Lab)[0, 0]
        if mode == 'color':
            lab[..., 1], lab[..., 2] = t[1], t[2]
        else:
            ch = np.hypot(lab[..., 1], lab[..., 2]); ang = np.arctan2(t[2], t[1])
            lab[..., 1], lab[..., 2] = ch * np.cos(ang), ch * np.sin(ang)
        return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    return b


def recolor(rgb, mask, target_hex, strength=1.0, src_hue=None, src_tol=30.0, keep_light=0.0, set_hue=False, blend='shift'):
    """mask 영역을 목표 색으로. src_hue 가 있으면 그 색 계열만 바꿈.
    keep_light: 0 이면 밝기도 목표 색에 맞추고, 1 이면 원래 밝기 유지."""
    if mask is None or mask.max() < 0.05:
        return rgb, mask
    H = hsv(rgb)
    m = mask.copy()
    if src_hue is not None:
        m = m * (1 - _ss((hue_dist(H[..., 0], src_hue) - src_tol) / 12.0)) * _ss((H[..., 1] - 0.08) / 0.1)
    sel = m > 0.5
    if sel.sum() < 10:
        return rgb, m
    if blend and blend != 'shift' and blend in BLENDS:
        new = blend_layer(rgb, hex2rgb(target_hex), blend)
        a = (np.clip(m, 0, 1) * strength)[..., None]
        return rgb * (1 - a) + new * a, m
    tgt = hsv(hex2rgb(target_hex)[None, None])[0, 0]
    sat_px = sel & (H[..., 1] > 0.15)
    if sat_px.sum() > 10:
        ang = np.deg2rad(H[..., 0][sat_px])
        h0 = np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360
    else:
        h0 = tgt[0]
    s0 = max(float(np.median(H[..., 1][sel])), 0.05)
    v0 = max(float(np.median(H[..., 2][sel])), 0.05)
    N = H.copy()
    N[..., 0] = tgt[0] if set_hue else (H[..., 0] + (tgt[0] - h0)) % 360   # 눈: 한 색으로(그늘진 쪽도 같은 색)
    N[..., 1] = np.clip(H[..., 1] * (tgt[1] / s0), 0, 1)
    vk = (tgt[2] / v0) * (1 - keep_light) + keep_light
    N[..., 2] = np.clip(H[..., 2] * vk, 0, 1)
    new = from_hsv(N)
    a = (np.clip(m, 0, 1) * strength)[..., None]
    return rgb * (1 - a) + new * a, m


def apply_profile(rgb, L, prof, alpha=None, eyes_fix=None, ai_ctx=None, hair_pts=None):
    """prof: {hair:{on, color, strength, mode('all'|'pick'), src_hue, src_tol, blend}, eyes:{on, color, strength}}
    eyes_fix: 사용자가 이 장에서 직접 잡은 눈 [(cx, cy, r), ...] (픽셀). 얼굴을 못 찾아도(L=None) 눈은 칠해요.
    ai_ctx: ai.Ctx (1.9.9) — 있으면 눈은 애니 눈 찾기 AI + SAM 으로 홍채만, 머리카락은 SAM 으로 '모양'을 따요.
            모델이 없거나 못 따낸 곳만 예전 방식(색 기준)으로.
    hair_pts: 사용자가 찍은 머리 점 [(x, y, 1=머리|0=아님)] (픽셀)
    반환 (rgb, masks dict)"""
    masks = {}
    use_ai = ai_ctx is not None
    if not prof or (L is None and not eyes_fix and not use_ai):
        return rgb, masks
    rgb_src = rgb                    # AI 마스크는 원래 그림으로 따냄
    hp = prof.get('hair') or {}
    if hp.get('on') and hp.get('color'):
        src = float(hp['src_hue']) if hp.get('mode') == 'pick' and hp.get('src_hue') is not None else None
        hm = None
        if use_ai:
            try:
                hm = ai_ctx.hair(rgb_src, alpha, L, hair_pts)
            except Exception:
                hm = None
        if hm is None and L is not None and alpha is not None:
            hm = hair_mask(rgb, L, alpha, src, float(hp.get('src_tol', 30)))
        if hm is not None:
            rgb, used = recolor(rgb, hm, hp['color'], float(hp.get('strength', 1)), src, float(hp.get('src_tol', 30)),
                                keep_light=float(hp.get('keep_light', 0.0)), blend=hp.get('blend') or 'shift')
            masks['hair'] = used
    rules = [c for c in (prof.get('clothes') or []) if c.get('on', True) and c.get('src') and c.get('color')]
    if rules and alpha is not None and L is not None:
        base = rgb.copy()            # 마스크는 전부 원본 색으로 계산 (규칙끼리 서로 영향 X)
        cms = [clothes_mask(base, L, alpha, c['src'], float(c.get('tol', 22))) for c in rules]
        acc = None
        for c, cm in zip(rules, cms):
            if acc is not None:
                cm = cm * (1 - acc)  # 앞 규칙이 이미 바꾼 곳은 건드리지 않음
            rgb = rgb + (recolor_lab(base, cm, c['src'], c['color'], float(c.get('strength', 1))) - base)
            acc = cm if acc is None else np.maximum(acc, cm)
        if acc is not None:
            masks['clothes'] = acc
    ep = prof.get('eyes') or {}
    if ep.get('on') and ep.get('color'):
        odd = bool(ep.get('odd') and ep.get('color2'))
        per = None
        if use_ai:
            try:
                per = ai_ctx.iris(rgb_src, eyes_fix)
            except Exception:
                per = None
            if per is not None and not per and L is None:
                per = None
        if per:
            # AI 로 따낸 홍채. 못 따낸 눈만 예전 방식(그 눈 자리 원)으로
            parts = []
            for m_, side, (cx, cy, r) in per:
                if m_ is None:
                    try:
                        m_ = eye_mask(rgb_src, None, fix=[(cx, cy, max(r, 3.0))])
                    except Exception:
                        m_ = None
                if m_ is not None:
                    parts.append((m_, side))
        elif L is not None or eyes_fix:
            parts = eye_mask(rgb, L, odd=True, per_eye=True, fix=eyes_fix) if odd else [(eye_mask(rgb, L, fix=eyes_fix), 'R')]
        else:
            parts = []
        used = None
        if odd:
            for m_, side in parts:
                col = ep['color'] if side == 'R' else ep['color2']
                rgb, u_ = recolor(rgb, m_, col, float(ep.get('strength', 1)), keep_light=0.6, set_hue=True)
                if u_ is not None:
                    used = u_ if used is None else np.maximum(used, u_)
        elif parts:
            em = parts[0][0]
            for m_, _ in parts[1:]:
                em = np.maximum(em, m_)
            rgb, used = recolor(rgb, em, ep['color'], float(ep.get('strength', 1)), keep_light=0.6, set_hue=True)
        if used is not None:
            masks['eyes'] = used
    return rgb, masks


def character_of(path, names):
    """파일 이름 앞부분(캐릭터_상황) 또는 폴더 이름으로 캐릭터 찾기"""
    import os
    base = os.path.splitext(os.path.basename(path))[0]
    head = re.split(r'[_\s]', base, 1)[0]
    if head in names:
        return head
    for part in reversed(os.path.normpath(os.path.dirname(path)).split(os.sep)):
        if part in names:
            return part
    for n in sorted(names, key=len, reverse=True):
        if base.startswith(n):
            return n
    return None


# ------------------------------------------------------------------ 옷
def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)


def clothes_mask(rgb, L, alpha, src_hex, tol=22.0):
    """캐릭터 몸(턱 아래)에서 src 색과 비슷한 곳. 얼굴·피부·배경 제외."""
    cv2.setRNGSeed(1234)
    h, w = rgb.shape[:2]
    lab = _lab(rgb)
    src = _lab(hex2rgb(src_hex)[None, None])[0, 0]
    # 밝기 차이(그림자·하이라이트)는 덜 따지고, 색 차이를 주로 봄
    # 색 있는 옷은 밝기 차이(주름 그림자)를 덜 따지고, 흰/회/검 옷은 밝기로 구분
    src_c = float(np.hypot(src[1], src[2]))
    lw = 0.45 if src_c > 15 else 0.45 + 0.5 * (1 - src_c / 15)
    d = np.sqrt(((lab[..., 0] - src[0]) * lw) ** 2 + (lab[..., 1] - src[1]) ** 2 + (lab[..., 2] - src[2]) ** 2)
    m = 1 - _ss((d - tol) / 8.0)
    chin, top = L[152].astype(np.float32), L[10].astype(np.float32)
    fh = float(np.linalg.norm(chin - top))
    up = (top - chin) / (fh + 1e-6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = ((xx - chin[0]) * up[0] + (yy - chin[1]) * up[1]) / fh
    # 얼굴은 제외 (일자로 자르지 않고 얼굴 윤곽만 빼서 옷깃·어깨는 높이 상관없이 포함)
    face_ex = _poly((h, w), L[FACE_OVAL], (1.08, 1.05)).astype(np.float32)
    face_ex = cv2.GaussianBlur(face_ex, (0, 0), max(1.5, fh * 0.02))
    m = m * (1 - face_ex)
    # 머리(눈 높이 위, 머리 폭 안)는 제외: 옷과 비슷한 색 머리카락·모자가 같이 바뀌지 않게
    rt = np.array([-up[1], up[0]], np.float32)
    u = np.abs((xx - chin[0]) * rt[0] + (yy - chin[1]) * rt[1]) / fh
    head_zone = _ss((v - 0.45) / 0.15) * (1 - _ss((u - 1.25) / 0.2))
    m = m * (1 - head_zone)
    # 피부 제외
    face_in = _poly((h, w), L[FACE_OVAL], (0.8, 0.8)) > 0
    sc = _palette(lab, face_in & (alpha > 0.6) & (v > 0.15) & (v < 0.6), k=3)
    if sc is not None:
        m = m * _ss((_pdist(lab, sc) - 7.0) / 5.0)
    m = m * np.clip(alpha * 1.3, 0, 1)
    m = cv2.morphologyEx(m.astype(np.float32), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 0.8)


def recolor_lab(rgb, mask, src_hex, target_hex, strength=1.0):
    """Lab 에서 원래 색 → 목표 색 만큼 옮김 (주름·그림자 명암은 유지). 흰 옷·검은 옷도 됨."""
    if mask is None or mask.max() < 0.05:
        return rgb
    lab = _lab(rgb)
    s = _lab(hex2rgb(src_hex)[None, None])[0, 0]
    t = _lab(hex2rgb(target_hex)[None, None])[0, 0]
    out = lab.copy()
    # 밝기: 원래 옷 밝기 범위를 목표 밝기 쪽으로 (어두운 옷 → 밝은 옷도 명암 유지)
    gain = 1.0 if s[0] < 5 else np.clip(t[0] / max(s[0], 1), 0.5, 2.0)
    out[..., 0] = np.clip(t[0] + (lab[..., 0] - s[0]) * (0.5 + 0.5 * gain), 0, 100)
    # 색: 원래 색에서 벗어난 정도(빛·반사)는 유지하고 중심만 목표 색으로
    out[..., 1] = t[1] + (lab[..., 1] - s[1]) * 0.6
    out[..., 2] = t[2] + (lab[..., 2] - s[2]) * 0.6
    new = np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    a = (np.clip(mask, 0, 1) * strength)[..., None]
    return rgb * (1 - a) + new * a
