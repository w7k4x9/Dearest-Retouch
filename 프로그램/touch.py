"""이 장 손보기: 핀(퍼펫 워프)·밀기 붓·광택 지우개.
좌표는 모두 '가로 길이로 나눈 비율'이라 미리보기(작은 그림)와 실제 저장(원본 크기)에 똑같이 들어가요.

per = {
  'pins':  [[sx, sy, dx, dy], ...]   핀: 원래 자리(s) → 옮긴 자리(d). 안 옮긴 핀은 그 자리를 붙잡아 둠
  'push':  [[x, y, dx, dy, r, s], ...] 밀기 붓 자국 (head.brush_field 와 같은 형식)
  'erase': [[x, y, r], ...]           광택 지우개 (칠한 곳을 주변 색으로 메움)
  'char':  True                       켜면 캐릭터만 움직이고 배경은 그대로 (드러난 곳만 메움)
  'off': bool, 'widen_off': bool, 'sh': [[lx, ly], [rx, ry]]   → app/core 쪽에서 씀
}
"""
import numpy as np
import cv2


# 이 장만 ± : 모든 장 값에 더하거나 빼는 슬라이더. (스위치, 최소, 최대)
DELTA_KEYS = {'head_amt': ('head', 0.0, 0.15), 'head_top': ('head', 0.0, 0.45), 'neck_amt': ('neck', 0.0, 0.35),
              'widen_amt': ('widen', 0.0, 0.15), 'face_w': ('faceshape', -0.15, 0.1), 'face_jaw': ('faceshape', -0.15, 0.2),
              'face_eye': ('faceshape', -0.15, 0.25), 'face_mid': ('faceshape', -0.2, 0.15)}


def eff_fx(fx, per):
    """모든 장 설정(fx)에 이 장의 ± 를 더한 설정. 모든 장에서 꺼져 있던 보정도 이 장에서 + 하면 이 장만 켜져요."""
    dd = (per or {}).get('d') or {}
    if not dd:
        return fx
    out = dict(fx)
    for k, (sw, lo, hi) in DELTA_KEYS.items():
        dv = float(dd.get(k, 0) or 0)
        if abs(dv) < 1e-6:
            continue
        if k == 'head_top' and not (out.get('head') or abs(float(dd.get('head_amt', 0) or 0)) > 1e-6):
            continue
        base = float(out.get(k, 0) or 0) if out.get(sw) else 0.0
        v = min(hi, max(lo, base + dv))
        out[k] = v
        if k != 'head_top':
            out[sw] = bool(out.get(sw)) or abs(v) > 1e-4
    if out.get('head') and float(out.get('head_amt', 0) or 0) <= 1e-4:
        out['head'] = False
    return out


def has_ops(per):
    return bool(per) and bool(per.get('pins') or per.get('push') or per.get('erase'))


def fix_mask(h, w, dabs):
    """고정 칠하기: 칠한 곳 1, 가장자리는 부드럽게"""
    if not dabs:
        return None
    m = np.zeros((h, w), np.uint8)
    for x, y, r in dabs:
        cv2.circle(m, (int(round(x * w)), int(round(y * w))), max(1, int(round(r * w))), 255, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), max(1.0, w / 600))


def _moved_pins(pins):
    return [p for p in (pins or []) if abs(p[0] - p[2]) + abs(p[1] - p[3]) > 1e-5]


def pin_map(h, w, pins, step=8):
    """핀 → 역매핑(mx, my). 강체 MLS(moving least squares): 핀 사이가 고무판처럼 이어서 휘어요 (빈자리·접힘 없음).
    그림 테두리는 고정 핀으로 붙잡아서, 핀 하나만 끌어도 그림 전체가 미끄러지지 않게."""
    if not _moved_pins(pins):
        return None
    P, Q = [], []
    for sx, sy, dx, dy in pins:
        P.append(complex(dx * w, dy * w)); Q.append(complex(sx * w, sy * w))
    for fx_ in (0, 0.25, 0.5, 0.75, 1):
        for fy_ in (0, 1):
            P.append(complex(fx_ * (w - 1), fy_ * (h - 1))); Q.append(P[-1])
            P.append(complex(fy_ * (w - 1), fx_ * (h - 1))); Q.append(P[-1])
    P = np.array(P, np.complex128); Q = np.array(Q, np.complex128)
    gy, gx = np.mgrid[0:h + step:step, 0:w + step:step].astype(np.float64)
    V = (gx + 1j * gy).ravel()
    d2 = np.abs(V[:, None] - P[None, :]) ** 2
    W = 1.0 / (d2 ** 1.5 + 1.0)                 # 가까운 핀일수록 훨씬 세게 → 끈 핀 둘레만 휨
    sw = W.sum(1)
    ps = (W * P[None, :]).sum(1) / sw
    qs = (W * Q[None, :]).sum(1) / sw
    ph = P[None, :] - ps[:, None]
    qh = Q[None, :] - qs[:, None]
    A = (W * np.conj(ph) * qh).sum(1)
    A = A / np.maximum(np.abs(A), 1e-9)          # 강체(회전+이동만): 늘어나거나 찌그러지지 않게
    F = qs + (V - ps) * A
    gh, gw = gx.shape
    mx = cv2.resize(F.real.reshape(gh, gw).astype(np.float32), (gw * step, gh * step), interpolation=cv2.INTER_LINEAR)[:h, :w]
    my = cv2.resize(F.imag.reshape(gh, gw).astype(np.float32), (gw * step, gh * step), interpolation=cv2.INTER_LINEAR)[:h, :w]
    return np.ascontiguousarray(mx), np.ascontiguousarray(my)


def geometry_map(h, w, per):
    """핀 → 밀기 붓 순서로 합친 역매핑 하나 (한 번만 합성하니 빠르고 덜 뭉개짐)"""
    import head
    pm = pin_map(h, w, per.get('pins'))
    push = per.get('push') or []
    if not push:
        return pm
    bx, by = head.brush_field(h, w, push)
    if pm is None:
        return bx, by
    mx = cv2.remap(pm[0], bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(pm[1], bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return mx, my


def erase(rgb, dabs):
    """광택 지우개: 칠한 곳을 둘레 색으로 메우고 가장자리는 부드럽게 섞음"""
    if not dabs:
        return rgb
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for x, y, r in dabs:
        cv2.circle(m, (int(round(x * w)), int(round(y * w))), max(1, int(round(r * w))), 255, -1, cv2.LINE_AA)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return rgb
    pad = 12 + int(max(r for _, _, r in dabs) * w)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    sub = (np.clip(rgb[y0:y1, x0:x1], 0, 1) * 255 + 0.5).astype(np.uint8)
    mk = (m[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    fill = cv2.inpaint(sub, cv2.dilate(mk, np.ones((3, 3), np.uint8)), 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
    fill = cv2.GaussianBlur(fill, (0, 0), 1.2)           # 메운 자리 결 정리
    a = cv2.GaussianBlur(m[y0:y1, x0:x1].astype(np.float32) / 255, (0, 0), 1.5)[..., None]
    out = rgb.copy()
    out[y0:y1, x0:x1] = rgb[y0:y1, x0:x1] * (1 - a) + fill * a
    return out


def apply(rgb, per, alpha=None, L=None):
    """rgb float 0..1. alpha 가 있고 per['char'] 가 켜져 있으면 캐릭터만 움직임.
    L(얼굴 점)이 있으면 인물에 붙어 잡힌 문틀·벽은 자동으로 안 움직이게, 고정 칠한 곳도 안 움직이게."""
    if not has_ops(per):
        return rgb
    import head
    h, w = rgb.shape[:2]
    g = geometry_map(h, w, per)
    out = rgb
    if g is not None:
        mx, my = g
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        hold = fix_mask(h, w, per.get('fix'))
        char = per.get('char', True) is not False and head.available()
        if char:
            if alpha is None or alpha.shape != (h, w):
                alpha = head.segment((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
            fh = 0.2 * min(h, w)
            if L is not None:
                try:
                    fh = float(np.linalg.norm(np.asarray(L)[152] - np.asarray(L)[10]))
                    gate = head._gate_from(alpha, head.person_only(alpha, L, fh), fh)
                    if gate is not None:
                        hold = (1 - gate) if hold is None else np.maximum(hold, 1 - gate)
                except Exception:
                    pass
        if hold is not None:
            mx = xx + (mx - xx) * (1 - hold); my = yy + (my - yy) * (1 - hold)
        if char:
            out = head._composite(rgb.astype(np.float32), alpha, mx.astype(np.float32), my.astype(np.float32), None, fh=0.2 * min(h, w))
        else:
            out = cv2.remap(rgb.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(erase(out, per.get('erase')), 0, 1)


# ------------------------------------------------------------------ 포토샵 픽셀 유동화 (Liquify + 고정 칠하기 + 광택 지우개 + 배경 보호)
def liquify_apply_rgb(rgb_u8, ops, char_only=False, fill_mode='lama', image_path=None, nai_model='nai-diffusion-4-5-full'):
    """포토샵 픽셀 유동화 연산(ops)을 원본 해상도에 정확히 적용.
    지원 op 타입:
      - push / pucker / bloat / restore: 픽셀 유동화 (JS 60fps 캔버스와 동일 수식)
      - fix: 고정 칠하기 (칠한 영역은 이후 변형에서 0으로 고정 — 배경·문틀·소품 보호)
      - erase: 광택 지우개 (변형 후 주변 색으로 깔끔하게 인페인트)
    char_only=True 이면 캐릭터 분리(anime_seg) 후 캐릭터 층만 변형하고,
    드러난 빈 배경만 로컬 LaMa 또는 NAI API(fill_mode='nai')로 채워 공간 왜곡을 방지."""
    h, w = rgb_u8.shape[:2]
    if not ops:
        return rgb_u8.copy()
    disp_x = np.zeros((h, w), np.float32)
    disp_y = np.zeros((h, w), np.float32)
    fix_map = np.zeros((h, w), np.float32)
    erase_dabs = []
    has_geo = False

    for op in ops:
        t = op.get('t', 'push')
        cx = float(op.get('x', 0.0)) * w
        cy = float(op.get('y', 0.0)) * w
        rad = max(2.0, float(op.get('r', 0.05)) * w)
        st = float(np.clip(float(op.get('s', 0.45)), 0.01, 1.0))

        if t == 'erase':
            erase_dabs.append((float(op.get('x', 0.0)), float(op.get('y', 0.0)), float(op.get('r', 0.02))))
            continue
        if t == 'clear_fix':
            fix_map.fill(0.0)
            continue

        x0 = max(0, int(np.floor(cx - rad)))
        x1 = min(w, int(np.ceil(cx + rad)) + 1)
        y0 = max(0, int(np.floor(cy - rad)))
        y1 = min(h, int(np.ceil(cy + rad)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        rx = (xx - cx) / rad
        ry = (yy - cy) / rad
        d2 = rx * rx + ry * ry
        inside = d2 < 1.0
        if not inside.any():
            continue

        fall = np.where(inside, (1.0 - d2) ** 2, 0.0).astype(np.float32)

        if t == 'fix':
            # 고정 마스크 칠하기 (칠한 곳 1.0)
            k_fix = np.where(inside, np.clip((1.0 - d2) * 2.2, 0.0, 1.0), 0.0).astype(np.float32)
            fix_map[y0:y1, x0:x1] = np.maximum(fix_map[y0:y1, x0:x1], k_fix)
            continue

        if t == 'restore':
            k = np.clip(fall * (0.28 + 0.55 * st), 0.0, 1.0)
            disp_x[y0:y1, x0:x1] *= (1.0 - k)
            disp_y[y0:y1, x0:x1] *= (1.0 - k)
            fix_map[y0:y1, x0:x1] *= (1.0 - k)
            continue

        # 고정 칠한 영역은 변형 강도 0으로 잠금
        allow = 1.0 - fix_map[y0:y1, x0:x1]
        fall_eff = fall * allow
        if not (fall_eff > 1e-5).any():
            continue

        if t == 'push':
            has_geo = True
            vx = float(op.get('dx', 0.0)) * w
            vy = float(op.get('dy', 0.0)) * w
            step_x = -vx * fall_eff * (0.35 + 0.65 * st)
            step_y = -vy * fall_eff * (0.35 + 0.65 * st)
            sx = np.clip(xx + step_x - x0, 0, x1 - x0 - 1)
            sy = np.clip(yy + step_y - y0, 0, y1 - y0 - 1)
            old_dx = cv2.remap(disp_x[y0:y1, x0:x1], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            old_dy = cv2.remap(disp_y[y0:y1, x0:x1], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            disp_x[y0:y1, x0:x1] = np.where(inside, old_dx + step_x, disp_x[y0:y1, x0:x1])
            disp_y[y0:y1, x0:x1] = np.where(inside, old_dy + step_y, disp_y[y0:y1, x0:x1])
        elif t in ('pucker', 'bloat'):
            has_geo = True
            sign = 1.0 if t == 'pucker' else -1.0
            amp = sign * rad * 0.14 * st * fall_eff
            step_x = rx * amp
            step_y = ry * amp
            sx = np.clip(xx + step_x - x0, 0, x1 - x0 - 1)
            sy = np.clip(yy + step_y - y0, 0, y1 - y0 - 1)
            old_dx = cv2.remap(disp_x[y0:y1, x0:x1], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            old_dy = cv2.remap(disp_y[y0:y1, x0:x1], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            disp_x[y0:y1, x0:x1] = np.where(inside, old_dx + step_x, disp_x[y0:y1, x0:x1])
            disp_y[y0:y1, x0:x1] = np.where(inside, old_dy + step_y, disp_y[y0:y1, x0:x1])

    has_alpha = (rgb_u8.ndim == 3 and rgb_u8.shape[2] == 4)
    rgb3 = rgb_u8[:, :, :3]
    out_rgb_f = rgb3.astype(np.float32) / 255.0

    if has_geo and (np.abs(disp_x).max() > 0.05 or np.abs(disp_y).max() > 0.05):
        # 최종적으로도 고정 영역은 변위 0 보장
        if fix_map.max() > 0.01:
            disp_x *= (1.0 - fix_map)
            disp_y *= (1.0 - fix_map)
        yy_all, xx_all = np.mgrid[0:h, 0:w].astype(np.float32)
        mx = np.clip(xx_all + disp_x, 0, w - 1)
        my = np.clip(yy_all + disp_y, 0, h - 1)

        import head
        if char_only and head.available():
            alpha = head.segment(rgb3)
            fill_fn = None
            if fill_mode == 'nai':
                import nai
                def _nai_fill(rf, hole_b):
                    return nai.inpaint_background(rf, hole_b, alpha=alpha, image_path=image_path, model_id=nai_model)
                fill_fn = _nai_fill
            out_rgb_f = head._composite(
                out_rgb_f,
                alpha,
                mx,
                my,
                None,
                fh=0.2 * min(h, w),
                tiled=(fill_mode != 'nai'),
                fill_fn=fill_fn,
            )
        else:
            remapped = cv2.remap(rgb3, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            out_rgb_f = remapped.astype(np.float32) / 255.0

    if erase_dabs:
        out_rgb_f = np.clip(erase(out_rgb_f, erase_dabs), 0.0, 1.0)

    out_rgb_u8 = (np.clip(out_rgb_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if has_alpha:
        if has_geo and not char_only:
            yy_all, xx_all = np.mgrid[0:h, 0:w].astype(np.float32)
            mx = np.clip(xx_all + disp_x, 0, w - 1)
            my = np.clip(yy_all + disp_y, 0, h - 1)
            a_ch = cv2.remap(rgb_u8[:, :, 3], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            a_ch = rgb_u8[:, :, 3]
        return np.dstack([out_rgb_u8, a_ch])
    return out_rgb_u8


def liquify_save_file(orig_path, ops, char_only=False, fill_mode='lama', nai_model='nai-diffusion-4-5-full', precomputed_arr=None):
    """원본 파일을 이전\\픽셀유동화 에 백업하고, 고해상도 픽셀 유동화(+광택 지우개+배경 보호) 결과를 메타데이터 보존하며 저장."""
    import os, shutil, time
    from PIL import Image, ImageOps, PngImagePlugin

    d, name = os.path.split(orig_path)
    bk_dir = os.path.join(d, '이전', '픽셀유동화')
    os.makedirs(bk_dir, exist_ok=True)
    stem, ext = os.path.splitext(name)
    ts = time.strftime('%Y%m%d_%H%M%S')
    bk_path = os.path.join(bk_dir, f'{stem}_{ts}{ext}')
    if not os.path.exists(bk_path):
        shutil.copy2(orig_path, bk_path)

    with Image.open(orig_path) as raw_im:
        orig_info = dict(raw_im.info or {})
        im = ImageOps.exif_transpose(raw_im)
        has_alpha = im.mode == 'RGBA'
        if precomputed_arr is None:
            arr = np.asarray(im.convert('RGBA' if has_alpha else 'RGB'))

    if precomputed_arr is not None:
        out_arr = precomputed_arr
    else:
        out_arr = liquify_apply_rgb(
            arr,
            ops,
            char_only=char_only,
            fill_mode=fill_mode,
            image_path=orig_path,
            nai_model=nai_model,
        )
    out_im = Image.fromarray(out_arr)

    tmp = orig_path + '.liq.tmp'
    low = ext.lower()
    if low == '.webp':
        kw = dict(quality=95, method=4)
        if orig_info.get('exif'):
            kw['exif'] = orig_info['exif']
        out_im.save(tmp, 'WEBP', **kw)
    elif low in ('.jpg', '.jpeg'):
        kw = dict(quality=95, subsampling=0)
        if orig_info.get('exif'):
            kw['exif'] = orig_info['exif']
        out_im.convert('RGB').save(tmp, 'JPEG', **kw)
    else:
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in orig_info.items():
            if isinstance(v, str) and k not in ('dpi', 'gamma', 'srgb'):
                try:
                    pnginfo.add_text(k, v)
                except Exception:
                    pass
        out_im.save(tmp, 'PNG', compress_level=4, pnginfo=pnginfo)
    os.replace(tmp, orig_path)
    return bk_path
