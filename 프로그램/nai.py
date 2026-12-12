"""NovelAI API 연동 찐빠보정 (마스크 인페인트 / 부분 i2i).
- 원본 PNG/WebP 메타데이터에서 NAI 프롬프트·UC·시드 자동 추출
- 칠한 마스크 주변만 자동으로 64배수(최대 1024px, Opus 무료 범위)로 잘라 인페인트 후
  원본 해상도에 부드럽게 합성 (전체 이미지 모드도 선택 가능)
- API 키는 프로그램\\nai_key.txt 에 로컬 보관 (깃허브 제외)"""
import base64
import gzip
import io
import json
import os
import random
import shutil
import time
import urllib.error
import urllib.request
import zipfile
import numpy as np
import cv2
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = os.path.join(HERE, 'nai_key.txt')

GEN_URL = 'https://image.novelai.net/ai/generate-image'
SUB_URL = 'https://image.novelai.net/user/subscription'

MODELS = [
    {'id': 'nai-diffusion-4-5-full', 'name': 'NAI V4.5 Full (추천)', 'v4': True, 'inpaint': 'nai-diffusion-4-5-full-inpainting'},
    {'id': 'nai-diffusion-4-5-curated', 'name': 'NAI V4.5 Curated', 'v4': True, 'inpaint': 'nai-diffusion-4-5-curated-inpainting'},
    {'id': 'nai-diffusion-4-full', 'name': 'NAI V4 Full', 'v4': True, 'inpaint': 'nai-diffusion-4-full-inpainting'},
    {'id': 'nai-diffusion-4-curated-preview', 'name': 'NAI V4 Curated', 'v4': True, 'inpaint': 'nai-diffusion-4-curated-inpainting'},
    {'id': 'nai-diffusion-3', 'name': 'NAI V3', 'v4': False, 'inpaint': 'nai-diffusion-3-inpainting'},
]
MODEL_MAP = {m['id']: m for m in MODELS}

DEFAULT_UC = (
    'lowres, {bad}, error, fewer, extra, missing, worst quality, jpeg artifacts, '
    'bad quality, watermark, unfinished, displeasing, chromatic aberration, signature, '
    'extra digits, artistic error, username, scan, [abstract], bad anatomy, bad hands'
)


def load_key():
    try:
        if os.path.exists(KEY_FILE):
            return open(KEY_FILE, encoding='utf-8').read().strip()
    except Exception:
        pass
    return ''


def save_key(key):
    key = (key or '').strip()
    if not key:
        try:
            if os.path.exists(KEY_FILE):
                os.remove(KEY_FILE)
        except Exception:
            pass
        return True
    with open(KEY_FILE, 'w', encoding='utf-8') as f:
        f.write(key)
    return True


def has_key():
    return bool(load_key())


def test_connection(key=None):
    """API 토큰 유효성 및 잔여 Anlas 확인."""
    tok = (key or load_key()).strip()
    if not tok:
        return dict(ok=False, error='API 토큰이 비어 있어요.')
    req = urllib.request.Request(
        SUB_URL,
        headers={
            'Authorization': f'Bearer {tok}',
            'User-Agent': 'Dearest-Retouch/2.0',
            'Accept': 'application/json',
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode('utf-8'))
        tier = int(data.get('tier', 0))
        tier_name = {0: 'Free', 1: 'Tablet', 2: 'Scroll', 3: 'Opus'}.get(tier, f'Tier {tier}')
        steps = data.get('trainingStepsLeft') or {}
        anlas = int(steps.get('fixedTrainingStepsLeft', 0)) + int(steps.get('purchasedTrainingSteps', 0))
        return dict(ok=True, tier=tier_name, anlas=anlas)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return dict(ok=False, error='토큰이 올바르지 않거나 만료됐어요 (401).')
        msg = ''
        try:
            msg = e.read().decode('utf-8', 'ignore')[:200]
        except Exception:
            pass
        return dict(ok=False, error=f'서버 오류 ({e.code})' + (f': {msg}' if msg else ''))
    except Exception as e:
        return dict(ok=False, error=f'연결 실패: {e}')


def _decode_exif_comment(val):
    """EXIF UserComment(0x9286) bytes/str 디코딩 (ASCII/UNICODE/UTF-8/UTF-16 대응)."""
    if isinstance(val, str):
        return val.lstrip('\x00').strip()
    if not isinstance(val, (bytes, bytearray)):
        return ''
    b = bytes(val)
    if b.startswith(b'ASCII\x00\x00\x00'):
        return b[8:].decode('utf-8', 'ignore').strip('\x00').strip()
    if b.startswith(b'UNICODE\x00'):
        payload = b[8:]
        for enc in ('utf-16-be', 'utf-16-le', 'utf-8'):
            try:
                s = payload.decode(enc)
                if '{' in s or ',' in s:
                    return s.strip('\x00').strip()
            except Exception:
                pass
        return payload.decode('utf-8', 'ignore').strip('\x00').strip()
    return b.decode('utf-8', 'ignore').strip('\x00').strip()


def _extract_stealth_meta(im):
    """NAI Stealth PNG/WebP (RGBA 알파 채널 LSB에 숨겨진 stealth_pngcomp/stealth_pnginfo) 추출."""
    if im.mode != 'RGBA':
        return None
    try:
        arr = np.asarray(im)
        bits = (arr[:, :, 3].T.reshape(-1) & 1)
        if bits.size < 160:
            return None
        hdr = np.packbits(bits[:120]).tobytes()
        if hdr == b'stealth_pngcomp':
            compressed = True
        elif hdr == b'stealth_pnginfo':
            compressed = False
        else:
            return None
        bit_len = int.from_bytes(np.packbits(bits[120:152]).tobytes(), 'big')
        if bit_len <= 0 or 152 + bit_len > bits.size or bit_len > 8 * 4 * 1024 * 1024:
            return None
        raw = np.packbits(bits[152:152 + bit_len]).tobytes()
        if compressed:
            raw = gzip.decompress(raw)
        return json.loads(raw.decode('utf-8', 'ignore'))
    except Exception:
        return None


def _parse_nai_dict(j, out):
    """NAI 메타데이터 JSON(단일 또는 {'Comment': '{...}', 'Description': ...} 래퍼)에서 필드 추출."""
    if not isinstance(j, dict):
        return
    # 래퍼 형태 (WebP EXIF UserComment / Stealth PNG Info)
    if 'Comment' in j or 'Description' in j:
        desc = j.get('Description')
        if isinstance(desc, str) and desc.strip() and not out['prompt']:
            out['prompt'] = desc.strip()
        src = j.get('Source') or j.get('Software') or ''
        if isinstance(src, str) and src and not out['model']:
            out['model'] = src.strip()
        cm = j.get('Comment')
        if isinstance(cm, str) and cm.strip():
            try:
                _parse_nai_dict(json.loads(cm), out)
            except Exception:
                pass
        elif isinstance(cm, dict):
            _parse_nai_dict(cm, out)
        return

    # 실제 NAI 파라미터 JSON (베이스 프롬프트와 캐릭터 프롬프트를 정확히 분리!)
    v4p = (j.get('v4_prompt') or {}).get('caption') or {}
    base_p = v4p.get('base_caption') or j.get('prompt') or ''
    if str(base_p).strip():
        out['prompt'] = str(base_p).strip()

    v4n = (j.get('v4_negative_prompt') or {}).get('caption') or {}
    base_uc = v4n.get('base_caption') or j.get('uc') or j.get('negative_prompt') or ''
    if str(base_uc).strip():
        out['uc'] = str(base_uc).strip()

    raw_cp = v4p.get('char_captions') or []
    raw_cn = v4n.get('char_captions') or []
    if raw_cp and not out['chars']:
        chars = []
        for idx, c in enumerate(raw_cp):
            if not isinstance(c, dict):
                continue
            cp_txt = str(c.get('char_caption', '')).strip()
            cu_txt = ''
            if idx < len(raw_cn) and isinstance(raw_cn[idx], dict):
                cu_txt = str(raw_cn[idx].get('char_caption', '')).strip()
            centers = c.get('centers') or []
            cx, cy = 0.5, 0.5
            if centers and isinstance(centers[0], dict):
                try:
                    cx = float(centers[0].get('x', 0.5))
                    cy = float(centers[0].get('y', 0.5))
                except Exception:
                    pass
            if cp_txt or cu_txt:
                chars.append(dict(prompt=cp_txt, uc=cu_txt, x=round(cx, 3), y=round(cy, 3)))
        out['chars'] = chars

    if j.get('seed') is not None and out['seed'] is None:
        try:
            out['seed'] = int(j['seed'])
        except Exception:
            pass
    if j.get('steps') is not None and out['steps'] is None:
        try:
            out['steps'] = int(j['steps'])
        except Exception:
            pass
    if j.get('scale') is not None and out['scale'] is None:
        try:
            out['scale'] = float(j['scale'])
        except Exception:
            pass
    if j.get('model_name') and not out['model']:
        out['model'] = str(j['model_name']).strip()


def extract_meta(path):
    """NAI 원본 PNG/WebP/JPG 및 Stealth PNG Info에서 베이스/캐릭터 프롬프트·UC·시드·스텝·CFG 자동 추출."""
    out = dict(prompt='', uc='', chars=[], seed=None, steps=None, scale=None, model=None)
    try:
        with Image.open(path) as im:
            info = im.info or {}

            # 1) PNG 텍스트 청크 (Comment / Description / Source)
            desc = info.get('Description') or ''
            comment = info.get('Comment') or ''
            source = info.get('Source') or ''
            if isinstance(desc, bytes):
                desc = desc.decode('utf-8', 'ignore')
            if isinstance(comment, bytes):
                comment = comment.decode('utf-8', 'ignore')
            if isinstance(source, bytes):
                source = source.decode('utf-8', 'ignore')
            if source and not out['model']:
                out['model'] = source.strip()
            if desc and not out['prompt']:
                out['prompt'] = desc.strip('\x00').strip()
            if comment:
                try:
                    _parse_nai_dict(json.loads(comment), out)
                except Exception:
                    pass

            # 2) WebP / JPEG EXIF (Exif SubIFD UserComment 0x9286 + ImageDescription 0x010e)
            if not out['prompt'] or not out['uc']:
                try:
                    exif = im.getexif()
                except Exception:
                    exif = None
                if exif:
                    if not out['model'] and exif.get(0x0131):
                        out['model'] = str(exif.get(0x0131)).strip('\x00').strip()
                    # Exif SubIFD (0x8769) -> UserComment (0x9286)
                    candidates = []
                    try:
                        sub = exif.get_ifd(0x8769)
                        if sub and 0x9286 in sub:
                            candidates.append(_decode_exif_comment(sub[0x9286]))
                    except Exception:
                        pass
                    if 0x9286 in exif:
                        candidates.append(_decode_exif_comment(exif[0x9286]))
                    for txt in candidates:
                        if txt and '{' in txt:
                            try:
                                _parse_nai_dict(json.loads(txt[txt.index('{'):]), out)
                            except Exception:
                                pass
                    # Fallback: ImageDescription (0x010e)
                    if not out['prompt'] and 0x010e in exif:
                        img_desc = _decode_exif_comment(exif[0x010e])
                        if img_desc:
                            out['prompt'] = img_desc

            # 3) A1111 / WebUI parameters 텍스트 청크 폴백
            if not out['prompt'] and info.get('parameters'):
                p_txt = info['parameters']
                if isinstance(p_txt, bytes):
                    p_txt = p_txt.decode('utf-8', 'ignore')
                parts = str(p_txt).split('\nNegative prompt:', 1)
                out['prompt'] = parts[0].strip()
                if len(parts) > 1:
                    uc_rest = parts[1].split('\nSteps:', 1)
                    out['uc'] = uc_rest[0].strip()

            # 4) NAI Stealth PNG/WebP Info (알파 채널 LSB — EXIF/청크가 날아간 파일도 복구!)
            if not out['prompt'] or not out['uc']:
                st = _extract_stealth_meta(im)
                if st:
                    _parse_nai_dict(st, out)
    except Exception:
        pass
    return out


def _round64(v, lo=256, hi=1024):
    return max(lo, min(hi, int(round(v / 64.0)) * 64))


def _fit_opus_size(w, h, max_pixels=1048576):
    """64의 배수이면서 max_pixels(Opus 무료 상한 1024×1024) 이하로 비율 유지 리사이즈 크기 계산."""
    scale = min(1.0, (max_pixels / max(1, w * h)) ** 0.5)
    tw = max(256, int((w * scale) // 64) * 64)
    th = max(256, int((h * scale) // 64) * 64)
    while tw * th > max_pixels:
        if tw >= th and tw > 256:
            tw -= 64
        elif th > 256:
            th -= 64
        else:
            break
    return tw, th


def _b64_png(im):
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _build_mask_from_strokes(W, H, strokes):
    """strokes: [{x, y, r, erase?}] (좌표·반지름은 이미지 너비 W 기준 0..1 비율) -> uint8 (H, W) 0/255."""
    m = np.zeros((H, W), np.uint8)
    for st in (strokes or []):
        val = 0 if st.get('erase') else 255
        if 'pts' in st:
            pts = st['pts']
            r = max(2, int(round(float(st.get('r', 0.03)) * W)))
            for i, pt in enumerate(pts):
                px, py = int(round(float(pt[0]) * W)), int(round(float(pt[1]) * W))
                cv2.circle(m, (px, py), r, val, -1, cv2.LINE_AA)
                if i > 0:
                    p0 = pts[i - 1]
                    cv2.line(m, (int(round(float(p0[0]) * W)), int(round(float(p0[1]) * W))), (px, py), val, r * 2, cv2.LINE_AA)
        else:
            px, py = int(round(float(st.get('x', 0)) * W)), int(round(float(st.get('y', 0)) * W))
            r = max(2, int(round(float(st.get('r', 0.03)) * W)))
            cv2.circle(m, (px, py), r, val, -1, cv2.LINE_AA)
    return m


def _compute_crop_box(W, H, mask_u8, pad_mult=2.4):
    """마스크 주변 문맥을 넉넉히 포함한 크롭 박스 (x0, y0, x1, y1)."""
    ys, xs = np.nonzero(mask_u8 > 127)
    if len(xs) == 0:
        return 0, 0, W, H
    bx0, bx1 = int(xs.min()), int(xs.max())
    by0, by1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    cx, cy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
    side_w = max(512, int(round(bw * pad_mult)))
    side_h = max(512, int(round(bh * pad_mult)))
    # 정사각형에 가깝게 유지하되 원본 크기 이내로
    side = max(side_w, side_h)
    cw = min(W, side)
    ch = min(H, side)
    x0 = int(np.clip(round(cx - cw * 0.5), 0, max(0, W - cw)))
    y0 = int(np.clip(round(cy - ch * 0.5), 0, max(0, H - ch)))
    return x0, y0, min(W, x0 + cw), min(H, y0 + ch)


def _call_nai(payload, tok):
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        GEN_URL,
        data=body,
        method='POST',
        headers={
            'Authorization': f'Bearer {tok}',
            'Content-Type': 'application/json',
            'Accept': 'application/x-zip-compressed, application/octet-stream, */*',
            'User-Agent': 'Dearest-Retouch/2.0',
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        msg = ''
        try:
            msg = e.read().decode('utf-8', 'ignore')[:300]
        except Exception:
            pass
        if e.code == 401:
            raise RuntimeError('NAI API 토큰이 올바르지 않아요 (401).')
        if e.code == 402:
            raise RuntimeError('NAI Anlas가 부족하거나 구독이 필요해요 (402).')
        if e.code == 429:
            raise RuntimeError('NAI 요청이 너무 빨라요. 잠시 후 다시 시도해 주세요 (429).')
        raise RuntimeError(f'NAI 서버 오류 ({e.code}): {msg}')
    except Exception as e:
        raise RuntimeError(f'NAI 연결 실패: {e}')

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(('.png', '.webp', '.jpg'))]
        if not names:
            raise RuntimeError('NAI 응답에 이미지가 없어요.')
        return Image.open(io.BytesIO(zf.read(names[0]))).convert('RGB')


def run_fix(
    image_path,
    prompt,
    uc='',
    char_prompts=None,
    strokes=None,
    mask_pil=None,
    model_id='nai-diffusion-4-5-full',
    strength=0.65,
    scale=5.0,
    steps=28,
    seed=None,
    crop_mode=True,
    sampler='k_euler_ancestral',
    feather=14,
):
    """특정 부위 찐빠보정(인페인트) 또는 전체 i2i 실행.
    반환: dict(image=PIL RGB, seed=int, crop_box=(x0,y0,x1,y1), mode='infill'|'img2img', size=(w,h))"""
    tok = load_key()
    if not tok:
        raise RuntimeError('먼저 NAI API 토큰을 입력하고 저장해 주세요.')

    im0 = ImageOps.exif_transpose(Image.open(image_path)).convert('RGB')
    W, H = im0.size

    if mask_pil is not None:
        mask_u8 = np.asarray(mask_pil.convert('L').resize((W, H), Image.NEAREST))
    else:
        mask_u8 = _build_mask_from_strokes(W, H, strokes)

    has_mask = bool((mask_u8 > 127).any())
    action = 'infill' if has_mask else 'img2img'

    if has_mask and crop_mode:
        x0, y0, x1, y1 = _compute_crop_box(W, H, mask_u8)
    else:
        x0, y0, x1, y1 = 0, 0, W, H

    cw, ch = x1 - x0, y1 - y0
    tw, th = _fit_opus_size(cw, ch, max_pixels=1048576)
    crop_im = im0.crop((x0, y0, x1, y1)).resize((tw, th), Image.LANCZOS)

    m_info = MODEL_MAP.get(model_id) or MODELS[0]
    api_model = m_info['inpaint'] if action == 'infill' else m_info['id']
    is_v4 = bool(m_info['v4'])

    prompt_s = (prompt or '').strip()
    if not prompt_s:
        prompt_s = 'best quality, amazing quality, very aesthetic, clean lineart'
    uc_s = (uc or '').strip() or DEFAULT_UC
    seed_i = int(seed) if (seed is not None and str(seed).strip() != '' and int(seed) >= 0) else random.randint(1, 2**31 - 1)
    strength_f = float(np.clip(float(strength), 0.1, 1.0))
    steps_i = int(np.clip(int(steps), 10, 50))
    scale_f = float(np.clip(float(scale), 1.0, 12.0))

    params = dict(
        params_version=3 if is_v4 else 1,
        width=tw,
        height=th,
        scale=scale_f,
        sampler=sampler,
        steps=steps_i,
        n_samples=1,
        ucPreset=0,
        qualityToggle=True,
        seed=seed_i,
        extra_noise_seed=seed_i,
        image=_b64_png(crop_im),
        strength=strength_f,
        noise=0.0,
        add_original_image=True,
        negative_prompt=uc_s,
        cfg_rescale=0.0,
        noise_schedule='karras' if is_v4 else 'native',
        dynamic_thresholding=False,
        legacy=False,
        legacy_v3_extend=False,
    )

    if is_v4:
        char_pos_list = []
        char_neg_list = []
        has_custom_coords = False
        for cp in (char_prompts or []):
            if not isinstance(cp, dict):
                continue
            ptxt = str(cp.get('prompt') or '').strip()
            ntxt = str(cp.get('uc') or '').strip()
            if not ptxt and not ntxt:
                continue
            cx = float(cp.get('x', 0.5))
            cy = float(cp.get('y', 0.5))
            if abs(cx - 0.5) > 0.01 or abs(cy - 0.5) > 0.01:
                has_custom_coords = True
            # 크롭 모드일 때 원본 좌표를 크롭 박스 내부 좌표(0.05..0.95)로 재매핑
            if has_mask and crop_mode and cw > 0 and ch > 0:
                rx = float(np.clip((cx * W - x0) / cw, 0.05, 0.95))
                ry = float(np.clip((cy * H - y0) / ch, 0.05, 0.95))
            else:
                rx, ry = float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0))
            centers = [dict(x=round(rx, 3), y=round(ry, 3))]
            char_pos_list.append(dict(char_caption=ptxt, centers=centers))
            char_neg_list.append(dict(char_caption=ntxt, centers=centers))

        params['v4_prompt'] = dict(
            caption=dict(base_caption=prompt_s, char_captions=char_pos_list),
            use_coords=has_custom_coords and not (has_mask and crop_mode),
            use_order=True,
        )
        params['v4_negative_prompt'] = dict(
            caption=dict(base_caption=uc_s, char_captions=char_neg_list),
            legacy_uc=False,
        )
        params['deliberate_euler_ancestral_bug'] = False
        params['prefer_brownian'] = True
        params['skip_cfg_above_sigma'] = 19
    elif char_prompts:
        extra = [str(c.get('prompt') or '').strip() for c in char_prompts if isinstance(c, dict) and str(c.get('prompt') or '').strip()]
        if extra:
            prompt_s = prompt_s + ', ' + ', '.join(extra)

    if action == 'infill':
        crop_m = mask_u8[y0:y1, x0:x1]
        # 마스크는 살짝 팽창해 경계선이 깔끔히 이어지게
        k_dil = max(3, int(round(min(cw, ch) * 0.008)) | 1)
        crop_m_dil = cv2.dilate((crop_m > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)))
        m_pil = Image.fromarray(crop_m_dil).resize((tw, th), Image.NEAREST)
        params['mask'] = _b64_png(m_pil)
        params['inpaintImg2ImgStrength'] = strength_f

    payload = dict(
        input=prompt_s,
        model=api_model,
        action=action,
        parameters=params,
    )

    gen_im = _call_nai(payload, tok)
    gen_crop = gen_im.resize((cw, ch), Image.LANCZOS)

    # 결과 합성: 인페인트는 칠한 마스크(부드러운 페더링) 안쪽만 원본에 합쳐서 주변 훼손 0%!
    if action == 'infill':
        orig_arr = np.asarray(im0, np.float32)
        gen_arr = np.asarray(gen_crop, np.float32)
        crop_m = (mask_u8[y0:y1, x0:x1] > 127).astype(np.float32)
        fe = max(3, int(round(feather * max(cw, ch) / 800.0)))
        # 마스크 안쪽은 1.0 유지, 바깥 경계로 부드럽게 블렌딩
        k_d = max(3, (fe // 2) | 1)
        m_dil = cv2.dilate(crop_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_d, k_d)))
        alpha = cv2.GaussianBlur(m_dil, (0, 0), max(1.5, fe * 0.45))
        alpha = np.clip(np.maximum(crop_m, alpha), 0.0, 1.0)[..., None]
        out_arr = orig_arr.copy()
        out_arr[y0:y1, x0:x1] = orig_arr[y0:y1, x0:x1] * (1.0 - alpha) + gen_arr * alpha
        final_im = Image.fromarray(np.clip(out_arr + 0.5, 0, 255).astype(np.uint8))
    else:
        final_im = gen_crop

    return dict(
        image=final_im,
        seed=seed_i,
        crop_box=(x0, y0, x1, y1),
        mode=action,
        size=(tw, th),
        model=api_model,
    )


def save_fixed(orig_path, fixed_im):
    """원본을 같은 폴더 '이전\\찐빠보정'에 안전 보관 후 수정본 덮어쓰기."""
    d, name = os.path.split(orig_path)
    bk_dir = os.path.join(d, '이전', '찐빠보정')
    os.makedirs(bk_dir, exist_ok=True)
    stem, ext = os.path.splitext(name)
    ts = time.strftime('%Y%m%d_%H%M%S')
    bk_path = os.path.join(bk_dir, f'{stem}_{ts}{ext}')
    if not os.path.exists(bk_path):
        shutil.copy2(orig_path, bk_path)

    tmp = orig_path + '.naifix.tmp'
    low = ext.lower()
    if low == '.webp':
        fixed_im.save(tmp, 'WEBP', quality=95, method=4)
    elif low in ('.jpg', '.jpeg'):
        fixed_im.convert('RGB').save(tmp, 'JPEG', quality=95, subsampling=0)
    else:
        fixed_im.save(tmp, 'PNG', compress_level=4)
    os.replace(tmp, orig_path)
    return bk_path


_PERSON_TAG_WORDS = (
    '1boy', '1girl', '2boys', '2girls', 'multiple boys', 'multiple girls', 'solo', 'couple',
    'male focus', 'female focus', 'boy', 'girl', 'man', 'woman', 'person', 'character',
    'hair', 'bangs', 'ponytail', 'braid', 'ahoge', 'sidelocks', 'eyes', 'eye', 'pupils',
    'eyebrows', 'eyelashes', 'face', 'nose', 'mouth', 'lips', 'smile', 'frown', 'blush',
    'blushing', 'expression', 'looking at', 'looking away', 'looking back', 'gaze',
    'ear', 'ears', 'neck', 'collarbone', 'shoulder', 'shoulders', 'arm', 'arms', 'hand',
    'hands', 'finger', 'fingers', 'chest', 'torso', 'waist', 'hip', 'leg', 'legs', 'body',
    'portrait', 'upper body', 'cowboy shot', 'full body', 'close-up', 'from side', 'from behind',
    'shirt', 'suit', 'jacket', 'coat', 'dress', 'uniform', 'hoodie', 'sweater', 'vest',
    'tie', 'necktie', 'ribbon', 'collar', 'sleeve', 'sleeves', 'pants', 'skirt', 'gloves',
    'glasses', 'eyewear', 'earring', 'necklace', 'jewelry', 'hat', 'cap', 'headwear',
    'standing', 'sitting', 'leaning', 'holding', 'crossed arms', 'hands in pockets', 'pose',
    'sweat', 'tears', 'scar', 'mole', 'freckles', 'tattoo', 'skin', 'jaw', 'chin',
)


def _bg_prompt_from_meta(meta):
    """원본 NAI 메타데이터에서 인물 태그를 걷어내고 화풍·배경·조명 태그만 남김."""
    base = (meta or {}).get('prompt') or ''
    kept = []
    for raw_tok in base.split(','):
        tok = raw_tok.strip()
        if not tok:
            continue
        low = tok.lower().strip('{}[]() ')
        if any(w in low for w in _PERSON_TAG_WORDS):
            continue
        kept.append(tok)
    prefix = 'no humans, empty background, scenery, clean seamless background'
    if kept:
        return prefix + ', ' + ', '.join(kept[:35])
    return prefix + ', best quality, amazing quality, very aesthetic, detailed background'


def inpaint_background(
    rgb_f32,
    hole_bool,
    alpha=None,
    image_path=None,
    model_id='nai-diffusion-4-5-full',
    strength=0.92,
    scale=5.0,
    steps=28,
    feather=8,
):
    """캐릭터 변형 후 비어버린 배경 영역(hole_bool)만 NAI API 인페인팅으로 자연스럽게 복원.
    - 빈자리 안쪽의 기존 인물 색 잔상을 _pushpull 로 먼저 지운 뒤 NAI infill 호출 → 유령 머리카락/어깨 방지
    - 크롭 영역은 Opus 무료 한도(1024×1024) 이내로 자동 조정
    반환: rgb float32 (H, W, 3) 0..1"""
    tok = load_key()
    if not tok:
        raise RuntimeError('NAI 배경 메우기를 쓰려면 먼저 NAI API 토큰을 입력·저장해 주세요.')

    h, w = rgb_f32.shape[:2]
    hole = np.asarray(hole_bool, dtype=bool)
    if not hole.any():
        return rgb_f32

    import head
    unknown = ((alpha > 0.04) | hole) if (alpha is not None and alpha.shape == (h, w)) else hole
    # 빈자리에 남은 옛 인물 픽셀을 순수 배경색으로 밀어 초기화 (i2i 잔상으로 인물이 다시 그려지는 것 방지)
    prefill = head._pushpull(rgb_f32.astype(np.float32), hole, unknown)
    prefill_u8 = (np.clip(prefill, 0, 1) * 255 + 0.5).astype(np.uint8)
    im0 = Image.fromarray(prefill_u8)

    mask_u8 = hole.astype(np.uint8) * 255
    x0, y0, x1, y1 = _compute_crop_box(w, h, mask_u8, pad_mult=2.8)
    cw, ch = x1 - x0, y1 - y0
    tw, th = _fit_opus_size(cw, ch, max_pixels=1048576)
    crop_im = im0.crop((x0, y0, x1, y1)).resize((tw, th), Image.LANCZOS)

    m_info = MODEL_MAP.get(model_id) or MODELS[0]
    api_model = m_info['inpaint']
    is_v4 = bool(m_info['v4'])

    meta = extract_meta(image_path) if (image_path and os.path.isfile(image_path)) else {}
    prompt_s = _bg_prompt_from_meta(meta)
    uc_base = (meta.get('uc') or '').strip() or DEFAULT_UC
    uc_s = (
        '1boy, 1girl, 2boys, 2girls, person, human, character, hair, head, face, ear, neck, '
        'shoulder, arm, hand, clothes, silhouette, ghosting, shadow of person, blurry background, '
        + uc_base
    )
    seed_i = random.randint(1, 2**31 - 1)
    strength_f = float(np.clip(float(strength), 0.5, 1.0))
    steps_i = int(np.clip(int(steps), 15, 50))
    scale_f = float(np.clip(float(scale), 1.0, 10.0))

    crop_m = mask_u8[y0:y1, x0:x1]
    k_dil = max(3, int(round(min(cw, ch) * 0.01)) | 1)
    crop_m_dil = cv2.dilate((crop_m > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)))
    m_pil = Image.fromarray(crop_m_dil).resize((tw, th), Image.NEAREST)

    params = dict(
        params_version=3 if is_v4 else 1,
        width=tw,
        height=th,
        scale=scale_f,
        sampler='k_euler_ancestral',
        steps=steps_i,
        n_samples=1,
        ucPreset=0,
        qualityToggle=True,
        seed=seed_i,
        extra_noise_seed=seed_i,
        image=_b64_png(crop_im),
        mask=_b64_png(m_pil),
        strength=strength_f,
        inpaintImg2ImgStrength=strength_f,
        noise=0.0,
        add_original_image=True,
        negative_prompt=uc_s,
        cfg_rescale=0.0,
        noise_schedule='karras' if is_v4 else 'native',
        dynamic_thresholding=False,
        legacy=False,
        legacy_v3_extend=False,
    )
    if is_v4:
        params['v4_prompt'] = dict(
            caption=dict(base_caption=prompt_s, char_captions=[]),
            use_coords=False,
            use_order=True,
        )
        params['v4_negative_prompt'] = dict(
            caption=dict(base_caption=uc_s, char_captions=[]),
            legacy_uc=False,
        )
        params['deliberate_euler_ancestral_bug'] = False
        params['prefer_brownian'] = True
        params['skip_cfg_above_sigma'] = 19

    payload = dict(input=prompt_s, model=api_model, action='infill', parameters=params)
    gen_im = _call_nai(payload, tok)
    gen_crop = np.asarray(gen_im.resize((cw, ch), Image.LANCZOS), np.float32) / 255.0

    # 빈자리(+ 좁은 페더링 경계)만 NAI 결과로 치환 — 바깥 원본 배경은 100% 보존
    cm_f = (crop_m > 127).astype(np.float32)
    fe = max(2, int(round(feather * max(cw, ch) / 900.0)))
    k_d = max(3, (fe // 2) | 1)
    m_d = cv2.dilate(cm_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_d, k_d)))
    bl = cv2.GaussianBlur(m_d, (0, 0), max(1.2, fe * 0.4))
    bl = np.clip(np.maximum(cm_f, bl), 0.0, 1.0)[..., None]

    out = rgb_f32.astype(np.float32).copy()
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - bl) + gen_crop * bl
    return np.clip(out, 0.0, 1.0)
