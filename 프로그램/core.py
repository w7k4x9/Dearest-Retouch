"""보정 엔진: 색감 보정(틴트/채도/톤) + 2배 AI 확대 + 대량 배치 처리.

UI 없이도 쓸 수 있어요:
    from core import Engine, PRESETS
    eng = Engine(); eng.process_file(path, PRESETS['블루 뉴트럴'], upscale=True)
"""
import os, re, math, time, json, shutil, threading, queue
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image, ImageFilter, PngImagePlugin

cv2.setNumThreads(2)

import contextlib
import gpu as _gpu
_nolock = contextlib.nullcontext()

_TRACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '작업기록.log')


def _trace(line):
    """지금 처리 중인 파일을 남겨둠. 프로그램이 갑자기 꺼지면 마지막 줄이 꺼진 장."""
    try:
        if line is None:
            with open(_TRACE, 'w', encoding='utf-8') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' 시작\n')
        else:
            with open(_TRACE, 'a', encoding='utf-8') as f:
                f.write(line + '\n')
    except Exception:
        pass
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'models', 'upscale_x4.onnx')
EXTS = ('.webp', '.png', '.jpg', '.jpeg')
SKIP_DIRS = {'이전', '_탈락', '_B컷', '_셀렉'}

# ------------------------------------------------------------------ 프리셋
# tint: 중간~밝은 톤에 얹는 색 (Lab 색상각, 세기)  /  shadow: 그림자에만 얹는 색
# sat: 전체 채도, strong: 튀는 색(채도 높은 부분) 남기는 정도, knee: 어디부터 '튀는 색'으로 볼지
# contrast / matte(블랙 띄우기) / hi_roll(하이라이트 눌러주기) / bright / mix(전체 보정 강도)
# grain(필름 입자) / bloom(밝은 곳 번짐, 붉은 기) / vignette(가장자리 어둡게): 0 이면 꺼짐. 기존 프리셋은 모두 0 이라 결과가 그대로예요.
# 빛·색 레이어 (피그마 레이어를 겹친 것과 같은 계산):
# wash(색 덧칠, 소프트 라이트) + wash_hue(덧칠 색, 300°=#9486FF) / soft(흐림 겹치기)
# glow(대각선 빛, '밝게' 그라디언트 100→0%) + glow_hue·glow_chroma(빛 색, 295°·12.4=#BBB9D0) + glow_dir(빛이 오는 쪽, 45°=왼쪽 위)
# 세기가 0 이면 꺼짐. 기존 프리셋은 모두 0 이라 결과가 그대로예요.
FILM0 = dict(grain=0.0, bloom=0.0, vignette=0.0, wash=0.0, wash_hue=300.0, soft=0.0,
             glow=0.0, glow_hue=295.0, glow_chroma=12.4, glow_dir=45.0)
BASE = dict(sat=0.90, strong=0.50, knee=12.0, contrast=0.97, matte=0.025, hi_roll=0.02, bright=0.0, mix=1.0, **FILM0)
PRESETS = {
    '블루 뉴트럴': dict(BASE, tint_hue=270.0, tint_amt=6.0,
                    shadow_hue=math.degrees(math.atan2(-5.0, -1.25)) % 360, shadow_amt=math.hypot(5.0, 1.25)),
    '옐로 뉴트럴': dict(BASE, tint_hue=95.0, tint_amt=5.0, shadow_hue=60.0, shadow_amt=1.5, hi_roll=0.025),
    '핑크 뉴트럴': dict(BASE, tint_hue=345.0, tint_amt=5.0, shadow_hue=310.0, shadow_amt=3.0),
    '그린 뉴트럴': dict(BASE, tint_hue=150.0, tint_amt=5.0, shadow_hue=175.0, shadow_amt=2.5),
    '보정 없음': dict(sat=1.0, strong=1.0, knee=12.0, contrast=1.0, matte=0.0, hi_roll=0.0, bright=0.0, mix=1.0,
                   tint_hue=270.0, tint_amt=0.0, shadow_hue=270.0, shadow_amt=0.0, **FILM0),
    # 그린 네온 필름: 형광등 같은 황록빛 중간톤, 청록 그림자, 눌린 검정, 네온은 살리고, 붉게 번지는 빛, 거친 입자
    '그린 네온 필름': dict(sat=0.88, strong=1.0, knee=10.0, contrast=1.12, matte=0.0, hi_roll=0.1, bright=-0.5, mix=1.0,
                      tint_hue=145.0, tint_amt=11.0, shadow_hue=195.0, shadow_amt=10.0, grain=0.55, bloom=0.5, vignette=0.6),
}
# ---- 라벤더 소프트: 소프트 라이트 #9486FF 20% / 흐림 겹치기 16% / 밝게 #BBB9D0 대각선 그라디언트(왼쪽 위 100→0%) 30% ----
LAV = dict(PRESETS['보정 없음'], wash=0.20, wash_hue=300.0, soft=0.16, glow=0.30)
PRESETS.update({
    '라벤더 소프트': dict(LAV),
    # ---- 라벤더 소프트에서 조금씩 바꾼 것들 ----
    # 맑은 블루: 흐림 없이 또렷하게, 보라를 덜어낸 맑은 파랑, 대각선 빛 밝게, 색은 살짝 생기 있게
    '맑은 블루': dict(LAV, wash=0.16, wash_hue=285.0, soft=0.0, glow=0.38, bright=0.06, contrast=1.04, sat=1.04),
    # 로즈 퍼플 비네팅: 장밋빛 퍼플 덧칠, 빨강·금색은 진하게, 대비 조금, 가장자리를 액자처럼 살짝 어둡게
    '로즈 퍼플 비네팅': dict(LAV, wash=0.26, wash_hue=318.0, glow=0.25, contrast=1.06, sat=1.03, vignette=0.25),
    # 흐린 라벤더: 라벤더 덧칠, 조금 더 흐릿하고 밝게, 채도는 빼고 입자 조금
    '흐린 라벤더': dict(LAV, wash=0.22, wash_hue=290.0, soft=0.22, glow=0.38, bright=0.04, sat=0.85, strong=0.7, grain=0.12),
    # 코발트 하이콘: 차가운 코발트·시안, 흐림은 덜고 대비를 올려 선명하게
    '코발트 하이콘': dict(LAV, wash=0.28, wash_hue=262.0, soft=0.06, glow=0.25, contrast=1.1, bright=-0.03,
                     tint_hue=240.0, tint_amt=3.0),
    # 저채도 블루그레이: 채도를 빼고 대비 조금, 검정은 살짝 띄워서 너무 까맣지 않게, 거친 입자와 어두운 가장자리
    '저채도 블루그레이': dict(LAV, wash=0.22, wash_hue=290.0, glow=0.22, sat=0.78, strong=0.7, contrast=1.06, bright=-0.06,
                   matte=0.02, grain=0.25, vignette=0.3),
    # 싱그러운 캠퍼스: 맑은 햇살 대각선 빛 + 투명한 하늘빛 그림자 + 얇은 공기감 흐림 + 생기 있는 채도
    '싱그러운 캠퍼스': dict(
        PRESETS['보정 없음'],
        sat=1.06, strong=0.85, contrast=1.03, matte=0.012, hi_roll=0.015, bright=0.05,
        tint_hue=190.0, tint_amt=2.2, shadow_hue=235.0, shadow_amt=2.4,
        wash=0.06, wash_hue=215.0, soft=0.05,
        glow=0.22, glow_hue=88.0, glow_chroma=10.5, glow_dir=45.0,
        bloom=0.08, vignette=0.0, grain=0.0, mix=1.0,
    ),
})
PARAM_KEYS = list(PRESETS['블루 뉴트럴'].keys())


def clean_params(p):
    base = PRESETS['블루 뉴트럴']
    return {k: float(p.get(k, base[k])) for k in PARAM_KEYS}


def is_identity(p):
    q = PRESETS['보정 없음']
    return all(abs(p[k] - q[k]) < 1e-6 for k in PARAM_KEYS if k not in ('tint_hue', 'shadow_hue', 'knee', 'wash_hue', 'glow_hue', 'glow_chroma', 'glow_dir'))


# ------------------------------------------------------------------ 색감 보정
def grade(rgb, p):
    """rgb float32 0..1 (H,W,3) -> 보정본. 블루 뉴트럴 프리셋은 기존 쿨 뉴트럴과 같은 결과."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # 채도: knee 아래(피부·무채색)는 sat 배, 위(튀는 색)는 strong 기울기로 눌러줌
    C = np.sqrt(a * a + b * b) + 1e-6
    knee, keep, slope = p['knee'], p['sat'], p['strong']
    Cn = np.where(C <= knee, C * keep, knee * keep + (C - knee) * slope * keep)
    s = Cn / C
    a2, b2 = a * s, b * s
    # 틴트 (중간~밝은 톤)
    w = np.clip(L / 60.0, 0, 1)
    th = math.radians(p['tint_hue'])
    a2 = a2 + p['tint_amt'] * math.cos(th) * w
    b2 = b2 + p['tint_amt'] * math.sin(th) * w
    # 톤
    Ln = L / 100.0
    Ln = 0.5 + (Ln - 0.5) * p['contrast']
    if abs(p['bright']) > 1e-6:
        Ln = np.clip(Ln, 0, 1) ** (2.0 ** (-p['bright']))
    Ln = p['matte'] + Ln * (1 - p['matte'] - p['hi_roll'])
    Ln = np.clip(Ln, 0, 1)
    # 그림자 틴트
    sh = (1 - Ln) ** 2
    ts = math.radians(p['shadow_hue'])
    a2 = a2 + p['shadow_amt'] * math.cos(ts) * sh
    b2 = b2 + p['shadow_amt'] * math.sin(ts) * sh
    out = cv2.cvtColor(np.dstack([Ln * 100, a2, b2]).astype(np.float32), cv2.COLOR_Lab2RGB)
    out = np.clip(out, 0, 1)
    if p.get('wash', 0) > 1e-6 or p.get('soft', 0) > 1e-6 or p.get('glow', 0) > 1e-6:
        out = _layers(out, p.get('wash', 0.0), p.get('wash_hue', 300.0), p.get('soft', 0.0), p.get('glow', 0.0),
                      p.get('glow_hue', 295.0), p.get('glow_chroma', 12.4), p.get('glow_dir', 45.0))
    if p.get('bloom', 0) > 1e-6 or p.get('vignette', 0) > 1e-6 or p.get('grain', 0) > 1e-6:
        out = _film(out, p.get('grain', 0.0), p.get('bloom', 0.0), p.get('vignette', 0.0))
    if abs(p['mix'] - 1.0) > 1e-6:
        out = np.clip(rgb + (out - rgb) * p['mix'], 0, 1)
    return out


def _hex(h):
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)], np.float32)


WASH_RGB = _hex('#9486FF')      # 색 덧칠 기본색
GLOW_RGB = _hex('#BBB9D0')      # 대각선 빛 기본색
_wl = cv2.cvtColor(WASH_RGB[None, None], cv2.COLOR_RGB2Lab)[0, 0]
WASH_L, WASH_C = float(_wl[0]), float(math.hypot(_wl[1], _wl[2]))
WASH_HUE = math.degrees(math.atan2(_wl[2], _wl[1])) % 360


def wash_color(hue):
    """#9486FF 와 같은 밝기·채도로 색상각만 돌린 색 (hue 가 기본값이면 정확히 #9486FF)"""
    if abs(hue - WASH_HUE) < 0.5:     # 300° = #9486FF
        return WASH_RGB
    t = math.radians(hue)
    lab = np.array([[[WASH_L, WASH_C * math.cos(t), WASH_C * math.sin(t)]]], np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[0, 0], 0, 1)


def glow_color(hue, chroma):
    """대각선 빛 색: #BBB9D0 과 같은 밝기에 색상각·진하기만 바꾼 색 (기본값이면 정확히 #BBB9D0)"""
    if abs(hue - 295.0) < 0.5 and abs(chroma - 12.4) < 0.05:
        return GLOW_RGB
    t = math.radians(hue)
    lab = np.array([[[75.87, chroma * math.cos(t), chroma * math.sin(t)]]], np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[0, 0], 0, 1)


def _layers(rgb, wash, hue, soft, glow, ghue=295.0, gchroma=12.4, gdir=45.0):
    """빛·색 레이어: ① 흐림 겹치기(soft) ② 색 덧칠·소프트 라이트(wash) ③ 밝게 대각선 그라디언트(glow).
    크기는 그림 너비 1216px 기준이라 미리보기와 저장이 같은 느낌이에요."""
    h, w = rgb.shape[:2]
    out = rgb
    if soft > 1e-6:
        # 흐릿함 4 ≈ 1216px 너비에서 반경 4px. 흐린 그림을 soft 만큼 위에 겹침
        sig = max(0.6, 2.0 * w / 1216.0)
        out = out + (cv2.GaussianBlur(out, (0, 0), sig) - out) * soft
    if wash > 1e-6:
        c = wash_color(hue)[None, None, :]
        b = out
        d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(np.clip(b, 0, 1)))
        sl = np.where(c <= 0.5, b - (1 - 2 * c) * b * (1 - b), b + (2 * c - 1) * (d - b))
        out = b + (sl - b) * wash
    if glow > 1e-6:
        yy, xx = np.ogrid[0:h, 0:w]
        u = xx.astype(np.float32) / max(w - 1, 1) - 0.5
        v = yy.astype(np.float32) / max(h - 1, 1) - 0.5
        t = math.radians(gdir)          # 빛이 오는 쪽: 0°=왼쪽, 45°=왼쪽 위, 90°=위, 180°=오른쪽
        dx, dy = math.cos(t), math.sin(t)
        span = 0.5 * (abs(dx) + abs(dy)) + 1e-6
        a = np.clip(0.5 - (u * dx + v * dy) / (2 * span), 0, 1)   # 빛 쪽 100% → 반대쪽 0%
        lit = np.maximum(out, glow_color(ghue, gchroma)[None, None, :])
        out = out + (lit - out) * (a * glow)[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


def _film(rgb, grain, bloom, vignette):
    """필름 느낌. 크기는 그림 너비에 비례해서 미리보기(작은 그림)와 저장(큰 그림)이 같은 느낌으로 보여요."""
    h, w = rgb.shape[:2]
    out = rgb
    if bloom > 1e-6:
        # 밝은 곳(네온·전등)만 골라 크게 번지게, 필름 할레이션처럼 붉은 주황빛으로 (스크린 합성이라 하얗게 날아가지 않음)
        Y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        hi = np.clip((Y - 0.8) / 0.2, 0, 1) ** 2
        src = rgb * hi[..., None]
        sw = max(2.0, 0.012 * w)
        g = cv2.GaussianBlur(src, (0, 0), sw) * 0.6 + cv2.GaussianBlur(src, (0, 0), sw * 3.5) * 0.4
        g = g * np.array([1.0, 0.62, 0.42], np.float32) * (1.6 * bloom)
        out = 1 - (1 - out) * (1 - np.clip(g, 0, 1))
    if vignette > 1e-6:
        yy, xx = np.ogrid[0:h, 0:w]
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        v = 1 - vignette * 0.55 * np.clip((r2 - 0.25) / 1.75, 0, 1) ** 1.2
        out = out * v[..., None].astype(np.float32)
    if grain > 1e-6:
        # 늘 같은 입자(그림마다 같은 씨앗) → 미리보기와 저장이 똑같아요. 입자 크기는 1600px 너비 기준 약 1.3px
        s = max(1.0, 1.3 * w / 1600.0)
        gh, gw = max(2, int(h / s)), max(2, int(w / s))
        n = np.random.default_rng(7).standard_normal((gh, gw)).astype(np.float32)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        Y = out @ np.array([0.299, 0.587, 0.114], np.float32)
        amp = grain * 0.075 * (0.35 + 1.3 * Y * (1 - Y))      # 중간톤에 가장 많이, 아주 검은/흰 곳은 적게
        out = out + (n * amp)[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


def grade_pil(im, p):
    alpha = im.getchannel('A') if im.mode == 'RGBA' else None
    rgb = np.asarray(im.convert('RGB'), np.float32) / 255.0
    out = Image.fromarray((grade(rgb, p) * 255 + 0.5).astype(np.uint8))
    if alpha is not None:
        out.putalpha(alpha)
    return out


# ------------------------------------------------------------------ 2배 확대
class Upscaler:
    """Real-ESRGAN animevideov3 (ONNX). GPU 는 DirectML(윈도우 어떤 그래픽카드든) → CUDA → CPU 순으로 시도."""
    GRAIN_SIGMA = 1.2

    def __init__(self, prefer_gpu=True):
        import onnxruntime as ort
        avail = ort.get_available_providers()
        order = (_gpu.gpu_providers() if prefer_gpu else []) + ['CPUExecutionProvider']
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess, self.device = None, 'CPU'
        for prov in order:
            if prov not in avail:
                continue
            try:
                if prov == 'DmlExecutionProvider':
                    so.enable_mem_pattern = False
                    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self.sess = ort.InferenceSession(MODEL, so, providers=[prov])
                self.device = {'DmlExecutionProvider': 'GPU (DirectML)', 'CUDAExecutionProvider': 'GPU (CUDA)'}.get(prov, 'CPU')
                break
            except Exception:
                continue
        if self.sess is None:
            self.sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
        self.tile = 640 if self.device != 'CPU' else 384
        self.lock = threading.Lock()

    def _sr4(self, rgb_u8):
        """(H,W,3) uint8 -> (4H,4W,3) uint8. 모든 타일을 같은 크기로 잘라서 GPU 재컴파일을 막음."""
        P, S = 16, 4
        h, w = rgb_u8.shape[:2]
        nx, ny = math.ceil(w / self.tile), math.ceil(h / self.tile)
        tw, th = math.ceil(w / nx), math.ceil(h / ny)
        x = rgb_u8.astype(np.float32) / 255.0
        x = np.pad(x, ((P, P + ny * th - h), (P, P + nx * tw - w), (0, 0)), mode='reflect')
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = np.empty((3, ny * th * S, nx * tw * S), np.float32)
        for j in range(ny):
            for i in range(nx):
                t = x[:, :, j * th:j * th + th + 2 * P, i * tw:i * tw + tw + 2 * P]
                with self.lock:
                    if _gpu.uses_gpu(self.sess):
                        _gpu.mark()
                    with (_gpu.LOCK if _gpu.uses_gpu(self.sess) else _nolock):
                        o = self.sess.run(None, {'x': np.ascontiguousarray(t)})[0][0]
                out[:, j * th * S:(j + 1) * th * S, i * tw * S:(i + 1) * tw * S] = o[:, P * S:(P + th) * S, P * S:(P + tw) * S]
        out = out[:, :h * S, :w * S]
        return (np.clip(out, 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)

    def ai_part(self, im):
        """GPU/CPU 무거운 부분: 4배 추론 결과(uint8)."""
        return self._sr4(np.asarray(im.convert('RGB')))

    def finish(self, im, ai4):
        """가벼운 부분: 4배→2배 축소 + 원본 그레인(질감) 재주입 + 알파."""
        w, h = im.size
        rgb = im.convert('RGB')
        ai = Image.fromarray(ai4).resize((w * 2, h * 2), Image.LANCZOS)
        lz = rgb.resize((w * 2, h * 2), Image.LANCZOS)
        f = lambda z: np.asarray(z, np.float32)
        g = ImageFilter.GaussianBlur(self.GRAIN_SIGMA)
        out = f(ai.filter(g)) + (f(lz) - f(lz.filter(g)))
        res = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
        if im.mode == 'RGBA':
            res.putalpha(im.getchannel('A').resize((w * 2, h * 2), Image.LANCZOS))
        return res


# ------------------------------------------------------------------ 파일 입출력
def open_image(path):
    im = Image.open(path)
    im.load()
    meta = {k: im.info[k] for k in ('exif', 'icc_profile') if k in im.info}
    if path.lower().endswith('.png'):
        meta['png_text'] = {k: v for k, v in getattr(im, 'text', {}).items()}
    if im.mode not in ('RGB', 'RGBA'):
        im = im.convert('RGBA' if 'A' in im.getbands() or 'transparency' in im.info else 'RGB')
    return im, meta


def save_image(im, dst, meta, fast=True):
    ext = os.path.splitext(dst)[1].lower()
    if ext == '.webp':
        kw = dict(lossless=True, quality=25 if fast else 80, method=1 if fast else 4, exact=True)
        for k in ('exif', 'icc_profile'):
            if k in meta: kw[k] = meta[k]
        im.save(dst, 'WEBP', **kw)
    elif ext == '.png':
        info = PngImagePlugin.PngInfo()
        for k, v in meta.get('png_text', {}).items():
            try: info.add_text(k, v)
            except Exception: pass
        kw = dict(pnginfo=info, compress_level=4 if fast else 6)
        if 'icc_profile' in meta: kw['icc_profile'] = meta['icc_profile']
        im.save(dst, 'PNG', **kw)
    else:
        kw = dict(quality=97, subsampling=0)
        for k in ('exif', 'icc_profile'):
            if k in meta: kw[k] = meta[k]
        im.convert('RGB').save(dst, 'JPEG', **kw)


def list_images(root, recursive=True):
    """폴더 안 이미지 목록 (이전 폴더, *_보정 폴더는 건너뜀)."""
    if os.path.isfile(root):
        return [root] if root.lower().endswith(EXTS) else []
    out = []
    for r, ds, fs in os.walk(root):
        ds[:] = sorted(d for d in ds if d not in SKIP_DIRS and not d.endswith('_보정') and not d.startswith('.'))
        out += [os.path.join(r, f) for f in sorted(fs) if f.lower().endswith(EXTS) and not f.startswith('.')]
        if not recursive:
            break
    return out


VER_RE = re.compile(r'^(\d+)\.(\d+)\.(\d+)$')


def next_version(roots, recursive=True):
    """선택한 폴더들의 '이전' 안에 있는 x.y.z 중 가장 높은 것 다음 버전. 없으면 1.0.0."""
    best = None
    seen = set()
    for root in roots:
        for f in list_images(root, recursive):
            d = os.path.join(os.path.dirname(f), '이전')
            if d in seen: continue
            seen.add(d)
            if os.path.isdir(d):
                for n in os.listdir(d):
                    m = VER_RE.match(n)
                    if m:
                        v = tuple(map(int, m.groups()))
                        best = v if best is None or v > best else best
    if best is None:
        return '1.0.0'
    return f'{best[0]}.{best[1] + 1}.0'


def out_path_for(src, root, mode, out_dir=None):
    if mode == 'inplace':
        return src
    if os.path.isfile(root):
        base_dir, rel = os.path.dirname(root), os.path.basename(root)
        target_root = out_dir or (base_dir.rstrip('\\/') + '_보정')
    else:
        rel = os.path.relpath(src, root)
        target_root = os.path.join(out_dir, os.path.basename(root.rstrip('\\/'))) if out_dir else root.rstrip('\\/') + '_보정'
    return os.path.join(target_root, rel)


def _same_file(a, b):
    try:
        sa, sb = os.stat(a), os.stat(b)
        return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)
    except OSError:
        return False


# ------------------------------------------------------------------ 코 광택
_NOSE_ERR = None


def nose_mod():
    import nose
    return nose


def nose_available():
    """mediapipe 가 설치돼 있어야 해요. 없으면 None 대신 이유 문자열."""
    global _NOSE_ERR
    try:
        import face
        if not os.path.exists(face.MODEL):
            _NOSE_ERR = '얼굴 인식 모델 파일이 없어요'
            return False
        import mediapipe  # noqa
        return True
    except Exception as e:
        _NOSE_ERR = f'얼굴 인식 부품이 없어요 ({e})'
        return False


# ------------------------------------------------------------------ 배치
class Engine:
    def __init__(self):
        self._up = None
        self._up_lock = threading.Lock()

    def reset_device(self):
        with self._up_lock:
            self._up = None

    def upscaler(self):
        with self._up_lock:
            if self._up is None:
                self._up = Upscaler()
            return self._up

    def process_image(self, im, p, upscale=True, skip_w=2000):
        up = None
        if upscale and not (skip_w and im.size[0] >= skip_w):
            u = self.upscaler()
            im = u.finish(im, u.ai_part(im))
            up = True
        if not is_identity(p):
            im = grade_pil(im, p)
        return im, up

    def run_batch(self, jobs, p, opts, on_progress, cancel):
        """jobs: [(src, root)].  opts: upscale, skip_w, mode('new'|'inplace'), out_dir, version, fast.
        on_progress(dict) 는 장마다 호출. cancel: threading.Event."""
        p = clean_params(p)
        upscale, skip_w = opts.get('upscale', True), opts.get('skip_w', 2000)
        mode, version = opts.get('mode', 'new'), opts.get('version', '1.0.0')
        fast = opts.get('fast', True)
        do_grade = not is_identity(p)
        do_nose_g = bool(opts.get('nose')) and nose_available()
        n_amt, n_sens = float(opts.get('nose_amt', 1.0)), float(opts.get('nose_sens', 1.0))
        do_head_g = bool(opts.get('head')) and float(opts.get('head_amt', 0)) > 0 and head_available()
        fsv = [float(opts.get(k, 0) or 0) for k in ('face_w', 'face_jaw', 'face_gap', 'face_eye', 'face_mid')]
        do_face_g = bool(opts.get('faceshape')) and any(abs(x_) > 0.001 for x_ in fsv)
        do_neck_g = bool(opts.get('neck')) and float(opts.get('neck_amt', 0)) > 0 and head_available()
        nk_amt = float(opts.get('neck_amt', 0.2))
        h_amt = float(opts.get('head_amt', 0.08))
        h_fill = opts.get('head_fill', True) is not False
        h_top = float(opts.get('head_top', 0.15))
        w_amt = float(opts.get('widen_amt', 0.08))
        w_split = bool(opts.get('widen_split', False))
        w_l_g = float(opts.get('widen_l', w_amt) or 0) if w_split else w_amt
        w_r_g = float(opts.get('widen_r', w_amt) or 0) if w_split else w_amt
        do_widen_g = bool(opts.get('widen')) and max(w_l_g, w_r_g) > 0 and head_available()
        bg_fill_mode = str(opts.get('bg_fill_mode') or 'lama')
        nai_model_bg = str(opts.get('nai_model') or 'nai-diffusion-4-5-full')
        do_bg = bool(opts.get('bg')) and head_available() and (float(opts.get('bg_blur', 0)) > 0 or float(opts.get('bg_desat', 0)) > 0)
        bg_blur, bg_desat = float(opts.get('bg_blur', 0.5)), float(opts.get('bg_desat', 0.25))
        colors = {k: v for k, v in (opts.get('colors') or {}).items() if v and (v.get('hair', {}).get('on') or v.get('eyes', {}).get('on')
                  or any(cc.get('on', True) for cc in v.get('clothes') or []))}
        do_color = bool(colors) and nose_available()
        pairs = opts.get('pairs')          # [(원본, 저장할 곳)] 을 직접 주면 그 장만 다시 처리 (결과 훑어보기에서 씀)
        if pairs:
            mode = 'new'
        total = len(pairs) if pairs else len(jobs)
        stats = dict(done=0, skipped=0, failed=0, total=total, errors=[], t0=time.time(), current='', nose_fixed=0, nose_noface=0, noface_files=[], head_done=0, widen_done=0, recolored=0, review=[], outputs=[])
        lock = threading.Lock()

        def report(name, kind, err=None):
            with lock:
                stats[kind] += 1
                if err: stats['errors'].append(f'{name}: {err}')
                stats['current'] = name
                n = stats['done'] + stats['skipped'] + stats['failed']
                el = time.time() - stats['t0']
                work = max(stats['done'], 1)
                stats['eta'] = el / work * (total - n) if stats['done'] else None
                on_progress(dict(stats, n=n, elapsed=el))

        skip_done = bool(opts.get('skip_done', False))

        def already_done(src, dst):
            if not skip_done:
                return False
            if mode == 'inplace':
                bk = os.path.join(os.path.dirname(src), '이전', version, os.path.basename(src))
                return os.path.exists(bk) and not _same_file(src, bk)
            return os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src)

        def finish(src, dst, im, meta, ai4):
            if cancel.is_set():
                return
            tmp = dst + '.보정중' + os.path.splitext(dst)[1]
            try:
                if ai4 is not None:
                    im = self.upscaler().finish(im, ai4)
                if do_grade:
                    im = grade_pil(im, p)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                save_image(im, tmp, meta, fast)
                if mode == 'inplace':
                    bkd = os.path.join(os.path.dirname(src), '이전', version)
                    os.makedirs(bkd, exist_ok=True)
                    bk = os.path.join(bkd, os.path.basename(src))
                    if not os.path.exists(bk):
                        shutil.copy2(src, bk + '.tmp')
                        os.replace(bk + '.tmp', bk)
                os.replace(tmp, dst)
                with lock:
                    stats['outputs'].append(dict(src=src, dst=dst, orig=(bk if mode == 'inplace' else src)))
                report(os.path.basename(src), 'done')
            except Exception as e:
                try:
                    if os.path.exists(tmp): os.remove(tmp)
                except Exception: pass
                report(os.path.basename(src), 'failed', str(e))

        ncpu = os.cpu_count() or 4
        post = ThreadPoolExecutor(max_workers=max(2, min(6, ncpu // 2)))
        load = ThreadPoolExecutor(max_workers=2)
        inflight = threading.Semaphore(4)       # 메모리 보호: 동시에 처리 중인 장 수 제한
        u = self.upscaler() if upscale else None

        per_image = opts.get('per_image') or {}

        def loader(src):
            im, meta = open_image(src)
            pi = per_image.get(src) or {}
            L = 'auto'
            prof = None
            al = None
            if do_color:
                import recolor
                who = recolor.character_of(src, list(colors))
                prof = colors.get(who) if who else None
            nm = os.path.join(os.path.basename(os.path.dirname(src)), os.path.basename(src))
            im0 = im
            if opts.get('erase') and head_available():
                # 인물 제거: 인물을 지우고 빈자리를 배경으로 채움 (다른 얼굴·몸 보정은 하지 않음, 색감은 그대로 적용)
                import head as _hd
                rgbE = np.asarray(im.convert('RGB'), np.float32) / 255.0
                outE = _hd.remove_person(rgbE, _hd.segment((rgbE * 255 + 0.5).astype(np.uint8)))
                if outE is None:
                    with lock: stats['review'].append(f'{nm} — 인물이 화면을 거의 다 덮어서 지울 수 없음 → 그대로 둠')
                    return im, meta
                res = Image.fromarray((outE * 255 + 0.5).astype(np.uint8))
                if im.mode == 'RGBA': res.putalpha(im.getchannel('A'))
                return res, meta
            off = bool(pi.get('off'))
            # 이 장만 ± (모든 장 값에 더하기/빼기)
            import touch as _tc
            eo = _tc.eff_fx(opts, pi)
            hA, hT, wA, nkA = float(eo.get('head_amt', h_amt)), float(eo.get('head_top', h_top)), float(eo.get('widen_amt', w_amt)), float(eo.get('neck_amt', nk_amt))
            wL = float(eo.get('widen_l', wA) or 0) if w_split else wA
            wR = float(eo.get('widen_r', wA) or 0) if w_split else wA
            fsvA = [float(eo.get(k, 0) or 0) for k in ('face_w', 'face_jaw', 'face_gap', 'face_eye', 'face_mid')]
            if eo is not opts:
                d_head = bool(eo.get('head')) and hA > 0 and head_available()
                d_neck = bool(eo.get('neck')) and nkA > 0 and head_available()
                d_widen = bool(eo.get('widen')) and max(wL, wR) > 0 and head_available()
                d_face = bool(eo.get('faceshape')) and any(abs(x_) > 0.001 for x_ in fsvA)
            else:
                d_head, d_neck, d_widen, d_face = do_head_g, do_neck_g, do_widen_g, do_face_g
            do_nose, do_head, do_face, do_neck = (False, False, False, False) if off else (do_nose_g, d_head, d_face, d_neck)
            do_widen = False if (off or pi.get('widen_off')) else d_widen
            if do_nose or do_head or do_widen or prof or do_face or do_neck:
                import face
                L = face.landmarks(im.convert('RGB'))
            # 얼굴을 엉뚱한 곳에서 찾았는지 검사 (캐릭터 밖이거나 크기가 말이 안 되면 얼굴·몸 보정을 건너뜀)
            if isinstance(L, np.ndarray) and (do_head or do_widen) and head_available():
                import head as _hd
                al = _hd.segment((np.asarray(im.convert('RGB')) ).astype(np.uint8))
                why = face_check(L, al, im.size)
                if why:
                    with lock: stats['review'].append(f'{nm} — {why} → 얼굴·몸 보정 건너뜀')
                    L = None
            e_fix = None
            if prof is not None and pi.get('eyes') and (prof.get('eyes') or {}).get('on'):
                # 이 장에서 직접 잡은 눈 (그림 너비 기준 0..1 → 픽셀)
                e_fix = [[float(v) * im.size[0] for v in e[:3]] for e in pi['eyes'] if e] or None
            h_pts = [(float(p[0]) * im.size[0], float(p[1]) * im.size[0], int(p[2])) for p in (pi.get('hair_pts') or []) if p and len(p) >= 3] or None
            if prof is not None:
                import recolor, ai as _ai
                ctx = None
                rgb0 = np.asarray(im.convert('RGB'), np.float32) / 255.0
                if _ai.available():
                    try:
                        ctx = _ai.Ctx(rgb0)       # 애니 눈 찾기 + SAM (1.9.9)
                    except Exception:
                        ctx = None             # 실패하면 예전 방식(색 기준)
                if L is not None or ctx is not None or e_fix:
                    need_alpha = ((prof.get('hair') or {}).get('on') or any(cc.get('on', True) for cc in prof.get('clothes') or [])) and head_available()
                    if al is None and need_alpha:
                        import head as _hd
                        al = _hd.segment((rgb0 * 255 + 0.5).astype(np.uint8))
                    pr_ = prof
                    if (prof.get('hair') or {}).get('on') and al is None and ctx is None:
                        pr_ = dict(prof, hair=dict(prof['hair'], on=False))
                    rgb1, ms = recolor.apply_profile(rgb0, L, pr_, al, eyes_fix=e_fix, ai_ctx=ctx, hair_pts=h_pts)
                    if ms:
                        res = Image.fromarray((np.clip(rgb1, 0, 1) * 255 + 0.5).astype(np.uint8))
                        if im.mode == 'RGBA': res.putalpha(im.getchannel('A'))
                        im = res
                        with lock: stats['recolored'] += 1
            # 깨끗한 배경판: 캐릭터를 통째로 지운 배경을 그림마다 한 번 만들어, 모든 변형이 그 위에 캐릭터만 옮겨 올림
            # (NAI API 빈 배경 메우기 모드일 때는 각 변형의 빈자리만 NAI infill 로 채우므로 LaMa 배경판은 생략)
            _plate_on = False
            use_nai_bg = (bg_fill_mode == 'nai')
            try:
                import touch as _tc
                if (not use_nai_bg) and isinstance(L, np.ndarray) and head_available() and (do_head or do_widen or do_neck or _tc.has_ops(pi)):
                    import head as _hd
                    rgbp = np.asarray(im0.convert('RGB'), np.float32) / 255.0
                    alp = al if al is not None else _hd.segment((rgbp * 255 + 0.5).astype(np.uint8))
                    _pl, _ph = _hd.make_plate(rgbp, alp)
                    _hd.set_plate(_pl, _ph)
                    _plate_on = _pl is not None
            except Exception as _ex:
                _trace(f'배경판 만들기 실패 {nm}: {_ex}')
            if do_nose:
                im, stt = nose_mod().apply_pil(im, n_amt, n_sens, L)
                with lock:
                    if stt == 'fixed': stats['nose_fixed'] += 1
                    elif stt == 'noface':
                        stats['nose_noface'] += 1; stats['noface_files'].append(os.path.join(os.path.basename(os.path.dirname(src)), os.path.basename(src)))
            if do_face and isinstance(L, np.ndarray):
                import faceshape
                rgbf = np.asarray(im.convert('RGB'), np.float32) / 255.0
                res = Image.fromarray((faceshape.apply(rgbf, L, *fsvA) * 255 + 0.5).astype(np.uint8))
                if im.mode == 'RGBA': res.putalpha(im.getchannel('A'))
                im = res
            if do_neck and isinstance(L, np.ndarray):
                import head
                im, _ = head.neck_pil(im, nkA, L, None)
                al = None
            if do_head:
                import head
                hc_fix = pi.get('head_c')
                fill_fn_h = None
                if use_nai_bg and (L is not None or hc_fix):
                    import nai as _nai_bg
                    _al_h = al if al is not None else head.segment(np.asarray(im.convert('RGB')))
                    fill_fn_h = lambda rf, hb: _nai_bg.inpaint_background(rf, hb, alpha=_al_h, image_path=src, model_id=nai_model_bg)
                im, stt = head.apply_pil(im, hA, L, al, fill=h_fill, top=hT, center_fix=hc_fix, fill_fn=fill_fn_h) if (L is not None or hc_fix) else (im, 'noface')
                al = None   # 머리 모양이 바뀌었으니 다시 오려야 함
                with lock:
                    if stt == 'done': stats['head_done'] += 1
                    elif not do_nose:
                        stats['nose_noface'] += 1; stats['noface_files'].append(os.path.join(os.path.basename(os.path.dirname(src)), os.path.basename(src)))
            if do_widen and (L is not None or pi.get('sh')):
                import head
                fill_fn_w = None
                if use_nai_bg:
                    import nai as _nai_bg
                    _al_w = al if al is not None else head.segment(np.asarray(im.convert('RGB')))
                    fill_fn_w = lambda rf, hb: _nai_bg.inpaint_background(rf, hb, alpha=_al_w, image_path=src, model_id=nai_model_bg)
                im, stt = head.widen_pil(im, wA, L, al, sh_fix=pi.get('sh'), amount_l=wL, amount_r=wR, fill_fn=fill_fn_w)
                al = None
                if stt == 'done' or stt.startswith('warn:'):
                    with lock: stats['widen_done'] += 1
                if stt.startswith('warn:'):
                    with lock: stats['review'].append(f'{nm} — 어깨: {stt[5:]}')
            import touch
            if touch.has_ops(pi):
                # 이 장 손보기(핀·밀기·광택 지우개)
                rgbt = np.asarray(im.convert('RGB'), np.float32) / 255.0
                res = Image.fromarray((touch.apply(rgbt, pi, al, L if isinstance(L, np.ndarray) else None) * 255 + 0.5).astype(np.uint8))
                if im.mode == 'RGBA': res.putalpha(im.getchannel('A'))
                im = res
            if _plate_on:
                import head as _hd
                _hd.set_plate(None)
            if do_bg:
                # 배경 흐림(인물 모드): 지금 그림에서 인물을 오려서 배경만 흐리게
                import head as _hd, depth
                rgbb = np.asarray(im.convert('RGB'), np.float32) / 255.0
                alb = _hd.segment((rgbb * 255 + 0.5).astype(np.uint8))
                res = Image.fromarray((depth.apply(rgbb, alb, bg_blur, bg_desat) * 255 + 0.5).astype(np.uint8))
                if im.mode == 'RGBA': res.putalpha(im.getchannel('A'))
                im = res
            # 너무 많이 바뀐 장은 확인 목록에 (색감 보정 전 기준)
            try:
                if im is not im0 and (do_head or do_widen or prof) and not do_bg:
                    a_ = np.asarray(im0.convert('RGB').resize((256, max(1, int(256 * im0.size[1] / im0.size[0])))), np.float32)
                    b_ = np.asarray(im.convert('RGB').resize((256, max(1, int(256 * im0.size[1] / im0.size[0])))), np.float32)
                    frac = float((np.abs(a_ - b_).max(-1) > 40).mean())
                    if frac > 0.45:
                        with lock: stats['review'].append(f'{nm} — 그림의 {frac * 100:.0f}%가 바뀜 (평소보다 많음)')
            except Exception:
                pass
            return im, meta

        pending = []
        todo = []
        _trace(None)
        if pairs:
            todo = [(a_, b_) for a_, b_ in pairs]
        for src, root in ([] if pairs else jobs):
            dst = out_path_for(src, root, mode, opts.get('out_dir'))
            if already_done(src, dst):
                report(os.path.basename(src), 'skipped')
            else:
                todo.append((src, dst))
        futs = [load.submit(loader, s) for s, _ in todo[:3]]
        for idx, (src, dst) in enumerate(todo):
            if cancel.is_set():
                break
            if idx + 3 < len(todo):
                futs.append(load.submit(loader, todo[idx + 3][0]))
            try:
                im, meta = futs[idx].result()
            except Exception as e:
                futs[idx] = None
                report(os.path.basename(src), 'failed', f'열기 실패: {e}')
                continue
            futs[idx] = None        # 다 쓴 장은 바로 놓아줌 (안 그러면 수백 장이 메모리에 쌓여 꺼짐)
            _trace(f'{idx + 1}/{len(todo)} {src}')
            ai4 = None
            try:
                if u is not None and not (skip_w and im.size[0] >= skip_w):
                    ai4 = u.ai_part(im)
            except Exception as e:
                report(os.path.basename(src), 'failed', f'확대 실패: {e}')
                continue
            inflight.acquire()
            fu = post.submit(finish, src, dst, im, meta, ai4)
            fu.add_done_callback(lambda _f: inflight.release())
            pending.append(fu)
            if len(pending) > 16:
                pending = [f for f in pending if not f.done()]
        for f in pending:
            f.result()
        pending.clear()
        post.shutdown(); load.shutdown(wait=False, cancel_futures=True)
        if stats['review'] and jobs:
            try:
                root0 = jobs[0][1] if os.path.isdir(jobs[0][1]) else os.path.dirname(jobs[0][1])
                rdir = root0 if mode == 'inplace' else os.path.dirname(out_path_for(jobs[0][0], jobs[0][1], mode, opts.get('out_dir')))
                with open(os.path.join(rdir, '확인할 이미지.txt'), 'w', encoding='utf-8') as f:
                    f.write('자동 보정 중 확인이 필요해 보이는 이미지예요.\n\n' + '\n'.join(stats['review']) + '\n')
                stats['review_file'] = os.path.join(rdir, '확인할 이미지.txt')
            except Exception:
                pass
        stats['cancelled'] = cancel.is_set()
        stats['elapsed'] = time.time() - stats['t0']
        return stats


# ------------------------------------------------------------------ 머리 줄이기
def face_check(L, alpha, size):
    """얼굴 랜드마크가 말이 되는지: 턱·이마·두 눈이 캐릭터(오린 영역) 안에 있고, 얼굴 크기가 그림에 비해 적당한지."""
    W, H = size
    chin, top = L[152], L[10]
    fh = float(np.linalg.norm(top - chin))
    if fh < 0.05 * H or fh > 1.3 * H:
        return f'얼굴 크기가 이상하게 잡힘 ({fh / H * 100:.0f}%)'
    if alpha is not None:
        pts = [chin, top, L[[33, 133]].mean(0), L[[263, 362]].mean(0)]
        inside = 0
        for q in pts:
            x, y = int(np.clip(q[0], 0, alpha.shape[1] - 1)), int(np.clip(q[1], 0, alpha.shape[0] - 1))
            inside += alpha[y, x] > 0.3
        if inside < 3:
            return '얼굴이 캐릭터 밖에서 잡힘'
    return None


def head_available():
    try:
        import head
        return head.available() and nose_available()
    except Exception:
        return False


# ------------------------------------------------------------------ 얼굴 중앙 자르기
def face_box(L):
    """얼굴 중심(cx, cy)과 얼굴 높이(이마~턱)"""
    oval = L[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
              148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]]
    cx = float((oval[:, 0].min() + oval[:, 0].max()) / 2)
    cy = float((oval[:, 1].min() + oval[:, 1].max()) / 2)
    fh = float(np.linalg.norm(L[10] - L[152]))
    return dict(cx=cx, cy=cy, fh=fh)


def auto_crop(W, H, face, FW, FH, mode='native', frac=0.5, vpos=0.5):
    """반환 dict(cx, cy, s): s = 프레임 픽셀 / 이미지 픽셀. JS 쪽 같은 식과 맞춰야 해요."""
    if face and mode == 'face':
        s = frac * FH / max(face['fh'], 1)
    else:
        s = 1.0
    s = max(s, FW / W, FH / H)
    if face:
        cx, cy = face['cx'], face['cy'] + (0.5 - vpos) * FH / s
    else:
        cx, cy = W / 2, H / 2
    return clamp_crop(W, H, FW, FH, dict(cx=cx, cy=cy, s=s))


def clamp_crop(W, H, FW, FH, c):
    s = max(c['s'], FW / W, FH / H)
    w, h = FW / s, FH / s
    cx = min(max(c['cx'], w / 2), W - w / 2)
    cy = min(max(c['cy'], h / 2), H - h / 2)
    return dict(cx=cx, cy=cy, s=s)


def do_crop(im, c, FW, FH):
    w, h = FW / c['s'], FH / c['s']
    box = (c['cx'] - w / 2, c['cy'] - h / 2, c['cx'] + w / 2, c['cy'] + h / 2)
    if abs(c['s'] - 1) < 1e-6:
        x0, y0 = int(round(box[0])), int(round(box[1]))
        return im.crop((x0, y0, x0 + FW, y0 + FH))
    return im.resize((FW, FH), Image.LANCZOS, box=box)


# ------------------------------------------------------------------ 이름 정리
NUM_TAIL = re.compile(r'(?:\s*[\(\[]\s*\d+\s*[\)\]])+$')


def clean_name(fname):
    stem, ext = os.path.splitext(fname)
    return NUM_TAIL.sub('', stem).rstrip() + ext


def rename_plan(files):
    """반환 [{path, old, new, status}] status: ok | same | conflict | exists"""
    plan = []
    by_target = {}
    for p in files:
        d, f = os.path.split(p)
        n = clean_name(f)
        item = dict(path=p, dir=d, old=f, new=n, status='same' if n == f else 'ok')
        plan.append(item)
        if n != f:
            by_target.setdefault(os.path.join(d, n).lower(), []).append(item)
    olds = {p.lower() for p in files}
    for tgt, items in by_target.items():
        if len(items) > 1:
            for it in items: it['status'] = 'conflict'
        elif os.path.exists(tgt) and tgt not in olds:
            items[0]['status'] = 'exists'
        elif tgt in olds:
            # 바꿀 이름의 파일이 이미 목록에 있음 (예: 원래 숫자 없는 파일이 같이 있음)
            items[0]['status'] = 'exists'
    return plan
