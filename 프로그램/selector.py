"""내 안목 복사 — 2갈래 얼굴 품질 셀렉 엔진 (색감 무시, 얼굴 중심).

1) 애니/웹툰 전용 얼굴 탐지 (anime_face.onnx) + 눈 탐지 (anime_eye.onnx)
2) 색감 완전 차단: 얼굴 크롭을 명도(CIE L*) 정규화 흑백으로 변환
3) 3중 얼굴 판정:
   - 유저 안목 프로필 (7~12월 '업로드용' 수천 장 얼굴 DINOv2 임베딩 매니폴드 kNN)
   - 얼굴 작화 미학 모델 (anime_aesthetic.onnx, 선택적/정밀)
   - 눈 선명도·대칭·붕괴/기형 검사 + 얼굴 선화 선명도
   - 능동 학습: 유저가 '합격/탈락' 찍은 얼굴 임베딩을 실시간 반영 (Ridge 분류기)
4) 2갈래 셀렉:
   - 갈래 1 (group): 같은 장면 후보끼리 비교 (예: 김춘자_실외 밤 질투 (1)~(15))
   - 갈래 2 (set):   캐릭터 세트 전체에서 수준 이하(작붕·못생김·딴사람) 솎아내기
"""
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(HERE, 'models')
FACE_MODEL = os.path.join(MD, 'anime_face.onnx')
EYE_MODEL = os.path.join(MD, 'anime_eye.onnx')
DINO_MODEL = os.path.join(MD, 'dinov2_small.onnx')
AES_MODEL = os.path.join(MD, 'anime_aesthetic.onnx')
PROFILE_FILE = os.path.join(HERE, '안목_프로필.npz')
FEEDBACK_FILE = os.path.join(HERE, 'cull_feedback.json')
SCORE_CACHE_FILE = os.path.join(HERE, 'cull_cache.json')

_HF = 'https://huggingface.co'
MODEL_DOWNLOADS = [
    (FACE_MODEL, f'{_HF}/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_s/model.onnx', 44583229),
    (DINO_MODEL, f'{_HF}/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model.onnx', 88513997),
    (AES_MODEL, f'{_HF}/deepghs/anime_aesthetic/resolve/main/swinv2pv3_v0_448_ls0.2/model.onnx', 418260629),
]

_IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)

_lock = threading.Lock()
_profile_cache = None
_feedback_cache = None
_score_cache = None
_clf_cache = None  # (n_fb, w, b, blend)

# 8단계 성별 × 연령대 데포르메 풀 (남 4단계 / 여 4단계)
# 각 풀은 실제 작품 프롬프트 나이 기준 + 랜드마크 실측 비율로 매칭됩니다.
DEFORM_PRESETS = {
    'auto':    dict(label='자동 (캐릭터별·세트 기준)', gender=None,     age=None),
    'm_mid':   dict(label='남 · 중년 (30대 중후반~)',  gender='male',   age='mid',   mid=(0.420, 0.540), eye_h=(0.032, 0.058), eye_asp=(3.15, 5.00), mat=(60, 95)),
    'm_young': dict(label='남 · 청년 (20대~30대 초)',  gender='male',   age='young', mid=(0.385, 0.475), eye_h=(0.040, 0.062), eye_asp=(2.95, 4.60), mat=(48, 82)),
    'm_teen':  dict(label='남 · 청소년 (10대후~20대초)', gender='male', age='teen',  mid=(0.350, 0.435), eye_h=(0.048, 0.072), eye_asp=(2.60, 4.00), mat=(32, 66)),
    'm_boy':   dict(label='남 · 소년',                 gender='male',   age='boy',   mid=(0.315, 0.405), eye_h=(0.056, 0.088), eye_asp=(2.20, 3.45), mat=(15, 50)),
    'f_mid':   dict(label='여 · 중년 (30대 중후반~)',  gender='female', age='mid',   mid=(0.405, 0.495), eye_h=(0.046, 0.070), eye_asp=(2.60, 3.70), mat=(44, 74)),
    'f_young': dict(label='여 · 청년 (20대~30대 초)',  gender='female', age='young', mid=(0.380, 0.475), eye_h=(0.052, 0.080), eye_asp=(2.35, 3.45), mat=(32, 66)),
    'f_teen':  dict(label='여 · 청소년',               gender='female', age='teen',  mid=(0.345, 0.430), eye_h=(0.058, 0.090), eye_asp=(2.10, 3.20), mat=(20, 54)),
    'f_girl':  dict(label='여 · 소녀',                 gender='female', age='girl',  mid=(0.310, 0.400), eye_h=(0.065, 0.102), eye_asp=(1.85, 2.95), mat=(8, 42)),
}

# 로컬 캐릭터별 (성별×나이대) 매핑은 gitignore 대상인 char_buckets.json에서 로드 (깃허브 미공유)
CHAR_BUCKETS_FILE = os.path.join(HERE, 'char_buckets.json')


def _load_known_char_buckets():
    try:
        if os.path.exists(CHAR_BUCKETS_FILE):
            with open(CHAR_BUCKETS_FILE, encoding='utf-8') as f:
                d = json.load(f)
                if isinstance(d, dict):
                    return d
    except Exception:
        pass
    return {}


KNOWN_CHAR_BUCKETS = _load_known_char_buckets()

BUCKET_KEYS = ['m_mid', 'm_young', 'm_teen', 'm_boy', 'f_mid', 'f_young', 'f_teen', 'f_girl']


_DIR_TEXTS_CACHE = {}
_INFER_CACHE = {}


def _get_dir_texts(d):
    """폴더 내 250KB 미만 .txt/.md 파일 내용 캐시 (폴더 추가/삭제 시 반복 디스크 I/O 차단)."""
    if d in _DIR_TEXTS_CACHE:
        return _DIR_TEXTS_CACHE[d]
    texts = []
    try:
        for entry in os.listdir(d):
            if not entry.lower().endswith(('.txt', '.md')):
                continue
            fp = os.path.join(d, entry)
            if os.path.isfile(fp) and os.path.getsize(fp) < 250_000:
                with open(fp, encoding='utf-8', errors='ignore') as f:
                    texts.append(f.read())
    except Exception:
        pass
    if len(_DIR_TEXTS_CACHE) > 256:
        _DIR_TEXTS_CACHE.clear()
    _DIR_TEXTS_CACHE[d] = texts
    return texts


def infer_char_bucket(char_name, path=''):
    """캐릭터명·경로·인근 프롬프트 파일에서 (성별×나이대) 풀 자동 추론 (캐시 적용)."""
    if char_name in KNOWN_CHAR_BUCKETS:
        return KNOWN_CHAR_BUCKETS[char_name]
    dir_key = os.path.dirname(path) if path else ''
    ck = (char_name, dir_key)
    if ck in _INFER_CACHE:
        return _INFER_CACHE[ck]
    res = 'f_young' if '남성향' in (path or '') else 'auto'
    # 폴더 내 상위/인접 프롬프트(.txt/.md)에서 나이·성별 자동 탐색
    if dir_key and len(char_name) >= 2 and not re.fullmatch(r'[0-9a-f\-_]+', char_name, re.I):
        d = dir_key
        found = None
        for _ in range(4):
            if not d or not os.path.isdir(d):
                break
            for txt in _get_dir_texts(d):
                if char_name not in txt:
                    continue
                for line in txt.splitlines():
                    if char_name not in line:
                        continue
                    m_age = re.search(rf'{re.escape(char_name)}[^0-9\n]{{0,18}}(\d{{1,2}})\s*(?:세|살|歲)', line)
                    if m_age:
                        age = int(m_age.group(1))
                        is_f = ('남성향' in path) or bool(re.search(r'(?:여\b|여성|女|소녀|성녀|부인|어머니)', line))
                        if is_f:
                            found = 'f_mid' if age >= 34 else ('f_young' if age >= 22 else ('f_teen' if age >= 15 else 'f_girl'))
                        else:
                            found = 'm_mid' if age >= 33 else ('m_young' if age >= 22 else ('m_teen' if age >= 15 else 'm_boy'))
                        break
                if found:
                    break
            if found:
                res = found
                break
            d = os.path.dirname(d)
    if len(_INFER_CACHE) > 2048:
        _INFER_CACHE.clear()
    _INFER_CACHE[ck] = res
    return res


def available():
    return os.path.exists(FACE_MODEL) and os.path.exists(DINO_MODEL)


def aes_available():
    return os.path.exists(AES_MODEL)


def profile_available():
    return os.path.exists(PROFILE_FILE)


def status():
    prof_info = None
    if profile_available():
        try:
            p = _load_profile()
            prof_info = dict(
                count=int(p['embs'].shape[0]),
                built_at=str(p.get('built_at', '')),
                projects=int(p.get('projects', 0)),
                buckets=p.get('bucket_counts') or {},
            )
        except Exception:
            prof_info = None
    fb = load_feedback()
    n_good = sum(1 for v in fb.values() if v.get('label') == 'good')
    n_bad = sum(1 for v in fb.values() if v.get('label') == 'bad')
    return dict(
        ok=available(),
        aes_ok=aes_available(),
        profile_ok=prof_info is not None,
        profile=prof_info,
        feedback=dict(good=n_good, bad=n_bad),
        deform_presets=[dict(id=k, label=v['label']) for k, v in DEFORM_PRESETS.items()],
    )


def _run(path, feeds):
    import head
    return head._run(path, feeds)


def _nms(boxes, scores, thr=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= thr)[0] + 1]
    return keep


def _yolo_detect(model_path, rgb_u8, conf=0.35, iou=0.45):
    """YOLOv8 ONNX (640x640 letterbox) -> [(x0, y0, x1, y1, score), ...] 픽셀 좌표."""
    H, W = rgb_u8.shape[:2]
    s = 640
    r = min(s / W, s / H)
    nw, nh = max(1, int(round(W * r))), max(1, int(round(H * r)))
    pad_x, pad_y = (s - nw) // 2, (s - nh) // 2
    canvas = np.full((s, s, 3), 114, np.uint8)
    rz = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = rz
    x = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = _run(model_path, {'images': np.ascontiguousarray(x)})[0][0]  # (5, N)
    sc = out[4]
    sel = out[:, sc > conf].T
    if len(sel) == 0:
        return []
    b = np.empty((len(sel), 4), np.float32)
    b[:, 0] = sel[:, 0] - sel[:, 2] * 0.5
    b[:, 1] = sel[:, 1] - sel[:, 3] * 0.5
    b[:, 2] = sel[:, 0] + sel[:, 2] * 0.5
    b[:, 3] = sel[:, 1] + sel[:, 3] * 0.5
    keep = _nms(b, sel[:, 4], iou)
    res = []
    for i in keep:
        x0 = float(np.clip((b[i, 0] - pad_x) / r, 0, W))
        y0 = float(np.clip((b[i, 1] - pad_y) / r, 0, H))
        x1 = float(np.clip((b[i, 2] - pad_x) / r, 0, W))
        y1 = float(np.clip((b[i, 3] - pad_y) / r, 0, H))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            res.append((x0, y0, x1, y1, float(sel[i, 4])))
    return res


def detect_primary_face(rgb_u8, conf=0.35):
    """가장 주된 캐릭터 얼굴 1개 반환: (x0, y0, x1, y1, score) 또는 None."""
    if not os.path.exists(FACE_MODEL):
        return None
    faces = _yolo_detect(FACE_MODEL, rgb_u8, conf=conf, iou=0.45)
    if not faces:
        return None
    H, W = rgb_u8.shape[:2]
    # 크기와 신뢰도를 함께 고려해 메인 인물 얼굴 선택
    def rank_key(f):
        area = ((f[2] - f[0]) * (f[3] - f[1])) / max(1.0, W * H)
        return (area ** 0.5) * (f[4] ** 1.5)
    faces.sort(key=rank_key, reverse=True)
    return faces[0]


def crop_face_square(rgb_u8, box, expand=1.38):
    """얼굴 박스 중심을 기준으로 정사각형 얼굴 크롭 (이마·눈·코·입·턱선 포함).
    반환: (crop_rgb_u8, norm_box (x0,y0,x1,y1 in 0..1))"""
    H, W = rgb_u8.shape[:2]
    x0, y0, x1, y1 = box[:4]
    bw, bh = x1 - x0, y1 - y0
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5 - bh * 0.04
    side = max(bw, bh) * expand
    half = side * 0.5
    X0 = int(round(cx - half))
    Y0 = int(round(cy - half))
    X1 = int(round(cx + half))
    Y1 = int(round(cy + half))
    # 경계 밖은 반사 패딩으로 깔끔히 채워서 찌그러짐 방지
    pl, pt = max(0, -X0), max(0, -Y0)
    pr, pb = max(0, X1 - W), max(0, Y1 - H)
    sub = rgb_u8[max(0, Y0):min(H, Y1), max(0, X0):min(W, X1)]
    if pl or pt or pr or pb:
        sub = cv2.copyMakeBorder(sub, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)
    nb = (float(x0 / W), float(y0 / H), float(x1 / W), float(y1 / H))
    return sub, nb


def neutralize_face(face_rgb_u8, size=224):
    """색감 완전 제거!
    RGB -> CIE L*(명도) -> 2%~98% 퍼센타일 대비 정규화 -> 3채널 흑백.
    날것(형광/원색)과 보정본(파스텔/라벤더)이 완전히 같은 얼굴 텐서가 돼요."""
    rz = cv2.resize(face_rgb_u8, (size, size), interpolation=cv2.INTER_AREA if face_rgb_u8.shape[0] > size else cv2.INTER_CUBIC)
    lab = cv2.cvtColor(rz.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    L = lab[..., 0] / 100.0  # 0..1
    lo, hi = float(np.percentile(L, 2)), float(np.percentile(L, 98))
    if hi - lo > 0.08:
        Ln = np.clip((L - lo) / (hi - lo), 0.0, 1.0)
        Ln = 0.03 + Ln * 0.94
    else:
        Ln = np.clip(L, 0.0, 1.0)
    g = np.repeat(Ln[..., None], 3, axis=2).astype(np.float32)
    return g


def embed_face(face_rgb_u8):
    """DINOv2-small로 색감 제거된 얼굴의 384차원 구조·미형 임베딩 추출 (L2 정규화)."""
    g = neutralize_face(face_rgb_u8, size=224)
    x = ((g - _IMNET_MEAN) / _IMNET_STD).transpose(2, 0, 1)[None].astype(np.float32)
    toks = _run(DINO_MODEL, {'pixel_values': np.ascontiguousarray(x)})[0][0]  # (257, 384)
    cls = toks[0]
    # 16x16 패치 중 가운데 10x10 (눈·코·입·턱선 핵심부)
    patches = toks[1:].reshape(16, 16, 384)
    center = patches[3:13, 3:13, :].mean(axis=(0, 1))
    cls_n = cls / (np.linalg.norm(cls) + 1e-8)
    cen_n = center / (np.linalg.norm(center) + 1e-8)
    vec = 0.65 * cls_n + 0.35 * cen_n
    vec = vec / (np.linalg.norm(vec) + 1e-8)
    return vec.astype(np.float32)


def aesthetic_face_score(face_rgb_u8):
    """anime_aesthetic.onnx(SwinV2 448)로 색감 제거된 얼굴의 작화 완성도 점수 (0..6)."""
    if not aes_available():
        return None
    g = neutralize_face(face_rgb_u8, size=448)
    x = ((g - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
    probs = _run(AES_MODEL, {'input': np.ascontiguousarray(x)})[0][0]  # sum=1, [masterpiece..worst]
    # labels = [masterpiece(6), best(5), great(4), good(3), normal(2), low(1), worst(0)]
    weights = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0], np.float32)
    return float(np.dot(probs, weights))


def _eye_and_sharpness(face_rgb_u8):
    """얼굴 크롭 내부의 눈 품질(신뢰도·개수·대칭·눈 선명도)과 얼굴 선화 선명도 측정."""
    fH, fW = face_rgb_u8.shape[:2]
    gray = cv2.cvtColor(cv2.resize(face_rgb_u8, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # 얼굴 중앙부(눈·코·입·턱) 선화/디테일 선명도
    inner = gray[44:224, 44:212]
    gx = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    # 상위 12% 엣지 강도 (선화의 또렷함 — 깨끗한 피부 면적에 덜 흔들림)
    face_sharp = float(np.percentile(mag, 90))

    eyes = []
    if os.path.exists(EYE_MODEL):
        # 얼굴 크롭에서 직접 눈 탐지 → 해상도가 높아 미세 작붕도 잘 잡힘
        raw_eyes = _yolo_detect(EYE_MODEL, face_rgb_u8, conf=0.25, iou=0.35)
        # 얼굴 크롭의 실제 얼굴 안쪽(중앙 75%)에 있는 눈만 필터
        for ex0, ey0, ex1, ey1, sc in raw_eyes:
            ecx, ecy = (ex0 + ex1) * 0.5 / fW, (ey0 + ey1) * 0.5 / fH
            if 0.12 <= ecx <= 0.88 and 0.18 <= ecy <= 0.78:
                eyes.append((ex0, ey0, ex1, ey1, sc))
        eyes.sort(key=lambda e: -e[4])

    n_eyes = len(eyes)
    extra_eyes = sum(1 for e in eyes if e[4] >= 0.42) >= 3
    top2 = eyes[:2]
    eye_conf = float(np.mean([e[4] for e in top2])) if top2 else 0.0

    # 눈 대칭성 & 눈 내부 선명도
    eye_sym = 1.0
    eye_sharp = face_sharp
    if len(top2) == 2:
        a0 = (top2[0][2] - top2[0][0]) * (top2[0][3] - top2[0][1])
        a1 = (top2[1][2] - top2[1][0]) * (top2[1][3] - top2[1][1])
        h0 = top2[0][3] - top2[0][1]
        h1 = top2[1][3] - top2[1][1]
        area_ratio = min(a0, a1) / max(a0, a1, 1.0)
        h_ratio = min(h0, h1) / max(h0, h1, 1.0)
        # 반측면(3/4 각도)은 원근으로 한쪽 눈이 0.55배까지 작아질 수 있으므로 0.45 아래부터 감점
        eye_sym = float(np.clip(min(area_ratio / 0.50, h_ratio / 0.65), 0.0, 1.0))
    if top2:
        es = []
        for ex0, ey0, ex1, ey1, _ in top2:
            sub = face_rgb_u8[max(0, int(ey0)):min(fH, int(ey1)), max(0, int(ex0)):min(fW, int(ex1))]
            if sub.size >= 64:
                sg = cv2.cvtColor(cv2.resize(sub, (64, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                sx = cv2.Sobel(sg, cv2.CV_32F, 1, 0, ksize=3)
                sy = cv2.Sobel(sg, cv2.CV_32F, 0, 1, ksize=3)
                es.append(float(np.percentile(np.hypot(sx, sy), 90)))
        if es:
            eye_sharp = float(np.mean(es))

    return dict(
        n_eyes=n_eyes,
        extra_eyes=extra_eyes,
        eye_conf=eye_conf,
        eye_sym=eye_sym,
        eye_sharp=eye_sharp,
        face_sharp=face_sharp,
    )


def _deform_metrics(face_rgb_u8):
    """얼굴 크롭 내부에서 성별·연령대 데포르메 지표 추출 (MediaPipe 고속 실행, ~15ms).
    - eye_h_r: 눈 세로 높이 / 얼굴 높이 (작을수록 성숙·남캐, 클수록 동안·여캐)
    - eye_asp: 눈 가로/세로 비 (클수록 날카로운 남캐/30대, 작을수록 둥근 여캐/동안)
    - mid_r:   중안부(눈 중심~입술) / 얼굴 높이 (길수록 30대 성숙, 짧을수록 20대초/동안)
    - jaw_r:   턱각 폭 / 광대 폭 (클수록 각진 남캐 턱)
    - maturity: 종합 성숙도 지수 (0=어림/여캐 동안 ~ 100=성숙 30대 남캐)
    """
    try:
        import face as _face
        h, w = face_rgb_u8.shape[:2]
        # 클로즈업 얼굴도 MediaPipe가 턱·이마를 놓치지 않게 22% 여백 패딩 후 실행
        pad = max(8, int(round(max(h, w) * 0.22)))
        padded = cv2.copyMakeBorder(face_rgb_u8, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        rz = cv2.resize(padded, (384, 384), interpolation=cv2.INTER_AREA if max(padded.shape[:2]) > 384 else cv2.INTER_CUBIC)
        L = _face._run(rz)
        if L is None:
            L = _face._run(rz[:, ::-1])
            if L is not None:
                L[:, 0] = 1.0 - L[:, 0]
        if L is None:
            return None
        L = L * 384.0
        fh = float(np.linalg.norm(L[10] - L[152]))
        if fh < 24.0:
            return None
        up = (L[10] - L[152]) / fh
        rt = np.array([-up[1], up[0]], np.float32)
        le_c = L[[33, 133, 159, 145]].mean(0)
        re_c = L[[362, 263, 386, 374]].mean(0)
        eye_c = (le_c + re_c) * 0.5
        le_h = float(np.linalg.norm(L[159] - L[145]))
        re_h = float(np.linalg.norm(L[386] - L[374]))
        le_w = float(np.linalg.norm(L[33] - L[133]))
        re_w = float(np.linalg.norm(L[362] - L[263]))
        eye_h_r = ((le_h + re_h) * 0.5) / fh
        eye_asp = ((le_w / max(le_h, 1.0)) + (re_w / max(re_h, 1.0))) * 0.5
        mid_r = float((eye_c - L[13]) @ up) / fh
        cheek_w = float(abs((L[454] - L[234]) @ rt))
        jaw_w = float(abs((L[397] - L[172]) @ rt))
        jaw_r = jaw_w / max(cheek_w, 1.0)

        # 종합 성숙도 지수 (0..100): 중안부 길이(45%) + 눈 날카로움(30%) + 눈 작음(25%)
        s_mid = np.clip((mid_r - 0.34) / (0.48 - 0.34), 0.0, 1.0) * 100.0
        s_asp = np.clip((eye_asp - 2.30) / (4.10 - 2.30), 0.0, 1.0) * 100.0
        s_eh = np.clip((0.078 - eye_h_r) / (0.078 - 0.042), 0.0, 1.0) * 100.0
        maturity = float(0.45 * s_mid + 0.30 * s_asp + 0.25 * s_eh)
        return dict(
            eye_h_r=round(eye_h_r, 4),
            eye_asp=round(eye_asp, 2),
            mid_r=round(mid_r, 4),
            jaw_r=round(jaw_r, 3),
            maturity=round(maturity, 1),
        )
    except Exception:
        return None


# ------------------------------------------------------------------ 7~12월 업로드용 안목 프로필 학습
def find_upload_images(dearest_root=None, months=('2026_07', '2026_08', '2026_09', '2026_10', '2026_11', '2026_12')):
    """Dearest의 7~12월 '업로드용' 폴더 이미지 전부 수집."""
    if dearest_root is None:
        # ...\Dearest\공통\보정 작업실\프로그램 -> 3단계 위가 Dearest
        dearest_root = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    exts = ('.png', '.jpg', '.jpeg', '.webp')
    found = []
    projects = set()
    for m in months:
        mp = os.path.join(dearest_root, m)
        if not os.path.isdir(mp):
            continue
        for r, ds, fs in os.walk(mp):
            ds[:] = [d for d in ds if d not in ('이전', '__pycache__', '.venv')]
            low_parts = [p.lower() for p in os.path.relpath(r, mp).split(os.sep)]
            if not any('업로드용' in p for p in low_parts):
                continue
            for f in fs:
                if f.lower().endswith(exts):
                    fp = os.path.join(r, f)
                    found.append(fp)
                    projects.add(os.path.relpath(r, mp).split(os.sep)[0])
    return sorted(found), len(projects)


def build_taste_profile(dearest_root=None, progress=None, sample_aes=180):
    """7~12월 '이미지\\업로드용' 전체에서 색감 제거된 얼굴 임베딩 + 품질 기준 분포를 구축."""
    global _profile_cache, _clf_cache
    files, n_proj = find_upload_images(dearest_root)
    if not files:
        raise RuntimeError('7~12월 업로드용 이미지를 찾지 못했어요.')

    embs = []
    buckets = []
    genders = []
    eye_confs = []
    eye_sharps = []
    face_sharps = []
    face_confs = []
    kept_paths = []
    skipped = 0

    t0 = time.time()
    for idx, p in enumerate(files):
        try:
            ch = char_group_key(p)
            if ch in ('고양이',):
                skipped += 1
                continue
            im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
            if im.width > 1280:
                im = im.resize((1280, max(1, round(im.height * 1280 / im.width))), Image.LANCZOS)
            arr = np.asarray(im)
            face = detect_primary_face(arr, conf=0.45)
            if face is None:
                skipped += 1
                continue
            bw, bh = face[2] - face[0], face[3] - face[1]
            if min(bw, bh) < 40:
                skipped += 1
                continue
            crop, _ = crop_face_square(arr, face)
            emb = embed_face(crop)
            em = _eye_and_sharpness(crop)
            if em['n_eyes'] == 0 and face[4] < 0.72:
                skipped += 1
                continue
            bk = infer_char_bucket(ch, p)
            if bk not in BUCKET_KEYS:
                bk = 'f_young' if '남성향' in p else 'm_young'
            embs.append(emb)
            buckets.append(BUCKET_KEYS.index(bk))
            genders.append(1 if bk.startswith('f_') else 0)
            face_confs.append(face[4])
            eye_confs.append(em['eye_conf'])
            eye_sharps.append(em['eye_sharp'])
            face_sharps.append(em['face_sharp'])
            kept_paths.append(p)
        except Exception:
            skipped += 1
        if progress and ((idx + 1) % 25 == 0 or idx + 1 == len(files)):
            progress(idx + 1, len(files), len(embs), time.time() - t0)

    if len(embs) < 20:
        raise RuntimeError(f'학습할 인물 얼굴이 너무 적어요 ({len(embs)}장).')

    E = np.stack(embs, axis=0).astype(np.float32)  # (N, 384), L2 normalized
    B = np.array(buckets, np.int8)
    G = np.array(genders, np.int8)
    sim = E @ E.T
    np.fill_diagonal(sim, -1.0)
    k = min(15, E.shape[0] - 1)
    topk = np.partition(sim, -k, axis=1)[:, -k:]
    knn_means = topk.mean(axis=1)

    aes_vals = []
    if aes_available() and sample_aes > 0:
        step = max(1, len(kept_paths) // sample_aes)
        for p in kept_paths[::step][:sample_aes]:
            try:
                im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
                if im.width > 1280:
                    im = im.resize((1280, max(1, round(im.height * 1280 / im.width))), Image.LANCZOS)
                arr = np.asarray(im)
                face = detect_primary_face(arr, conf=0.45)
                if face is not None:
                    crop, _ = crop_face_square(arr, face)
                    sc = aesthetic_face_score(crop)
                    if sc is not None:
                        aes_vals.append(sc)
            except Exception:
                pass

    bucket_counts = {bk: int((B == i).sum()) for i, bk in enumerate(BUCKET_KEYS)}
    stats = dict(
        knn_p10=float(np.percentile(knn_means, 10)),
        knn_p50=float(np.percentile(knn_means, 50)),
        knn_p90=float(np.percentile(knn_means, 90)),
        knn_mean=float(knn_means.mean()),
        knn_std=float(knn_means.std() + 1e-6),
        eye_conf_p15=float(np.percentile(eye_confs, 15)),
        eye_conf_p50=float(np.percentile(eye_confs, 50)),
        eye_sharp_p15=float(np.percentile(eye_sharps, 15)),
        eye_sharp_p50=float(np.percentile(eye_sharps, 50)),
        face_sharp_p15=float(np.percentile(face_sharps, 15)),
        face_sharp_p50=float(np.percentile(face_sharps, 50)),
        aes_p10=float(np.percentile(aes_vals, 10)) if aes_vals else 1.28,
        aes_p50=float(np.percentile(aes_vals, 50)) if aes_vals else 1.73,
        aes_p90=float(np.percentile(aes_vals, 90)) if aes_vals else 3.78,
        total_scanned=len(files),
        kept=len(embs),
        skipped=skipped,
        buckets=bucket_counts,
    )

    tmp = PROFILE_FILE + '.tmp.npz'
    np.savez_compressed(
        tmp,
        embs=E.astype(np.float16),
        genders=G,
        buckets=B,
        stats=json.dumps(stats, ensure_ascii=False),
        built_at=time.strftime('%Y-%m-%d %H:%M'),
        projects=np.int32(n_proj),
    )
    os.replace(tmp, PROFILE_FILE)
    _profile_cache = None
    _clf_cache = None
    return stats


def _load_profile():
    global _profile_cache
    if _profile_cache is not None:
        return _profile_cache
    if not os.path.exists(PROFILE_FILE):
        return None
    with np.load(PROFILE_FILE, allow_pickle=False) as z:
        embs = z['embs'].astype(np.float32)
        genders = z['genders'].astype(np.int8) if 'genders' in z.files else None
        buckets = z['buckets'].astype(np.int8) if 'buckets' in z.files else None
        stats_s = str(z['stats'])
        built_at_s = str(z['built_at'])
        projects_i = int(z['projects'])
    bucket_embs = {}
    bucket_counts = {}
    if buckets is not None:
        for i, bk in enumerate(BUCKET_KEYS):
            sub = embs[buckets == i]
            bucket_counts[bk] = int(len(sub))
            if len(sub) > 0:
                bucket_embs[bk] = sub
    _profile_cache = dict(
        embs=embs,
        genders=genders,
        buckets=buckets,
        bucket_embs=bucket_embs,
        bucket_counts=bucket_counts,
        male_embs=embs[genders == 0] if (genders is not None and (genders == 0).sum() >= 20) else embs,
        female_embs=embs[genders == 1] if (genders is not None and (genders == 1).sum() >= 20) else embs,
        stats=json.loads(stats_s),
        built_at=built_at_s,
        projects=projects_i,
    )
    return _profile_cache


def enrich_profile_genders(dearest_root=None):
    """기존 안목_프로필.npz의 2,821장 임베딩에 남캐(0)/여캐(1) 성별 태그를 자동 부여 (약 15초)."""
    global _profile_cache
    prof = _load_profile()
    if prof is None:
        return False
    files, _ = find_upload_images(dearest_root)
    f_paths = [p for p in files if '남성향' in p]
    m_paths = [p for p in files if '남성향' not in p]
    if len(f_paths) < 20 or len(m_paths) < 20:
        return False

    def sample_embs(plist, n_max=100):
        step = max(1, len(plist) // n_max)
        out = []
        for p in plist[::step][:n_max]:
            try:
                im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
                if im.width > 1000:
                    im = im.resize((1000, max(1, round(im.height * 1000 / im.width))), Image.LANCZOS)
                arr = np.asarray(im)
                fb = detect_primary_face(arr, conf=0.45)
                if fb is not None:
                    crop, _ = crop_face_square(arr, fb)
                    out.append(embed_face(crop))
            except Exception:
                pass
        return np.stack(out, axis=0) if out else None

    X_f = sample_embs(f_paths, 100)
    X_m = sample_embs(m_paths, 120)
    if X_f is None or X_m is None:
        return False
    X = np.vstack([X_m, X_f])
    y = np.concatenate([-np.ones(len(X_m), np.float32), np.ones(len(X_f), np.float32)])
    Xb = np.hstack([X, np.ones((len(X), 1), np.float32)])
    reg = np.eye(Xb.shape[1], dtype=np.float32) * 2.0
    reg[-1, -1] = 1e-4
    coef = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    w, b = coef[:-1], float(coef[-1])

    E = prof['embs']
    pred = (E @ w + b) > 0.0
    genders = pred.astype(np.int8)  # 0=male, 1=female

    with np.load(PROFILE_FILE, allow_pickle=False) as z:
        z_embs = z['embs'].copy()
        z_stats = str(z['stats'])
        z_built = str(z['built_at'])
        z_proj = int(z['projects'])
    tmp = PROFILE_FILE + '.tmp.npz'
    np.savez_compressed(
        tmp,
        embs=z_embs,
        genders=genders,
        stats=z_stats,
        built_at=z_built,
        projects=np.int32(z_proj),
    )
    os.replace(tmp, PROFILE_FILE)
    _profile_cache = None
    return dict(male=int((genders == 0).sum()), female=int((genders == 1).sum()))


# ------------------------------------------------------------------ 능동 학습 (유저 피드백)
def load_feedback():
    global _feedback_cache
    if _feedback_cache is not None:
        return _feedback_cache
    try:
        if os.path.exists(FEEDBACK_FILE):
            _feedback_cache = json.load(open(FEEDBACK_FILE, encoding='utf-8'))
            return _feedback_cache
    except Exception:
        pass
    _feedback_cache = {}
    return _feedback_cache


def _save_feedback():
    fb = load_feedback()
    tmp = FEEDBACK_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(fb, f, ensure_ascii=False)
    os.replace(tmp, FEEDBACK_FILE)


def record_feedback(path, label, emb=None):
    """유저가 'good'(합격) / 'bad'(못생김·탈락) / None(취소) 표시할 때 호출 → 안목 실시간 업데이트."""
    global _clf_cache
    fb = load_feedback()
    if label not in ('good', 'bad'):
        fb.pop(path, None)
    else:
        if emb is None:
            sc = score_image(path, use_aes=False)
            emb = sc.get('_emb')
        if emb is not None:
            fb[path] = dict(label=label, emb=[round(float(v), 5) for v in emb], ts=int(time.time()))
    _clf_cache = None
    _save_feedback()
    return status()['feedback']


def _personal_classifier():
    """유저 피드백(합격/탈락) + 업로드용 양성 샘플로 초고속 Ridge 취향 분류기 학습."""
    global _clf_cache
    fb = load_feedback()
    n_fb = len(fb)
    if _clf_cache is not None and _clf_cache[0] == n_fb:
        return _clf_cache[1], _clf_cache[2], _clf_cache[3]

    bads = [np.asarray(v['emb'], np.float32) for v in fb.values() if v.get('label') == 'bad' and v.get('emb')]
    goods = [np.asarray(v['emb'], np.float32) for v in fb.values() if v.get('label') == 'good' and v.get('emb')]

    if len(bads) < 2:
        _clf_cache = (n_fb, None, 0.0, 0.0)
        return None, 0.0, 0.0

    prof = _load_profile()
    pos_list = list(goods)
    # 업로드용 얼굴을 기본 양성 앵커로 섞어 과적합 방지
    if prof is not None and len(prof['embs']) > 0:
        E = prof['embs']
        step = max(1, len(E) // max(40, len(bads) * 8))
        pos_list.extend(list(E[::step][:120]))

    if len(pos_list) < 2:
        _clf_cache = (n_fb, None, 0.0, 0.0)
        return None, 0.0, 0.0

    X_pos = np.stack(pos_list, axis=0)
    X_neg = np.stack(bads, axis=0)
    # 클래스 균형 가중치
    w_pos = np.full(len(X_pos), 0.5 / len(X_pos), np.float32)
    w_neg = np.full(len(X_neg), 0.5 / len(X_neg), np.float32)
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(len(X_pos), np.float32), -np.ones(len(X_neg), np.float32)])
    sw = np.concatenate([w_pos, w_neg]) * len(y)

    # Ridge Regression (닫힌 해, <3ms)
    Xb = np.hstack([X, np.ones((len(X), 1), np.float32)])
    Xw = Xb * sw[:, None]
    reg = np.eye(Xb.shape[1], dtype=np.float32) * 3.0
    reg[-1, -1] = 1e-4
    coef = np.linalg.solve(Xw.T @ Xb + reg, Xw.T @ y)
    w, b = coef[:-1], float(coef[-1])
    # 피드백이 쌓일수록 개인 분류기 비중이 자연스럽게 증가 (최대 0.40)
    blend = float(min(0.40, 0.12 + 0.025 * len(bads)))
    _clf_cache = (n_fb, w, b, blend)
    return w, b, blend


# ------------------------------------------------------------------ 단장 얼굴 점수 계산
def _load_score_cache():
    global _score_cache
    if _score_cache is not None:
        return _score_cache
    try:
        if os.path.exists(SCORE_CACHE_FILE):
            _score_cache = json.load(open(SCORE_CACHE_FILE, encoding='utf-8'))
            if len(_score_cache) > 4000:
                _score_cache = dict(list(_score_cache.items())[-2500:])
            return _score_cache
    except Exception:
        pass
    _score_cache = {}
    return _score_cache


def save_score_cache():
    if _score_cache is None:
        return
    try:
        # 임베딩은 캐시에서 제외하지 않고 float16 대신 반올림 4자리로 컴팩트 보관
        if len(_score_cache) > 3000:
            keys = list(_score_cache.keys())[-2500:]
            trimmed = {k: _score_cache[k] for k in keys}
            _score_cache.clear()
            _score_cache.update(trimmed)
        tmp = SCORE_CACHE_FILE + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(_score_cache, f, ensure_ascii=False)
        os.replace(tmp, SCORE_CACHE_FILE)
    except Exception:
        pass


def _file_sig(path):
    st = os.stat(path)
    return f'{path}|{st.st_mtime_ns}|{st.st_size}'


def _sigmoid_score(val, lo, hi):
    """lo -> ~20점, hi -> ~90점으로 부드럽게 매핑 (0..100)."""
    mid = (lo + hi) * 0.5
    span = max(hi - lo, 1e-5)
    z = (val - mid) / (span * 0.35)
    return float(100.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z)))))


def extract_features(path, use_aes=False):
    """파일의 얼굴 특징 + 데포르메 비율 추출 (파일 변경 없으면 디스크 캐시 재사용)."""
    cache = _load_score_cache()
    sig = _file_sig(path)
    ck = sig + ('|v2aes' if use_aes else '|v2fast')
    with _lock:
        hit = cache.get(ck)
        if hit is None and not use_aes:
            hit = cache.get(sig + '|v2aes')
    if hit is not None:
        return hit

    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    W0, H0 = im.size
    if W0 > 1280:
        im_s = im.resize((1280, max(1, round(H0 * 1280 / W0))), Image.LANCZOS)
    else:
        im_s = im
    arr = np.asarray(im_s)
    face = detect_primary_face(arr, conf=0.30)
    if face is None:
        feat = dict(
            has_face=False,
            size=[W0, H0],
            face_box=None,
            face_conf=0.0,
            eye=dict(n_eyes=0, extra_eyes=False, eye_conf=0.0, eye_sym=0.0, eye_sharp=0.0, face_sharp=0.0),
            deform=None,
            aes=None,
            emb=None,
        )
    else:
        crop, nb = crop_face_square(arr, face)
        emb = embed_face(crop)
        eye = _eye_and_sharpness(crop)
        deform = _deform_metrics(crop)
        aes = aesthetic_face_score(crop) if (use_aes and aes_available()) else None
        feat = dict(
            has_face=True,
            size=[W0, H0],
            face_box=[round(v, 4) for v in nb],
            face_conf=round(float(face[4]), 4),
            eye={k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in eye.items()},
            deform=deform,
            aes=round(float(aes), 4) if aes is not None else None,
            emb=[round(float(v), 4) for v in emb],
        )
    with _lock:
        cache[ck] = feat
    return feat


def _eval_deform_preset(deform, preset_id):
    """8단계 성별×연령대 데포르메 프리셋 대비 이탈 여부 평가. 반환 (penalty_pts, [reasons])."""
    pr = DEFORM_PRESETS.get(preset_id or 'auto')
    if not pr or pr.get('gender') is None or not deform:
        return 0.0, []
    pen = 0.0
    tags = []
    mid = deform['mid_r']
    eh = deform['eye_h_r']
    asp = deform['eye_asp']
    mat = deform['maturity']
    mid_lo, mid_hi = pr['mid']
    eh_lo, eh_hi = pr['eye_h']
    asp_lo, asp_hi = pr['eye_asp']
    mat_lo, mat_hi = pr['mat']
    gender, age = pr['gender'], pr['age']

    if gender == 'male':
        if age == 'mid':
            if mat < mat_lo - 4 or (mid < mid_lo - 0.015 and eh > eh_hi - 0.004):
                pen += min(18.0, (mat_lo - mat) * 0.65 + 4.0)
                tags.append('⚠ 어려 보임 (청년/20대초 데포르메)')
            elif mid < mid_lo - 0.02:
                pen += 8.0
                tags.append('⚠ 중안부 짧아짐 (어려 보임)')
            if eh > eh_hi + 0.005 and asp < asp_lo:
                pen += 10.0
                tags.append('⚠ 소년/여캐 눈매 이탈')
        elif age == 'young':
            if eh > eh_hi + 0.006 and asp < asp_lo - 0.15:
                pen += 10.0
                tags.append('⚠ 소년/여캐 데포르메 이탈')
            elif mat < mat_lo - 8:
                pen += 9.0
                tags.append('⚠ 너무 어림 (청소년/소년화)')
            elif mat > mat_hi + 10:
                pen += 6.0
                tags.append('⚠ 중년/노안 이탈')
        elif age == 'teen':
            if mat > mat_hi + 7 or (mid > mid_hi + 0.025 and eh < eh_lo):
                pen += min(14.0, (mat - mat_hi) * 0.6 + 4.0)
                tags.append('⚠ 성숙/중년 데포르메 이탈')
            elif mat < mat_lo - 10:
                pen += 7.0
                tags.append('⚠ 너무 어림 (유아/소년화)')
        elif age == 'boy':
            if mat > mat_hi + 6 or mid > mid_hi + 0.025:
                pen += min(16.0, (mat - mat_hi) * 0.65 + 4.0)
                tags.append('⚠ 청년/성숙 데포르메 이탈')
    else:
        # 여캐 4단계
        if asp > asp_hi + 0.30 and eh < eh_lo - 0.004:
            pen += 12.0
            tags.append('⚠ 남캐화/눈 너무 가늘어짐')
        if age == 'mid':
            if mat < mat_lo - 8:
                pen += 10.0
                tags.append('⚠ 어려 보임 (청소년/소녀화)')
        elif age == 'young':
            if mat < mat_lo - 10:
                pen += 8.0
                tags.append('⚠ 너무 어림 (소녀화)')
            elif mat > mat_hi + 10:
                pen += 7.0
                tags.append('⚠ 중년/노안 이탈')
        elif age in ('teen', 'girl'):
            if mat > mat_hi + 7:
                pen += min(15.0, (mat - mat_hi) * 0.6 + 4.0)
                tags.append('⚠ 성숙/노안 데포르메 이탈')

    return float(pen), tags


def score_image(path, use_aes=False, deform_preset='auto'):
    """단일 이미지의 얼굴 중심 품질 점수(0..100), 데포르메 지표, 사유 태그 계산."""
    feat = extract_features(path, use_aes=use_aes)
    fb = load_feedback().get(path)
    user_label = fb.get('label') if fb else None

    if not feat['has_face']:
        return dict(
            path=path,
            name=os.path.basename(path),
            has_face=False,
            face_box=None,
            score=12.0,
            taste=0.0,
            eye_score=0.0,
            sharp_score=0.0,
            aes_score=None,
            deform=None,
            deform_used=deform_preset,
            reasons=['⚠ 얼굴 미검출'],
            critical=True,
            user_label=user_label,
            _emb=None,
        )

    emb = np.asarray(feat['emb'], np.float32)
    eye = feat['eye']
    deform = feat.get('deform')
    prof = _load_profile()
    reasons = []
    critical = False

    # 1) 나이대×성별 맞춤 안목 일치도 (중년은 중년끼리, 청년은 청년끼리, 청소년은 청소년끼리!)
    pr_info = DEFORM_PRESETS.get(deform_preset or 'auto') or {}
    want_gender = pr_info.get('gender')
    if prof is not None:
        st = prof['stats']
        E_gen = prof['male_embs'] if want_gender == 'male' else (prof['female_embs'] if want_gender == 'female' else prof['embs'])
        E_bk = (prof.get('bucket_embs') or {}).get(deform_preset)
        if E_bk is not None and len(E_bk) >= 8:
            # 표본 수에 맞춘 적응형 k로 작은 풀(청소년·여중년 등) 불이익 방지
            sims_b = E_bk @ emb
            kb = min(15, max(3, len(sims_b) // 8))
            knn_b = float(np.partition(sims_b, -kb)[-kb:].mean())
            sims_g = E_gen @ emb
            kg = min(15, max(3, len(sims_g) // 8))
            knn_g = float(np.partition(sims_g, -kg)[-kg:].mean())
            w_b = min(0.85, 0.50 + 0.35 * min(1.0, len(E_bk) / 100.0))
            knn = w_b * knn_b + (1.0 - w_b) * knn_g
        else:
            sims = E_gen @ emb
            k = min(15, len(sims))
            knn = float(np.partition(sims, -k)[-k:].mean())
        taste = _sigmoid_score(knn, st['knn_p10'] - 0.06, st['knn_p90'] + 0.02)
    else:
        taste = 60.0

    # 2) 눈 품질·구조 점수
    eye_conf = float(eye['eye_conf'])
    eye_sym = float(eye['eye_sym'])
    n_eyes = int(eye['n_eyes'])
    extra_eyes = bool(eye['extra_eyes'])
    eye_sharp = float(eye['eye_sharp'])
    face_sharp = float(eye['face_sharp'])

    if prof is not None:
        st = prof['stats']
        ec_s = _sigmoid_score(eye_conf, st['eye_conf_p15'] - 0.12, min(0.92, st['eye_conf_p50'] + 0.08))
        es_s = _sigmoid_score(eye_sharp, st['eye_sharp_p15'] * 0.78, st['eye_sharp_p50'] * 1.15)
        fs_s = _sigmoid_score(face_sharp, st['face_sharp_p15'] * 0.78, st['face_sharp_p50'] * 1.15)
    else:
        ec_s = float(np.clip(eye_conf * 115.0, 0, 100))
        es_s = float(np.clip(eye_sharp * 180.0, 0, 100))
        fs_s = float(np.clip(face_sharp * 200.0, 0, 100))

    eye_score = 0.50 * ec_s + 0.30 * es_s + 0.20 * (eye_sym * 100.0)
    closed_eyes = False
    if n_eyes == 0:
        if feat['face_conf'] >= 0.68 and taste >= 48.0:
            # 눈을 감은 감정 컷(수면·황홀·고조·키스 등) — 작붕으로 오판하지 않도록 중립 처리
            closed_eyes = True
            eye_score = 0.5 * taste + 0.5 * fs_s
            reasons.append('감은 눈/측면')
        else:
            eye_score *= 0.28
            reasons.append('⚠ 눈 미검출/붕괴')
            critical = True
    elif extra_eyes:
        eye_score *= 0.35
        reasons.append('⚠ 눈 3개 이상 기형')
        critical = True
    else:
        if eye_conf < 0.45:
            reasons.append('⚠ 눈 흐림/불안정')
        if n_eyes == 2 and eye_sym < 0.58:
            reasons.append('⚠ 양눈 비대칭')

    if feat['face_conf'] < 0.55:
        reasons.append('⚠ 얼굴 형태 불안정')

    sharp_score = 0.55 * es_s + 0.45 * fs_s
    if sharp_score < 35:
        reasons.append('⚠ 얼굴 선 뭉개짐')

    # 3) 선택적 정밀 미학 점수 (색감 제거된 얼굴)
    aes_score = None
    if feat.get('aes') is not None:
        if prof is not None:
            st = prof['stats']
            aes_score = _sigmoid_score(feat['aes'], st.get('aes_p10', 1.1), st.get('aes_p90', 2.6))
        else:
            aes_score = float(np.clip(feat['aes'] / 3.5 * 100.0, 0, 100))

    # 종합 얼굴 점수
    if aes_score is not None:
        total = 0.46 * taste + 0.26 * eye_score + 0.14 * sharp_score + 0.14 * aes_score
    else:
        total = 0.54 * taste + 0.30 * eye_score + 0.16 * sharp_score

    # 4) 유저 능동 피드백 분류기 블렌딩
    w, b, blend = _personal_classifier()
    if w is not None and blend > 0:
        margin = float(np.dot(w, emb) + b)
        personal_s = float(100.0 / (1.0 + math.exp(-max(-8.0, min(8.0, margin * 2.5)))))
        total = total * (1.0 - blend) + personal_s * blend
        if personal_s < 32:
            reasons.append('⚠ 내 탈락 취향과 유사')
        elif personal_s > 78:
            reasons.append('★ 내 합격 취향 일치')

    # 5) 성별·연령대 데포르메 프리셋 검사
    d_pen, d_tags = _eval_deform_preset(deform, deform_preset)
    if d_pen > 0:
        total -= d_pen
        reasons.extend(d_tags)

    if feat['face_conf'] < 0.55:
        total *= 0.80
    if critical:
        total = min(total, 38.0)

    if not reasons:
        if taste >= 74 and eye_score >= 68:
            reasons.append('✓ 안목·눈매 우수')
        elif taste >= 65:
            reasons.append('✓ 안목 일치')
        elif taste < 42:
            reasons.append('⚠ 안목 기준 미달')

    return dict(
        path=path,
        name=os.path.basename(path),
        has_face=True,
        face_box=feat['face_box'],
        face_conf=feat['face_conf'],
        score=round(float(np.clip(total, 0, 100)), 1),
        taste=round(float(taste), 1),
        eye_score=round(float(eye_score), 1),
        sharp_score=round(float(sharp_score), 1),
        aes_score=round(float(aes_score), 1) if aes_score is not None else None,
        deform=deform,
        deform_pen=round(d_pen, 1),
        deform_used=deform_preset,
        reasons=reasons,
        critical=critical,
        user_label=user_label,
        _emb=emb,
    )


# ------------------------------------------------------------------ 2갈래 셀렉 분석
_TAIL_RE = re.compile(r'(?:[\s_-]*[\(\[]\s*\d+\s*[\)\]]|[\s_-]+(?:copy|v\d+)|\s+\d+)+$', re.IGNORECASE)


def scene_group_key(path):
    """같은 장면 후보 묶기 키: '김춘자_실외 밤 질투 (12).webp' -> '김춘자_실외 밤 질투'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    cleaned = _TAIL_RE.sub('', stem).strip(' _-')
    return cleaned or stem


def char_group_key(path):
    """캐릭터 이름 추출: '김춘자_실외 밤 질투.png' -> '김춘자' (없으면 폴더명)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    if '_' in stem:
        head_tok = stem.split('_', 1)[0].strip()
        if head_tok:
            return head_tok
    if ' ' in stem:
        head_tok = stem.split(' ', 1)[0].strip()
        if head_tok:
            return head_tok
    return os.path.basename(os.path.dirname(path)) or '전체'


def analyze_batch(paths, mode='group', use_aes=False, deform_preset='auto', char_deforms=None, ref_paths=None, progress=None, cancel=None):
    """2갈래 셀렉 분석 실행 (+ 캐릭터별 자동 성별·연령대 풀 매칭 + ⭐ 기준 얼굴 고정 비교).
    char_deforms: {캐릭터명: 'm_mid'|'m_young'|...} — 캐릭터마다 나이가 달라도 각각 자기 나이대 풀로 채점!
    """
    char_deforms = dict(char_deforms or {})
    # 캐릭터별 풀 해석: 사용자 지정 > 전역 프리셋(auto 아닐 때) > 프롬프트/사전 자동 추론
    resolved_chars = {}
    items = []
    n = len(paths)
    for i, p in enumerate(paths):
        if cancel is not None and cancel.is_set():
            break
        if not os.path.isfile(p):
            continue
        ch = char_group_key(p)
        if ch not in resolved_chars:
            if ch in char_deforms and char_deforms[ch] in DEFORM_PRESETS and char_deforms[ch] != 'auto':
                resolved_chars[ch] = char_deforms[ch]
            elif deform_preset and deform_preset != 'auto':
                resolved_chars[ch] = deform_preset
            else:
                resolved_chars[ch] = infer_char_bucket(ch, p)
        eff_preset = resolved_chars[ch]
        try:
            it = score_image(p, use_aes=use_aes, deform_preset=eff_preset)
            it['char'] = ch
            items.append(it)
        except FileNotFoundError:
            # 분석 직전/도중에 _탈락 등으로 이동된 파일은 0점 깨진 카드로 넣지 않고 조용히 건너뜀
            continue
        except Exception as e:
            items.append(dict(
                path=p, name=os.path.basename(p), char=ch, has_face=False, face_box=None,
                score=0.0, taste=0.0, eye_score=0.0, sharp_score=0.0, aes_score=None, deform=None,
                deform_used=eff_preset,
                reasons=[f'읽기 실패: {e}'], critical=True, user_label=None, _emb=None,
            ))
        if progress and ((i + 1) % 3 == 0 or i + 1 == n):
            progress(i + 1, n, os.path.basename(p))
    save_score_cache()

    # ⭐ 기준 얼굴(Reference Anchor) 벡터 & 성숙도 기준 계산
    ref_set = set(ref_paths or [])
    ref_items = [it for it in items if it['path'] in ref_set and it['_emb'] is not None]
    ref_emb = None
    ref_mat = None
    if ref_items:
        re_arr = np.stack([it['_emb'] for it in ref_items], axis=0)
        ref_emb = re_arr.mean(axis=0)
        ref_emb = ref_emb / (np.linalg.norm(ref_emb) + 1e-8)
        rm = [it['deform']['maturity'] for it in ref_items if it.get('deform')]
        if rm:
            ref_mat = float(np.median(rm))

    def _apply_ref_compare(it, base_emb, base_mat, is_pinned):
        if base_emb is not None and it['_emb'] is not None and it['path'] not in ref_set:
            sim = float(np.dot(it['_emb'], base_emb))
            if is_pinned and sim < 0.76:
                it['score'] = round(max(0.0, it['score'] - (0.76 - sim) * 70.0), 1)
                it['reasons'].append('⚠ 기준 얼굴과 데포르메 불일치')
        if base_mat is not None and it.get('deform') and it['path'] not in ref_set:
            dmat = it['deform']['maturity'] - base_mat
            if dmat < -13.5:
                it['score'] = round(max(0.0, it['score'] - min(15.0, (-dmat - 10.0) * 0.7)), 1)
                it['reasons'].append(f'⚠ 기준보다 어려짐 (성숙 {dmat:+.0f})')
            elif dmat > 15.0:
                it['score'] = round(max(0.0, it['score'] - min(12.0, (dmat - 12.0) * 0.55)), 1)
                it['reasons'].append(f'⚠ 기준보다 노안/각짐 (성숙 {dmat:+.0f})')

    if mode == 'group':
        if ref_emb is not None or ref_mat is not None:
            for it in items:
                _apply_ref_compare(it, ref_emb, ref_mat, is_pinned=True)
        groups_map = {}
        for it in items:
            gk = scene_group_key(it['path'])
            groups_map.setdefault(gk, []).append(it)
        groups = []
        for gk in sorted(groups_map.keys()):
            g_items = sorted(groups_map[gk], key=lambda x: x['score'], reverse=True)
            best_sc = g_items[0]['score'] if g_items else 0.0
            clean_items = []
            for rank, it in enumerate(g_items, 1):
                row = {k: v for k, v in it.items() if k != '_emb'}
                row['rank'] = rank
                row['delta_best'] = round(it['score'] - best_sc, 1)
                row['recommended'] = (rank == 1 and not it['critical'])
                row['is_ref'] = it['path'] in ref_set
                clean_items.append(row)
            groups.append(dict(
                key=gk,
                count=len(clean_items),
                best_score=best_sc,
                has_multi=len(clean_items) > 1,
                items=clean_items,
            ))
        groups.sort(key=lambda g: (0 if g['has_multi'] else 1, g['key']))
        return dict(mode='group', total=len(items), group_count=len(groups), groups=groups, deform_preset=deform_preset, char_buckets=resolved_chars)

    # mode == 'set': 캐릭터 세트 전체 수준 이하 + 데포르메 이탈 솎아내기
    by_char = {}
    for it in items:
        ck = char_group_key(it['path'])
        by_char.setdefault(ck, []).append(it)

    all_out = []
    char_summaries = []
    for ck, c_items in sorted(by_char.items()):
        valid = [it for it in c_items if it['_emb'] is not None]
        # 기준 얼굴(⭐ 고정)이 있으면 그걸 앵커로, 없으면 세트 중앙값 사용
        mats = [it['deform']['maturity'] for it in valid if it.get('deform')]
        char_ref_mat = ref_mat if ref_mat is not None else (float(np.median(mats)) if len(mats) >= 4 else None)
        for it in c_items:
            _apply_ref_compare(it, ref_emb, char_ref_mat, is_pinned=(ref_emb is not None))

        scores = np.array([it['score'] for it in valid], np.float32) if valid else np.array([50.0], np.float32)
        med = float(np.median(scores))
        mad = max(float(np.median(np.abs(scores - med))) * 1.4826, 6.0)

        if ref_emb is not None:
            centroid = ref_emb
            E = np.stack([it['_emb'] for it in valid], axis=0) if valid else None
            csims = E @ centroid if E is not None else np.array([0.85])
            c_med = float(np.median(csims))
            c_mad = max(float(np.median(np.abs(csims - c_med))) * 1.4826, 0.05)
        elif len(valid) >= 3:
            E = np.stack([it['_emb'] for it in valid], axis=0)
            centroid = np.median(E, axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
            csims = E @ centroid
            c_med = float(np.median(csims))
            c_mad = max(float(np.median(np.abs(csims - c_med))) * 1.4826, 0.05)
        else:
            centroid = None
            c_med, c_mad = 0.8, 0.08

        n_bad = n_warn = n_good = 0
        for it in c_items:
            row = {k: v for k, v in it.items() if k != '_emb'}
            row['char'] = ck
            row['is_ref'] = it['path'] in ref_set
            rel_z = (it['score'] - med) / mad
            row['rel_z'] = round(float(rel_z), 2)
            row['set_median'] = round(med, 1)

            if centroid is not None and it['_emb'] is not None:
                cs = float(np.dot(it['_emb'], centroid))
                cz = (cs - c_med) / c_mad
                cons = float(np.clip(75.0 + cz * 16.0, 0, 100))
            else:
                cons = 75.0
                cz = 0.0
            row['consistency'] = round(cons, 1)
            row['reasons'] = list(row['reasons'])
            if cz < -1.8 and len(valid) >= 4:
                row['reasons'].append('⚠ 캐릭터 얼굴 이탈(딴사람/작붕)')
            if rel_z < -1.35:
                row['reasons'].append(f'⚠ 세트 평균 대비 급락 ({it["score"] - med:+.1f})')

            has_deform_alert = any(('어려' in r or '데포르메' in r or '여캐' in r or '남캐화' in r or '노안' in r) for r in row['reasons'])
            if it['critical'] or it['score'] < 46.0 or rel_z < -1.35 or (cz < -2.1 and len(valid) >= 4) or (has_deform_alert and it['score'] < 54.0):
                tier = 'bad'
                n_bad += 1
            elif it['score'] < 54.5 or rel_z < -0.85 or (cz < -1.55 and len(valid) >= 4) or (has_deform_alert and it['score'] < 62.0):
                tier = 'warn'
                n_warn += 1
            else:
                tier = 'good'
                n_good += 1

            set_score = 0.72 * it['score'] + 0.28 * cons
            if it['critical']:
                set_score = min(set_score, 25.0)
            row['tier'] = tier
            row['set_score'] = round(float(set_score), 1)
            all_out.append(row)

        char_summaries.append(dict(char=ck, total=len(c_items), median=round(med, 1), bad=n_bad, warn=n_warn, good=n_good))

    tier_ord = {'bad': 0, 'warn': 1, 'good': 2}
    all_out.sort(key=lambda r: (tier_ord[r['tier']], r['set_score']))
    return dict(
        mode='set',
        total=len(all_out),
        bad=sum(1 for r in all_out if r['tier'] == 'bad'),
        warn=sum(1 for r in all_out if r['tier'] == 'warn'),
        good=sum(1 for r in all_out if r['tier'] == 'good'),
        chars=char_summaries,
        items=all_out,
        deform_preset=deform_preset,
        char_buckets=resolved_chars,
    )
