"""애니 전용 AI 두 가지 (1.9.9)
- 눈 찾기: deepghs/anime_eye_detection (YOLO, 42MB). 애니 그림에서 눈 위치를 네모로 찾아요.
- SAM 2.1 small (175MB): 점(과 네모)을 주면 그 물체를 '모양'으로 따내요. 홍채·머리카락에 써요.
모델이 없으면 available() 이 False 라서, 예전 방식(색 기준)으로 돌아가요. 없는 모델은 ensure_models() 가 받아요."""
import os, threading, urllib.request
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(HERE, 'models')
EYE_MODEL = os.path.join(MD, 'anime_eye.onnx')
SAM_DIR = os.path.join(MD, 'sam2')
SAM_ENC = os.path.join(SAM_DIR, 'vision_encoder.onnx')
SAM_DEC = os.path.join(SAM_DIR, 'prompt_encoder_mask_decoder.onnx')

# 받을 곳 (설치.bat 과 같은 주소)
_HF = 'https://huggingface.co'
DOWNLOADS = [
    (EYE_MODEL, f'{_HF}/deepghs/anime_eye_detection/resolve/main/eye_detect_v1.0_s/model.onnx', 44583228),
    (SAM_ENC, f'{_HF}/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder.onnx', 467440),
    (SAM_ENC + '_data', f'{_HF}/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder.onnx_data', 162476288),
    (SAM_DEC, f'{_HF}/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx', 213114),
    (SAM_DEC + '_data', f'{_HF}/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx_data', 20958208),
]
_dl = {'busy': False, 'done': 0, 'total': sum(s for _, _, s in DOWNLOADS), 'err': None}
_dl_lock = threading.Lock()


def eye_available():
    return os.path.exists(EYE_MODEL)


def sam_available():
    return all(os.path.exists(p) for p in (SAM_ENC, SAM_ENC + '_data', SAM_DEC, SAM_DEC + '_data'))


def available():
    return eye_available() and sam_available()


def download_status():
    d = dict(_dl); d['ok'] = available()
    return d


def ensure_models(background=True):
    """없는 모델만 받음 (약 230MB). 이미 받는 중이면 아무것도 안 함."""
    if available():
        return True
    with _dl_lock:
        if _dl['busy']:
            return False
        _dl.update(busy=True, done=0, err=None)

    def work():
        try:
            os.makedirs(SAM_DIR, exist_ok=True)
            done0 = 0
            for path, url, size in DOWNLOADS:
                if os.path.exists(path):
                    done0 += size; _dl['done'] = done0
                    continue
                part = path + '.part'
                req = urllib.request.Request(url, headers={'User-Agent': 'Dearest-Retouch'})
                with urllib.request.urlopen(req, timeout=30) as r, open(part, 'wb') as f:
                    got = 0
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b); got += len(b)
                        _dl['done'] = done0 + got
                os.replace(part, path)
                done0 += size
        except Exception as e:
            _dl['err'] = f'{type(e).__name__}: {e}'
        finally:
            _dl['busy'] = False
            reset()

    if background:
        threading.Thread(target=work, daemon=True).start()
        return False
    work()
    return available()


def reset():
    """그래픽카드 설정을 바꾸거나 모델을 새로 받으면 다시 불러오게"""
    try:
        import head
        for p in (EYE_MODEL, SAM_ENC, SAM_DEC):
            head._sess.pop(p, None)
    except Exception:
        pass


def _run(path, feeds):
    import head
    return head._run(path, feeds)


# ------------------------------------------------------------------ 눈 찾기
def _nms(boxes, scores, thr):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= thr)[0] + 1]
    return keep


def detect_eyes(rgb, conf=0.3, iou=0.3):
    """rgb: (H,W,3) 0..1 float 또는 uint8. 반환 [(x0,y0,x1,y1,점수), ...] 픽셀, 그림 왼쪽 눈 먼저."""
    if not eye_available():
        return []
    u8 = rgb if rgb.dtype == np.uint8 else (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    H, W = u8.shape[:2]
    x = cv2.resize(u8, (640, 640), interpolation=cv2.INTER_AREA if max(H, W) > 640 else cv2.INTER_LINEAR)
    x = (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = _run(EYE_MODEL, {'images': np.ascontiguousarray(x)})[0][0]       # (5, N)
    sc = out[4]
    o = out[:, sc > conf].T
    if not len(o):
        return []
    b = o[:, :4].copy()
    b[:, 0], b[:, 1], b[:, 2], b[:, 3] = o[:, 0] - o[:, 2] / 2, o[:, 1] - o[:, 3] / 2, o[:, 0] + o[:, 2] / 2, o[:, 1] + o[:, 3] / 2
    keep = _nms(b, o[:, 4], iou)
    res = []
    for i in keep:
        x0, y0, x1, y1 = b[i]
        res.append((float(np.clip(x0 / 640 * W, 0, W)), float(np.clip(y0 / 640 * H, 0, H)),
                    float(np.clip(x1 / 640 * W, 0, W)), float(np.clip(y1 / 640 * H, 0, H)), float(o[i, 4])))
    res.sort(key=lambda e: -e[4])
    return sorted(res[:2], key=lambda e: e[0])     # 한 캐릭터 기준: 가장 확실한 두 개


def eye_circles(boxes):
    """눈 상자 → 화면에 보여줄 원 (cx, cy, r). r 은 홍채를 덮는 정도(상자 높이 기준)."""
    out = []
    for x0, y0, x1, y1, *_ in boxes:
        w, h = x1 - x0, y1 - y0
        out.append(((x0 + x1) / 2, (y0 + y1) / 2, max(4.0, 0.5 * min(max(h, w * 0.45), w * 0.75))))
    return out


# ------------------------------------------------------------------ SAM 2
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class Sam:
    """그림 한 장의 SAM 임베딩 (한 번 계산하면 점만 바꿔 여러 번 따낼 수 있음). 좌표는 그림 크기에 대한 0..1 비율."""

    def __init__(self, rgb):
        u8 = rgb if rgb.dtype == np.uint8 else (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        self.H, self.W = u8.shape[:2]
        x = cv2.resize(u8, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
        self.emb = _run(SAM_ENC, {'pixel_values': np.ascontiguousarray(x)})

    def predict(self, pts, labels, box=None, size=None):
        """pts: [(u,v)] 0..1, labels: 1=여기, 0=여기 아님, box: (u0,v0,u1,v1) 0..1.
        반환 (점수[3], 로짓[3] (h,w) float). size=(w,h) 로 키움 (없으면 원래 크기)."""
        p = np.array([[[[u * 1024, v * 1024] for u, v in pts]]], np.float32)
        l = np.array([[list(labels)]], np.int64)
        b = (np.array([[[box[0] * 1024, box[1] * 1024, box[2] * 1024, box[3] * 1024]]], np.float32)
             if box is not None else np.zeros((1, 0, 4), np.float32))
        iou, masks, _ = _run(SAM_DEC, {'input_points': p, 'input_labels': l, 'input_boxes': b,
                                       'image_embeddings.0': self.emb[0], 'image_embeddings.1': self.emb[1],
                                       'image_embeddings.2': self.emb[2]})
        w, h = size or (self.W, self.H)
        lg = [cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for m in masks[0, 0]]
        return iou[0, 0], lg


def _largest(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return m.astype(bool)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lab == k


def _opening(sam, w, h, cx, cy, box):
    """눈꺼풀 안쪽(홍채+흰자): SAM 후보 중 눈 가운데를 덮는 가장 작은 것"""
    bw, bh = box[2] - box[0], box[3] - box[1]
    sc, lg = sam.predict([(cx / w, cy / h)], [1], (box[0] / w, box[1] / h, box[2] / w, box[3] / h), size=(w, h))
    yy, xx = np.ogrid[:h, :w]
    core = ((xx - cx) / (bw * 0.18 + 1)) ** 2 + ((yy - cy) / (bh * 0.25 + 1)) ** 2 < 1
    best, bkey = None, None
    for g in lg:
        m = g > 0
        a = int(m.sum())
        if a < 0.06 * bw * bh or a > 1.6 * bw * bh:
            continue
        cov = (m & core).sum() / max(core.sum(), 1)
        key = (cov < 0.35, a)
        if bkey is None or key < bkey:
            best, bkey = m, key
    return best


def iris_mask(sam, rgb, cx, cy, box):
    """눈 하나의 홍채 (H,W) 0..1. (cx,cy) 눈 가운데, box (x0,y0,x1,y1) — 모두 rgb 의 픽셀.
    1) SAM 으로 눈꺼풀 안쪽(홍채+흰자)을 잡고
    2) 그 안에서 가장 어둡고 진한 세로 줄기 = 홍채 가운데, 눈꺼풀 사이 높이 = 홍채 크기로 어림해서
    3) 그 홍채 자리에 SAM 을 한 번 더 (흰자 양 끝은 '여기 아님' 점) → 홍채 원판만 따냄.
    4) 결과는 눈꺼풀 안쪽으로 자르고, 남은 흰자(밝고 색 옅음)는 뺌."""
    h, w = rgb.shape[:2]
    zero = np.zeros((h, w), np.float32)
    bw, bh = box[2] - box[0], box[3] - box[1]
    op = _opening(sam, w, h, cx, cy, box)
    if op is None:
        return zero
    ys, xs = np.nonzero(op)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    sub = np.ascontiguousarray(np.clip(rgb[y0:y1, x0:x1], 0, 1).astype(np.float32))
    lab = cv2.cvtColor(sub, cv2.COLOR_RGB2Lab)
    Lc, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    o = op[y0:y1, x0:x1]
    # 홍채다움: 어둡고(흰자보다) 색이 진함
    score = ((100 - Lc) / 100.0 + C / max(float(np.percentile(C[o], 95)), 1.0)) * o
    col = score.sum(0)
    hgt = o.sum(0).astype(np.float32)
    k = max(3, int(round(max(hgt.max(), 1) * 0.5)) | 1)
    col_s = cv2.GaussianBlur(col.reshape(1, -1).astype(np.float32), (k * 2 + 1, 1), k / 2.0).ravel()
    xi = int(np.argmax(col_s))
    Hc = float(max(hgt[max(0, xi - 2):xi + 3].max(), 2))
    rows = np.nonzero(o[:, xi])[0]
    yc = float((rows.min() + rows.max()) / 2) if len(rows) else (y1 - y0) / 2
    icx, icy = x0 + xi, y0 + yc
    rx = 0.62 * Hc
    ib = (icx - rx, icy - 0.6 * Hc, icx + rx, icy + 0.6 * Hc)
    pts = [(icx / w, icy / h)]; lab_ = [1]
    for ex in (x0, x1 - 1):                       # 흰자 양 끝
        if abs(ex - icx) > rx * 1.25:
            r_ = np.nonzero(op[:, int(ex)])[0]
            if len(r_):
                pts.append((ex / w, float(r_.mean()) / h)); lab_.append(0)
    sc, lg = sam.predict(pts, lab_, (ib[0] / w, ib[1] / h, ib[2] / w, ib[3] / h), size=(w, h))
    best, bs = None, -1.0
    for q in range(3):
        m = lg[q] > 0
        a = m.sum()
        if a < 0.15 * rx * Hc:
            continue
        inside = (m & op).sum() / max(a, 1)
        s_ = float(sc[q]) * inside
        if s_ > bs:
            bs, best = s_, m
    if best is None:
        return zero
    r = best & op
    lab_full = cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1).astype(np.float32)), cv2.COLOR_RGB2Lab)
    Cf = np.hypot(lab_full[..., 1], lab_full[..., 2])
    if r.sum() > 10:
        c_hi = float(np.percentile(Cf[r], 80))
        r &= ~((lab_full[..., 0] > 60) & (Cf < max(6.0, 0.35 * c_hi)))
    if r.sum():
        # 머리카락 한 가닥이 홍채를 가로지르면 둘로 나뉘어요: 큰 조각 하나만이 아니라 홍채 자리 안의 큰 조각은 다 살림
        n_, lb_, st_, ct_ = cv2.connectedComponentsWithStats(r.astype(np.uint8), connectivity=8)
        if n_ > 2:
            amax = st_[1:, cv2.CC_STAT_AREA].max()
            keep = [k for k in range(1, n_) if st_[k, cv2.CC_STAT_AREA] >= 0.2 * amax
                    and abs(ct_[k][0] - icx) < rx * 1.3 and abs(ct_[k][1] - icy) < Hc * 0.8]
            r = np.isin(lb_, keep) if keep else _largest(r)
    if r.sum() > 10:
        # 반쪽만 잡힌 홍채 채우기: 홍채 자리(원) 안에서 흰자가 아니고 색이 있거나 어두운(동공·무늬) 곳을 붙임
        ys_, xs_ = np.nonzero(r)
        ccx, ccy = float(xs_.mean()), float(ys_.mean())
        R_ = max(0.62 * Hc, 0.5 * max(xs_.max() - xs_.min(), ys_.max() - ys_.min())) * 1.1
        yy_, xx_ = np.ogrid[:h, :w]
        disc = ((xx_ - ccx) ** 2 + (yy_ - ccy) ** 2) < R_ ** 2
        c_med = float(np.median(Cf[r]))
        cand = disc & op & ((Cf > max(5.0, 0.45 * c_med)) | (lab_full[..., 0] < 35)) & \
            ~((lab_full[..., 0] > 60) & (Cf < max(6.0, 0.35 * c_med)))
        g = r | cand
        n_, lb_ = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
        ids_ = np.unique(lb_[r]); ids_ = ids_[ids_ > 0]
        r = np.isin(lb_, ids_)
    kk = max(1, int(round(min(bw, bh) * 0.03)))
    r = cv2.morphologyEx(r.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kk + 1, 2 * kk + 1))).astype(bool) & op
    return cv2.GaussianBlur(r.astype(np.float32), (0, 0), max(0.6, min(bw, bh) * 0.015))


def eye_prompts(boxes=None, circles=None):
    """눈 상자 또는 사용자가 잡은 원 → [(cx, cy, box)] (픽셀)"""
    if circles:
        return [(cx, cy, (cx - r * 1.15, cy - r * 1.15, cx + r * 1.15, cy + r * 1.15)) for cx, cy, r in circles]
    return [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, tuple(b[:4])) for b in (boxes or [])]


def hair_points(eyes, L=None, size=None):
    """두 눈(상자) 위치로 머리카락 위 점(양성)과 얼굴·목 점(음성)을 정함. 반환 [(x,y,label)] 픽셀.
    눈을 잇는 선에 수직인 방향을 '위'로 봐서, 누운 그림·기울인 얼굴도 따라가요."""
    if not eyes:
        return []
    cs = [np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], np.float32) for b in eyes]
    ew = float(np.mean([b[2] - b[0] for b in eyes]))
    if len(cs) >= 2:
        mid = (cs[0] + cs[1]) / 2; v = cs[1] - cs[0]; d = float(np.linalg.norm(v))
        d = max(d, ew * 1.2)
        up = np.array([v[1], -v[0]], np.float32) / (np.linalg.norm(v) + 1e-6)
    else:
        mid = cs[0]; d = ew * 2.0; up = np.array([0, -1], np.float32)
    # 위 방향: 얼굴 랜드마크가 있으면 턱→이마 방향과 맞추고, 없으면 그림 위쪽과 맞춤
    ref = None
    if L is not None:
        ref = (L[10] - L[152]).astype(np.float32)
    if ref is None or not np.isfinite(ref).all() or np.linalg.norm(ref) < 1:
        ref = np.array([0, -1], np.float32)
    if up @ ref < 0:
        up = -up
    rt = np.array([-up[1], up[0]], np.float32)
    P = [(mid + up * 1.25 * d, 1), (mid + up * 0.95 * d + rt * 0.75 * d, 1), (mid + up * 0.95 * d - rt * 0.75 * d, 1),
         (mid - up * 0.55 * d, 0),                 # 코 (얼굴)
         (mid - up * 0.95 * d, 0),                 # 입
         (mid - up * 2.3 * d, 0)]                  # 목·옷
    P += [(c - up * 0.35 * d, 0) for c in cs]      # 눈 바로 아래 볼
    if size is not None:
        w, h = size
        P = [(p, l) for p, l in P if 0 <= p[0] < w and 0 <= p[1] < h]
    return [(float(p[0]), float(p[1]), l) for p, l in P]


def hair_mask(sam, rgb, pts, alpha=None):
    """머리카락 (H,W) 0..1. pts: [(x,y,label)] 픽셀 (자동 점 + 사용자가 찍은 점)."""
    h, w = rgb.shape[:2]
    pos = [p for p in pts if p[2] == 1]
    if not pos:
        return np.zeros((h, w), np.float32)
    sc, lg = sam.predict([(x / w, y / h) for x, y, _ in pts], [int(l) for _, _, l in pts], None, size=(w, h))
    neg = [p for p in pts if p[2] == 0]
    i, bs = int(np.argmax(sc)), -9.0
    for q in range(len(sc)):                       # 얼굴·옷(음성 점)을 덮은 후보는 깎고, 양성 점을 덮은 후보를 고름
        mq = lg[q] > 0
        hit = lambda P_: np.mean([mq[int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))] for x, y, _ in P_]) if P_ else 0.0
        s_ = float(sc[q]) + 0.5 * hit(pos) - 1.5 * hit(neg)
        if alpha is not None and alpha.shape == mq.shape and mq.sum() > 0.75 * max((alpha > 0.5).sum(), 1):
            s_ -= 1.0                               # 사람 전체를 잡은 후보
        if s_ > bs:
            bs, i = s_, q
    m = 1.0 / (1.0 + np.exp(-np.clip(lg[i], -20, 20)))        # 가장자리를 부드럽게
    m = np.clip((m - 0.3) / 0.4, 0, 1).astype(np.float32)
    # 양성 점과 이어진 덩어리만
    n, lab = cv2.connectedComponents((m > 0.5).astype(np.uint8), connectivity=8)
    ids = {int(lab[int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))]) for x, y, l in pos} - {0}
    if ids:
        keep = cv2.dilate(np.isin(lab, list(ids)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        m = m * keep
    if alpha is not None:
        m = m * np.clip(alpha * 1.3, 0, 1)        # 배경은 빼고, 머리카락 끝 반투명은 살림
    return m


# ------------------------------------------------------------------ 그림 한 장 기억
class Ctx:
    """그림 한 장의 AI 결과를 기억 (눈 위치, SAM 임베딩, 따낸 마스크).
    미리보기에서 슬라이더를 움직일 때마다 다시 계산하지 않게. 좌표는 모두 그림 크기 비율로 기억해서
    빠른 미리보기(작은 그림)·저장(원본 크기) 어디서나 같은 자리를 써요."""

    def __init__(self, rgb):
        self.ref = rgb
        self.H, self.W = rgb.shape[:2]
        self._eyes = None
        self._sam = None
        self._m = {}
        self.lock = threading.Lock()

    def eyes(self, w=None, h=None):
        """눈 상자 [(x0,y0,x1,y1,점수)] — (w,h) 그림 픽셀로"""
        if self._eyes is None:
            self._eyes = [(x0 / self.W, y0 / self.H, x1 / self.W, y1 / self.H, s) for x0, y0, x1, y1, s in detect_eyes(self.ref)]
        w = w or self.W; h = h or self.H
        return [(a * w, b * h, c * w, d * h, s) for a, b, c, d, s in self._eyes]

    def circles_n(self):
        """화면에 보여줄 자동 눈 원 [[x,y,r]] (그림 너비 기준 0..1)"""
        return [[x / self.W, y / self.W, r / self.W] for x, y, r in eye_circles(self.eyes())]

    def sam(self):
        if self._sam is None and sam_available():
            self._sam = Sam(self.ref)
        return self._sam

    def iris(self, rgb, fix=None):
        """눈마다 홍채 마스크 [(mask, 'R'|'L')] — 그림 왼쪽 눈 = 'R'(캐릭터 오른쪽 눈).
        fix: 사용자가 잡은 원 [(cx,cy,r)] (rgb 픽셀). 있으면 그 원을 눈으로 씀.
        못 따낸 눈은 None 마스크 → 부르는 쪽에서 예전 방식으로 대신 칠함."""
        h, w = rgb.shape[:2]
        key = ('iris', w, h, tuple(tuple(round(float(v), 1) for v in e[:3]) for e in (fix or [])))
        with self.lock:
            if key in self._m:
                return self._m[key]
            S = self.sam()
            boxes = self.eyes(w, h)
            if fix:
                items = []
                for cx, cy, r in sorted([tuple(map(float, e[:3])) for e in fix]):
                    b = next((b for b in boxes if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]), None)
                    box = (b[0], b[1], b[2], b[3]) if b else (cx - 1.6 * r, cy - 1.1 * r, cx + 1.6 * r, cy + 1.1 * r)
                    items.append((cx, cy, box, r))
            else:
                items = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, tuple(b[:4]), None) for b in boxes]
            out = []
            for i, (cx, cy, box, r) in enumerate(items):
                side = 'R' if (len(items) == 1 and cx < w / 2) or (len(items) > 1 and i == 0) else 'L'
                m = None
                if S is not None:
                    try:
                        m = iris_mask(S, rgb, cx, cy, box)
                    except Exception:
                        m = None
                    if m is not None and r is not None:      # 사용자가 잡은 원 밖은 칠하지 않음
                        yy, xx = np.ogrid[:h, :w]
                        m = m * (((xx - cx) ** 2 + (yy - cy) ** 2) < (1.3 * r) ** 2)
                    if m is not None and (m > 0.5).sum() < 6:
                        m = None
                out.append((m, side, (cx, cy, r if r else 0.5 * (box[3] - box[1]))))
            self._m[key] = out
            return out

    def hair(self, rgb, alpha=None, L=None, user_pts=None):
        """머리카락 (H,W) 0..1 또는 None(눈도 점도 없음). user_pts: [(x,y,label)] rgb 픽셀 (1=머리, 0=아님)."""
        h, w = rgb.shape[:2]
        up = [(float(x), float(y), int(l)) for x, y, l in (user_pts or [])]
        key = ('hair', w, h, tuple((round(x, 1), round(y, 1), l) for x, y, l in up), alpha is not None)
        with self.lock:
            if key in self._m:
                return self._m[key]
            S = self.sam()
            if S is None:
                return None
            boxes = self.eyes(w, h)
            auto = hair_points(boxes, L, (w, h))
            if up:
                ew = float(np.mean([b[2] - b[0] for b in boxes])) if boxes else 0.05 * w
                rad = max(ew * 1.0, 0.04 * w)
                # 사용자가 찍은 점 근처의 자동 점은 버림 (예: 모자 위 자동 점 ↔ 사용자가 '아님'으로 찍은 점)
                auto = [p for p in auto if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > rad ** 2 for q in up)]
            pts = auto + up
            if not any(p[2] == 1 for p in pts):
                return None
            m = hair_mask(S, rgb, pts, alpha if (alpha is not None and alpha.shape == (h, w)) else None)
            self._m[key] = m
            return m
