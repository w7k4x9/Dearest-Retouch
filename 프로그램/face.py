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
            return L * (W / w)
    return None
