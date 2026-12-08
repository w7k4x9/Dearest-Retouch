"""로컬 고속 이미지 서버 (127.0.0.1 동적 포트).
pywebview JS 브릿지로 Base64 JSON을 주고받던 병목을 없애고,
브라우저 네이티브 <img> 스트리밍·캐싱으로 썸네일·미리보기·얼굴 크롭을 즉시 서빙해요.
- HTTP/1.0 + Connection: close + 소켓 타임아웃으로 Keep-Alive 커넥션 고착 완전 차단
- 디코드 세마포어(최대 4스레드)로 대량 폴더 전환 시 CPU/GIL/RAM 프리징 방지"""
import io
import os
import secrets
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image, ImageOps


class _LRU:
    def __init__(self, cap=64):
        self._cap = cap
        self._d = OrderedDict()
        self._lk = threading.Lock()

    def get(self, k):
        with self._lk:
            v = self._d.get(k)
            if v is not None:
                self._d.move_to_end(k)
            return v

    def put(self, k, v):
        with self._lk:
            self._d[k] = v
            self._d.move_to_end(k)
            while len(self._d) > self._cap:
                self._d.popitem(last=False)

    def clear(self):
        with self._lk:
            self._d.clear()


class ImageServer:
    def __init__(self):
        self.token = secrets.token_urlsafe(16)
        self._mem = _LRU(cap=48)        # key -> (bytes, content_type)
        self._disk = _LRU(cap=400)      # (kind, path, mtime, args) -> bytes
        self._decode_sem = threading.Semaphore(4)
        self._gen = 1
        self._srv = None
        self.port = 0

    def start(self):
        if self._srv is not None:
            return self.port
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.0'

            def setup(self):
                super().setup()
                try:
                    self.connection.settimeout(12.0)
                except Exception:
                    pass

            def log_message(self, fmt, *args):
                pass

            def _send(self, code, data, ctype='application/octet-stream', cache='no-store'):
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', cache)
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Connection', 'close')
                self.end_headers()
                if data:
                    self.wfile.write(data)

            def do_GET(self):
                try:
                    u = urllib.parse.urlparse(self.path)
                    qs = urllib.parse.parse_qs(u.query, keep_blank_values=True)
                    if (qs.get('tok') or [''])[0] != owner.token:
                        self._send(403, b'forbidden', 'text/plain')
                        return

                    if u.path.startswith('/mem/'):
                        key = urllib.parse.unquote(u.path[5:])
                        item = owner._mem.get(key)
                        if item is None:
                            self._send(404, b'not found', 'text/plain')
                            return
                        data, ctype = item
                        self._send(200, data, ctype, 'public, max-age=600')
                        return

                    p = (qs.get('p') or [''])[0]
                    if not p or not os.path.isfile(p):
                        self._send(404, b'missing', 'text/plain')
                        return
                    st = os.stat(p)
                    mtime = (st.st_mtime_ns, st.st_size)

                    if u.path == '/thumb':
                        w = max(64, min(640, int((qs.get('w') or ['240'])[0])))
                        q = max(50, min(95, int((qs.get('q') or ['82'])[0])))
                        ck = ('thumb', p, mtime, w, q)
                        data = owner._disk.get(ck)
                        if data is None:
                            with owner._decode_sem:
                                data = owner._disk.get(ck)
                                if data is None:
                                    with Image.open(p) as raw_im:
                                        im = ImageOps.exif_transpose(raw_im).convert('RGB')
                                    im.thumbnail((w, w), Image.LANCZOS)
                                    buf = io.BytesIO()
                                    im.save(buf, 'JPEG', quality=q)
                                    data = buf.getvalue()
                                    owner._disk.put(ck, data)
                        self._send(200, data, 'image/jpeg', 'public, max-age=3600')
                        return

                    if u.path == '/raw':
                        w = max(128, min(3200, int((qs.get('w') or ['1600'])[0])))
                        q = max(60, min(96, int((qs.get('q') or ['90'])[0])))
                        ck = ('raw', p, mtime, w, q)
                        data = owner._disk.get(ck)
                        if data is None:
                            with owner._decode_sem:
                                data = owner._disk.get(ck)
                                if data is None:
                                    with Image.open(p) as raw_im:
                                        im = ImageOps.exif_transpose(raw_im).convert('RGB')
                                    if im.width > w:
                                        im = im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)
                                    buf = io.BytesIO()
                                    im.save(buf, 'JPEG', quality=q)
                                    data = buf.getvalue()
                                    owner._disk.put(ck, data)
                        self._send(200, data, 'image/jpeg', 'public, max-age=3600')
                        return

                    if u.path == '/face':
                        w = max(96, min(640, int((qs.get('w') or ['320'])[0])))
                        box_s = (qs.get('box') or [''])[0]
                        ck = ('face', p, mtime, w, box_s)
                        data = owner._disk.get(ck)
                        if data is None:
                            with owner._decode_sem:
                                data = owner._disk.get(ck)
                                if data is None:
                                    with Image.open(p) as raw_im:
                                        im = ImageOps.exif_transpose(raw_im).convert('RGB')
                                    W, H = im.size
                                    if box_s:
                                        try:
                                            x0, y0, x1, y1 = [float(v) for v in box_s.split(',')]
                                            cx, cy = (x0 + x1) * 0.5 * W, (y0 + y1) * 0.5 * H
                                            side = max((x1 - x0) * W, (y1 - y0) * H) * 1.45
                                            side = max(side, 64.0)
                                            half = side * 0.5
                                            X0 = max(0, int(round(cx - half)))
                                            Y0 = max(0, int(round(cy - half)))
                                            X1 = min(W, int(round(cx + half)))
                                            Y1 = min(H, int(round(cy + half)))
                                            if X1 - X0 > 16 and Y1 - Y0 > 16:
                                                im = im.crop((X0, Y0, X1, Y1))
                                        except Exception:
                                            pass
                                    else:
                                        s = min(W, H)
                                        x0 = (W - s) // 2
                                        im = im.crop((x0, 0, x0 + s, s))
                                    im = im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)
                                    buf = io.BytesIO()
                                    im.save(buf, 'JPEG', quality=88)
                                    data = buf.getvalue()
                                    owner._disk.put(ck, data)
                        self._send(200, data, 'image/jpeg', 'public, max-age=3600')
                        return

                    self._send(404, b'unknown', 'text/plain')
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                    pass
                except Exception as e:
                    try:
                        self._send(500, str(e).encode('utf-8'), 'text/plain')
                    except Exception:
                        pass

        self._srv = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self._srv.daemon_threads = True
        self._srv.request_queue_size = 128
        self.port = self._srv.server_address[1]
        threading.Thread(target=self._srv.serve_forever, daemon=True, name='ImageServer').start()
        return self.port

    def base_url(self):
        if self._srv is None:
            self.start()
        return f'http://127.0.0.1:{self.port}'

    def put_pil(self, key, im, fmt='JPEG', quality=88):
        buf = io.BytesIO()
        if fmt.upper() == 'PNG':
            im.save(buf, 'PNG', compress_level=3)
            ctype = 'image/png'
        else:
            im.convert('RGB').save(buf, 'JPEG', quality=quality)
            ctype = 'image/jpeg'
        full_key = f'{key}_{int(time.time() * 1000) & 0xFFFFFFF}'
        self._mem.put(full_key, (buf.getvalue(), ctype))
        return f'{self.base_url()}/mem/{urllib.parse.quote(full_key, safe="")}?tok={self.token}'

    def url_thumb(self, path, w=240):
        return f'{self.base_url()}/thumb?p={urllib.parse.quote(path, safe="")}&w={w}&v={self._gen}&tok={self.token}'

    def url_raw(self, path, w=1600):
        return f'{self.base_url()}/raw?p={urllib.parse.quote(path, safe="")}&w={w}&v={self._gen}&tok={self.token}'

    def url_face(self, path, box=None, w=320):
        q = f'p={urllib.parse.quote(path, safe="")}&w={w}&v={self._gen}&tok={self.token}'
        if box and len(box) >= 4:
            q += f'&box={box[0]:.4f},{box[1]:.4f},{box[2]:.4f},{box[3]:.4f}'
        return f'{self.base_url()}/face?{q}'

    def invalidate_disk(self):
        self._gen += 1
        self._disk.clear()
