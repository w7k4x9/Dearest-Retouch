"""깃허브에서 새 버전 확인 · 받아서 덮어쓰기.
- 버전: 저장소 맨 위 version.json 과 설치 폴더 맨 위 version.json 을 비교
- 업데이트: 저장소 zip 을 받아 '프로그램' 폴더와 실행 파일들만 바꿈.
  작업 환경(.venv)·설정·이름 정리 기록·큰 AI 모델은 그대로 두고,
  바꾸기 전 파일은 '이전\\<예전 버전>' 에 보관해요."""
import os, sys, json, shutil, zipfile, tempfile, subprocess, urllib.request, time

REPO = 'w7k4x9/Dearest-Retouch'
BRANCH = 'main'
VERSION_URL = f'https://raw.githubusercontent.com/{REPO}/{BRANCH}/version.json'
ZIP_URL = f'https://codeload.github.com/{REPO}/zip/refs/heads/{BRANCH}'

HERE = os.path.dirname(os.path.abspath(__file__))           # ...\보정 작업실\프로그램
ROOT = os.path.dirname(HERE)                                # ...\보정 작업실
KEEP = {
    '.venv', '설정.json', 'edits.json', 'last_run.json', 'cull_feedback.json', 'cull_cache.json',
    'char_buckets.json', '안목_프로필.npz', 'nai_key.txt', '이름정리_기록', '__pycache__', '오류.log', '작업기록.log', '.그래픽카드_사용중',
}
KEEP_MODELS = {
    'anime_seg.onnx', 'lama.onnx', 'dwpose.onnx', 'anime_eye.onnx',
    'anime_face.onnx', 'dinov2_small.onnx', 'anime_aesthetic.onnx',
}   # models/sam2/ 도 그대로 둠
TOP_FILES = ['설치.bat', '보정 작업실 실행.bat', '문제 확인용 실행.bat', 'version.json']


def vtuple(v):
    try:
        return tuple(int(x) for x in str(v).strip().lstrip('v').split('.'))
    except Exception:
        return (0,)


def local_info():
    for p in (os.path.join(ROOT, 'version.json'), os.path.join(HERE, 'version.json')):
        try:
            with open(p, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            continue
    return {'version': '0.0.0'}


def _get(url, timeout=8):
    req = urllib.request.Request(url + ('&' if '?' in url else '?') + f't={int(time.time())}',
                                 headers={'User-Agent': 'Dearest-Retouch-Updater', 'Cache-Control': 'no-cache'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def check():
    """반환 dict(current, latest, newer, notes) 또는 dict(error)"""
    cur = local_info().get('version', '0.0.0')
    try:
        remote = json.loads(_get(VERSION_URL).decode('utf-8'))
    except Exception as e:
        return dict(current=cur, error=str(e))
    latest = remote.get('version', '0.0.0')
    return dict(current=cur, latest=latest, newer=vtuple(latest) > vtuple(cur),
                notes=remote.get('notes', []), date=remote.get('date'))


def _same(a, b):
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, 'rb') as fa, open(b, 'rb') as fb:
            return fa.read() == fb.read()
    except OSError:
        return False


def apply(progress=lambda msg: None, zip_path=None):
    """업데이트 적용. 반환 dict(ok, version, pip, backup) 또는 dict(ok=False, error)"""
    cur = local_info().get('version', '0.0.0')
    tmp = tempfile.mkdtemp(prefix='retouch_up_')
    try:
        if zip_path is None:
            progress('새 버전 받는 중…')
            zip_path = os.path.join(tmp, 'src.zip')
            with open(zip_path, 'wb') as f:
                f.write(_get(ZIP_URL, timeout=60))
        progress('압축 푸는 중…')
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        tops = [d for d in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, d))]
        src = os.path.join(tmp, tops[0])
        if not os.path.isfile(os.path.join(src, '프로그램', 'app.py')):
            return dict(ok=False, error='받은 파일이 이상해요 (프로그램/app.py 없음)')
        new_ver = json.load(open(os.path.join(src, 'version.json'), encoding='utf-8')).get('version', '?')
        old_req = open(os.path.join(HERE, 'requirements.txt'), encoding='utf-8').read() if os.path.exists(os.path.join(HERE, 'requirements.txt')) else ''

        # 바꿀 파일 목록
        pairs = []
        for r, ds, fs in os.walk(os.path.join(src, '프로그램')):
            ds[:] = [d for d in ds if d not in KEEP]
            for f in fs:
                s = os.path.join(r, f)
                rel = os.path.relpath(s, os.path.join(src, '프로그램'))
                if rel.split(os.sep)[0] in KEEP or (rel.startswith('models' + os.sep) and (f in KEEP_MODELS or rel.startswith(os.path.join('models', 'sam2')))):
                    continue
                pairs.append((s, os.path.join(HERE, rel)))
        for f in TOP_FILES:
            if os.path.exists(os.path.join(src, f)):
                pairs.append((os.path.join(src, f), os.path.join(ROOT, f)))
        if os.path.exists(os.path.join(src, 'README.md')):
            pairs.append((os.path.join(src, 'README.md'), os.path.join(ROOT, '사용법.md')))
        pairs = [(s, d) for s, d in pairs if not _same(s, d)]

        # 예전 파일 보관: 이전\<예전 버전>
        progress('예전 버전 보관하는 중…')
        bk = os.path.join(ROOT, '이전', cur)
        for _, d in pairs:
            if os.path.exists(d):
                b = os.path.join(bk, os.path.relpath(d, ROOT))
                if not os.path.exists(b):
                    os.makedirs(os.path.dirname(b), exist_ok=True)
                    shutil.copy2(d, b)

        progress(f'파일 바꾸는 중… ({len(pairs)}개)')
        for s, d in pairs:
            os.makedirs(os.path.dirname(d), exist_ok=True)
            t = d + '.new'
            shutil.copy2(s, t)
            os.replace(t, d)

        # 필요한 부품이 바뀌었으면 설치
        pip_ok = None
        new_req = open(os.path.join(HERE, 'requirements.txt'), encoding='utf-8').read()
        if new_req != old_req:
            progress('새 부품 설치하는 중… (몇 분 걸릴 수 있어요)')
            py = os.path.join(HERE, '.venv', 'Scripts', 'python.exe')
            if not os.path.exists(py):
                py = sys.executable.replace('pythonw.exe', 'python.exe')
            flags = 0x08000000 if sys.platform == 'win32' else 0       # CREATE_NO_WINDOW
            r = subprocess.run([py, '-m', 'pip', 'install', '-r', os.path.join(HERE, 'requirements.txt'), '-q'],
                               cwd=HERE, creationflags=flags, capture_output=True, text=True)
            pip_ok = r.returncode == 0
        return dict(ok=True, version=new_ver, changed=len(pairs), pip=pip_ok, backup=bk if pairs else None)
    except Exception as e:
        return dict(ok=False, error=str(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def restart():
    """새 프로세스로 앱 다시 켜기"""
    exe = sys.executable
    d, f = os.path.split(exe)
    if f.lower() == 'python.exe' and os.path.exists(os.path.join(d, 'pythonw.exe')):
        exe = os.path.join(d, 'pythonw.exe')
    flags = 0x00000008 | 0x00000200 if sys.platform == 'win32' else 0     # DETACHED_PROCESS | NEW_PROCESS_GROUP
    subprocess.Popen([exe, os.path.join(HERE, 'app.py')], cwd=HERE, creationflags=flags, close_fds=True)
