"""그래픽카드(DirectML) 사용 관리.
- 여러 모델을 동시에 돌리면 꺼질 수 있어서 한 번에 하나씩만 돌리는 자물쇠(LOCK).
- 그래픽카드를 쓰다가 프로그램이 갑자기 꺼지면, 다음에 켤 때 자동으로 CPU 로 바꿔요(표시 파일로 알아챔).
- 설정에서 그래픽카드 사용을 끌 수 있어요(USE)."""
import os
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = os.path.join(HERE, '.그래픽카드_사용중')
LOCK = threading.RLock()
USE = True          # app 이 설정에서 읽어서 바꿈
_marked = False


def uses_gpu(sess):
    try:
        return sess.get_providers()[0] != 'CPUExecutionProvider'
    except Exception:
        return True


def gpu_providers():
    """시도할 그래픽카드 실행 장치 (끄면 빈 목록 → CPU 만)"""
    if not USE:
        return []
    import onnxruntime as ort
    return [p for p in ('DmlExecutionProvider', 'CUDAExecutionProvider') if p in ort.get_available_providers()]


def mark():
    """그래픽카드로 처음 무언가를 돌릴 때 표시 파일을 남김. 정상 종료하면 지움."""
    global _marked
    if _marked:
        return
    _marked = True
    try:
        with open(MARK, 'w', encoding='utf-8') as f:
            f.write(str(os.getpid()))
    except Exception:
        pass


def unmark():
    global _marked
    _marked = False
    try:
        if os.path.exists(MARK):
            os.remove(MARK)
    except Exception:
        pass


def crashed_last_time():
    """지난번에 그래픽카드를 쓰던 중 꺼졌는지"""
    return os.path.exists(MARK)
