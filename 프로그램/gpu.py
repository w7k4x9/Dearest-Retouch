"""그래픽카드(DirectML) 는 여러 모델을 동시에 돌리면 프로그램이 통째로 꺼져요(access violation).
그래서 확대·오려내기·채우기 모델이 그래픽카드를 쓸 때는 이 자물쇠로 한 번에 하나씩만 돌려요."""
import threading

LOCK = threading.RLock()


def uses_gpu(sess):
    try:
        return sess.get_providers()[0] != 'CPUExecutionProvider'
    except Exception:
        return True
