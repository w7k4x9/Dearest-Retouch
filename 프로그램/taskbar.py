"""작업 표시줄에 고정했을 때 파이썬 아이콘이 아니라 '보정 작업실' 팔레트 아이콘으로 고정되게.

창(HWND)에 직접 '앱 ID + 다시 실행할 명령 + 아이콘 + 이름'을 붙여요(윈도우 7부터 있는 방식).
추가 설치(pywin32 같은 것) 없이 ctypes 로만 해요."""
import ctypes
import os
import sys
from ctypes import wintypes

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ID = 'Dearest.BojeongJakeopsil'
NAME = '보정 작업실'


class GUID(ctypes.Structure):
    _fields_ = [('d1', ctypes.c_uint32), ('d2', ctypes.c_uint16), ('d3', ctypes.c_uint16), ('d4', ctypes.c_ubyte * 8)]

    @classmethod
    def of(cls, s):
        import uuid
        u = uuid.UUID(s)
        g = cls()
        g.d1, g.d2, g.d3 = u.fields[0], u.fields[1], u.fields[2]
        g.d4[:] = list(u.bytes[8:])
        return g


class PROPERTYKEY(ctypes.Structure):
    _fields_ = [('fmtid', GUID), ('pid', wintypes.DWORD)]


class PROPVARIANT(ctypes.Structure):
    _fields_ = [('vt', ctypes.c_ushort), ('r1', ctypes.c_ushort), ('r2', ctypes.c_ushort), ('r3', ctypes.c_ushort),
                ('pwsz', ctypes.c_wchar_p), ('pad', ctypes.c_void_p)]


IID_IPropertyStore = GUID.of('886d8eeb-8cf2-4446-8d02-cdba1dbdcf99')
_FMT = '9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3'           # PKEY_AppUserModel_*
PKEY_RelaunchCommand = PROPERTYKEY(GUID.of(_FMT), 2)
PKEY_RelaunchIcon = PROPERTYKEY(GUID.of(_FMT), 3)
PKEY_RelaunchName = PROPERTYKEY(GUID.of(_FMT), 4)
PKEY_ID = PROPERTYKEY(GUID.of(_FMT), 5)
VT_LPWSTR = 31


def _pythonw():
    exe = sys.executable
    d, f = os.path.split(exe)
    if f.lower() == 'python.exe' and os.path.exists(os.path.join(d, 'pythonw.exe')):
        return os.path.join(d, 'pythonw.exe')
    return exe


def relaunch_command():
    return f'"{_pythonw()}" "{os.path.join(HERE, "app.py")}"'


def set_process_id():
    """프로세스 앱 ID (창을 만들기 전에)"""
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(APP_ID))


def tag_window(hwnd):
    """창에 앱 ID·다시 실행 명령·아이콘·이름 붙이기. 성공하면 True."""
    ole32 = ctypes.windll.ole32
    ole32.CoInitialize(None)
    shell32 = ctypes.windll.shell32
    shell32.SHGetPropertyStoreForWindow.argtypes = [wintypes.HWND, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    shell32.SHGetPropertyStoreForWindow.restype = ctypes.c_long
    ps = ctypes.c_void_p()
    hr = shell32.SHGetPropertyStoreForWindow(wintypes.HWND(hwnd), ctypes.byref(IID_IPropertyStore), ctypes.byref(ps))
    if hr != 0 or not ps.value:
        raise OSError(f'SHGetPropertyStoreForWindow 실패 0x{hr & 0xffffffff:08x}')
    vtbl = ctypes.cast(ctypes.cast(ps, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    SetValue = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(PROPERTYKEY), ctypes.POINTER(PROPVARIANT))(vtbl[6])
    Commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
    Release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
    ico = os.path.join(HERE, 'icon.ico')
    keep = []
    try:
        # 다시 실행 정보 먼저, 앱 ID 는 마지막에 (윈도우 문서 권장 순서)
        for key, val in ((PKEY_RelaunchCommand, relaunch_command()),
                         (PKEY_RelaunchName, NAME),
                         (PKEY_RelaunchIcon, ico + ',0'),
                         (PKEY_ID, APP_ID)):
            pv = PROPVARIANT(); pv.vt = VT_LPWSTR; pv.pwsz = val
            keep.append(pv)
            hr = SetValue(ps, ctypes.byref(key), ctypes.byref(pv))
            if hr != 0:
                raise OSError(f'SetValue 실패 0x{hr & 0xffffffff:08x}')
        Commit(ps)
    finally:
        Release(ps)
    return True
