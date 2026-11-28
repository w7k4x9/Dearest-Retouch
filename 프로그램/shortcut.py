"""바탕화면·시작 메뉴 바로가기 만들기 (작업 표시줄 고정용 앱 ID 포함).
설치.bat 이 실행하고, 앱이 켜질 때도 시작 메뉴 바로가기가 없으면 조용히 다시 만들어요."""
import os, sys

APP_ID = 'Dearest.BojeongJakeopsil'
NAME = '보정 작업실'
HERE = os.path.dirname(os.path.abspath(__file__))


def _pythonw():
    exe = sys.executable
    d, f = os.path.split(exe)
    if f.lower() == 'python.exe' and os.path.exists(os.path.join(d, 'pythonw.exe')):
        return os.path.join(d, 'pythonw.exe')
    return exe


def make(path):
    import pythoncom
    from win32com.shell import shell
    from win32com.propsys import propsys, pscon
    pythoncom.CoInitialize()
    link = pythoncom.CoCreateInstance(shell.CLSID_ShellLink, None, pythoncom.CLSCTX_INPROC_SERVER, shell.IID_IShellLink)
    link.SetPath(_pythonw())
    link.SetArguments(f'"{os.path.join(HERE, "app.py")}"')
    link.SetWorkingDirectory(HERE)
    link.SetIconLocation(os.path.join(HERE, 'icon.ico'), 0)
    link.SetDescription('색감 보정 · 2배 확대 · 자르기')
    store = link.QueryInterface(propsys.IID_IPropertyStore)
    store.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(APP_ID, pythoncom.VT_LPWSTR))
    store.Commit()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    link.QueryInterface(pythoncom.IID_IPersistFile).Save(path, 0)


def paths():
    from win32com.shell import shell, shellcon
    desk = shell.SHGetFolderPath(0, shellcon.CSIDL_DESKTOPDIRECTORY, None, 0)
    progs = shell.SHGetFolderPath(0, shellcon.CSIDL_PROGRAMS, None, 0)
    return os.path.join(desk, NAME + '.lnk'), os.path.join(progs, NAME + '.lnk')


def ensure(desktop=True):
    """없거나 예전 방식(앱 ID 없음)이면 새로 만들기"""
    d, s = paths()
    targets = [s] + ([d] if desktop else [])
    for p in targets:
        make(p)
    return targets


if __name__ == '__main__':
    try:
        for p in ensure(desktop=True):
            print('  만들었어요:', p)
    except Exception as e:
        print('  바로가기 만들기 실패:', e)
        sys.exit(1)
