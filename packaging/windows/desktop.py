"""Own the installed Streamlit server and its workers in a Windows process job."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

APP = Path(__file__).resolve().parent
PACKAGE = APP.parent
sys.path.insert(0, str(APP))
from src.process_lifecycle import CREATE_SUSPENDED, ProcessJob

HOME = Path(os.environ.get('AUTOREPRO_DESKTOP_HOME') or Path(os.environ['LOCALAPPDATA']) / 'AutoReproducer')
MARKER = '.autoreproducer-desktop-v1'
STATE = HOME / 'desktop-session.json'


def configure():
    if not HOME.is_absolute() or HOME.is_symlink() or HOME.is_junction():
        raise ValueError('请选择独立的本地绝对路径保存应用数据。')
    HOME.mkdir(parents=True, exist_ok=True)
    if not any(HOME.iterdir()):
        (HOME / MARKER).write_text('AutoReproducer desktop user data\n', encoding='ascii')
    if not os.environ.get('AUTOREPRO_DATA_ROOT', '').strip():
        os.environ['AUTOREPRO_DATA_ROOT'] = str(HOME / 'data')
    os.environ['PATH'] = os.pathsep.join([str(PACKAGE / 'git/cmd'), str(PACKAGE / 'python'),
                                         str(PACKAGE / 'python/Scripts'), os.environ.get('PATH', '')])
    os.environ['PYTHONNOUSERSITE'] = '1'
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'


def serve(port, prefix):
    from src.local_llm_settings import load_local_llm_settings
    from streamlit.web.cli import main
    load_local_llm_settings(HOME)
    sys.argv = ['streamlit', 'run', str(APP / 'app.py'), '--server.address=127.0.0.1', '--server.port=' + port,
                '--server.baseUrlPath=' + prefix, '--server.headless=true', '--server.fileWatcherType=none',
                '--server.runOnSave=false', '--browser.gatherUsageStats=false']
    os.chdir(APP)
    main()


def available_port():
    for number in range(8501, 8601):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                sock.bind(('127.0.0.1', number))
            except OSError:
                continue
            return number
    raise RuntimeError('8501–8600 端口均被占用。请释放一个端口并重新启动。')


def owned_pid(job, pid):
    if type(pid) is not int or pid <= 0:
        return False
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    process = api.OpenProcess(0x1000, False, pid)
    if not process:
        return False
    try:
        inside = wintypes.BOOL()
        return bool(api.IsProcessInJob(process, job.handle, ctypes.byref(inside)) and inside.value)
    finally:
        api.CloseHandle(process)


def cancel_owned_tasks(job):
    from frontend.task_control import request_cancel, task_status
    root = Path(os.environ['AUTOREPRO_DATA_ROOT'])
    pending = []
    for pattern in ('runtime/progress_*.jsonl', 'recovery/*/runtime/progress_*.jsonl'):
        for path in root.glob(pattern):
            status = task_status(path)
            if (status.get('active') and owned_pid(job, (status.get('record') or {}).get('pid'))
                    and request_cancel(path, source='user')):
                pending.append(path)
    deadline = time.monotonic() + 20
    while pending and time.monotonic() < deadline:
        pending = [path for path in pending if task_status(path).get('active')]
        if pending:
            time.sleep(.2)


def supervise():
    configure()
    (HOME / 'logs').mkdir(exist_ok=True)
    log_path = HOME / 'logs/desktop.log'
    if log_path.exists() and log_path.stat().st_size > 5 * 1024**2:
        log_path.replace(log_path.with_suffix('.previous.log'))
    stop = threading.Event()

    def wait_for_launcher():
        sys.stdin.readline()  # An explicit stop and a closed launcher both end the job.
        stop.set()

    threading.Thread(target=wait_for_launcher, daemon=True).start()
    port = available_port()
    prefix = 'ar-' + uuid.uuid4().hex
    url = f'http://127.0.0.1:{port}/{prefix}/'
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with log_path.open('ab', buffering=0) as log:
        job = ProcessJob()
        process = None
        try:
            process = subprocess.Popen([sys.executable, '-I', '-B', str(Path(__file__).resolve()),
                'serve', str(port), prefix], cwd=APP, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, creationflags=CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW)
            try:
                job.assign(process)
            except BaseException:
                process.kill()
                process.wait()
                raise
            job.resume(process)
            deadline = time.monotonic() + 90
            ready = False
            while not stop.wait(.2):
                if process.poll() is not None:
                    raise RuntimeError(f'本地服务退出（代码 {process.returncode}），请查看 {log_path}')
                if ready:
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError(f'等待本地服务超时，请查看 {log_path}')
                try:
                    with client.open(url + '_stcore/health', timeout=1) as response:
                        ready = response.status == 200 and response.read(32).strip() == b'ok'
                except (OSError, urllib.error.URLError):
                    continue
                if ready:
                    record = {'pid': process.pid, 'url': url, 'version': json.loads(
                        (PACKAGE / 'VERSION.json').read_text('utf-8'))['version']}
                    tmp = STATE.with_suffix('.tmp')
                    tmp.write_text(json.dumps(record), encoding='utf-8')
                    tmp.replace(STATE)
                    print('READY ' + url, flush=True)
            cancel_owned_tasks(job)
        finally:
            job.close()
            if process:
                process.wait(timeout=10)
            STATE.unlink(missing_ok=True)


def purge():
    # Only this product's owned user directory, never external data/cache overrides.
    if not HOME.exists():
        return
    if (not HOME.is_absolute() or HOME == HOME.parent or HOME.is_symlink() or HOME.is_junction()
            or not (HOME / MARKER).is_file() or
            (HOME / MARKER).read_text('ascii') != 'AutoReproducer desktop user data\n'):
        raise ValueError('没有找到本应用创建的数据目录标识；保留现有目录。')
    shutil.rmtree(HOME)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    if sys.argv[1:] == ['purge']:
        purge()
    elif sys.argv[1:2] == ['serve']:
        serve(*sys.argv[2:])
    else:
        try:
            supervise()
        except Exception as exc:
            print('ERROR ' + str(exc), flush=True)
            raise
