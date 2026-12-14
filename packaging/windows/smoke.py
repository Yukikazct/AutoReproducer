"""Exercise the installed binaries under an isolated user directory and system-only PATH."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def clean_environment(root):
    keep = ('SystemRoot', 'WINDIR', 'SystemDrive', 'COMSPEC', 'OS', 'ProgramFiles', 'ProgramFiles(x86)',
            'ProgramW6432', 'PROCESSOR_ARCHITECTURE', 'NUMBER_OF_PROCESSORS')
    env = {key: os.environ[key] for key in keep if key in os.environ}
    profile = root / '测试 用户'
    for folder in ('Temp', 'Local', 'Roaming'):
        (profile / folder).mkdir(parents=True, exist_ok=True)
    env.update(PATH=str(Path(env['SystemRoot']) / 'System32'), USERPROFILE=str(profile), HOME=str(profile),
               TEMP=str(profile / 'Temp'), TMP=str(profile / 'Temp'), APPDATA=str(profile / 'Roaming'),
               LOCALAPPDATA=str(profile / 'Local'), AUTOREPRO_DESKTOP_HOME=str(profile / 'Local/AutoReproducer'),
               PYTHONUTF8='1', PYTHONNOUSERSITE='1', GIT_TERMINAL_PROMPT='0')
    return env


def nsis(exe, flags, last_arg, env):
    # NSIS requires /D= and _?= to be the final, *unquoted* portion even with spaces.
    subprocess.run(f'"{exe}" {flags} {last_arg}', executable=exe, env=env, timeout=360, check=True)


def run_smoke(setup, root, registered=False, keep_install=False):
    env = clean_environment(root)
    home = Path(env['AUTOREPRO_DESKTOP_HOME'])
    install = root / '安装 路径'
    product = install / 'package'
    launcher = product / 'AutoReproducer.exe'
    py = product / 'python/python.exe'
    app = product / 'app'
    log = home / 'logs/desktop.log'
    session = home / 'desktop-session.json'
    with setup.open('rb') as stream:
        receipt = {'setup_sha256': hashlib.file_digest(stream, 'sha256').hexdigest(),
                   'registered_install': registered, 'checks': [], 'app_executed': False}

    def completed(name):
        receipt['checks'].append(name)
        print(name, flush=True)

    def uninstall(flags):
        # Run a separate copy so NSIS can delete its installed uninstaller while we wait.
        copy = root / 'smoke-uninstall.exe'
        shutil.copy2(install / 'Uninstall.exe', copy)
        nsis(copy, flags, '_?=' + str(install), env)

    def launch():
        proc = subprocess.Popen([launcher, '--no-browser'], env=env)
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f'Launcher exited {proc.returncode}. See {log} and launcher.log')
            if session.is_file():
                state = json.loads(session.read_text('utf-8'))
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(state['url'], timeout=5) as page:
                    check(page.status == 200 and b'<html' in page.read().lower(), 'Application page not served')
                return proc, state
            time.sleep(.2)
        raise TimeoutError(f'Launcher was not ready. See {log}')

    flags = '/S' if registered else '/S /PORTABLE'
    if registered:
        # Only use real per-user OS registration on a fresh CI runner.
        import winreg
        arp = r'Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoReproducer'
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, arp):
                raise RuntimeError('A registered installation exists; use the default isolated smoke mode')
        except FileNotFoundError:
            pass
    nsis(setup, flags, '/D=' + str(install), env)
    check(launcher.is_file() and (install / 'Uninstall.exe').is_file(), 'Installation failed')
    manifest = json.loads((product / 'VERSION.json').read_text('utf-8'))
    check(not (app / '.streamlit/secrets.toml').exists() and not (app / 'data').exists(),
          'Installed private configuration or application data found')
    for name, expected in manifest['application_files'].items():
        with (app / name).open('rb') as stream:
            check(hashlib.file_digest(stream, 'sha256').hexdigest() == expected, 'Installed app file mismatch: ' + name)
    if registered:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, arp) as key:
            check(Path(winreg.QueryValueEx(key, 'InstallLocation')[0]) == install, 'Uninstaller registration missing')
    completed('installed_from_exe')
    filtered = subprocess.check_output([py, '-I', '-c',
        'import shutil; print(shutil.which("python"), shutil.which("git"))'], env=env, cwd=root, text=True)
    check(filtered.strip() == 'None None', 'Test environment still provides global Python or Git')
    subprocess.run([py, '-I', '-m', 'pip', 'check'], env=env, check=True)
    subprocess.run([py, '-I', '-c',
        "import ctypes, pathlib, sys, onnxruntime; from ctypes import wintypes as w; "
        "k=ctypes.WinDLL('kernel32'); k.GetModuleHandleW.argtypes=[w.LPCWSTR]; k.GetModuleHandleW.restype=w.HMODULE; "
        "k.GetModuleFileNameW.argtypes=[w.HMODULE,w.LPWSTR,w.DWORD]; b=ctypes.create_unicode_buffer(32768); "
        "h=k.GetModuleHandleW('msvcp140.dll'); assert h and k.GetModuleFileNameW(h,b,len(b)); "
        "assert pathlib.Path(b.value).resolve().parent==pathlib.Path(sys.executable).resolve().parent, b.value"],
        env=env, check=True)
    subprocess.run([product / 'git/cmd/git.exe', '--version'], env=env, check=True)
    subprocess.run([py, '-I', '-m', 'venv', root / '子进程 venv'], env=env, check=True)
    subprocess.run([root / '子进程 venv/Scripts/python.exe', '-I', '-m', 'pip', '--version'], env=env, check=True)
    completed('bundled_git_pip_and_child_venv')
    env['AUTOREPRO_DATA_ROOT'] = str(home / 'data')
    offline_records = subprocess.check_output([py, '-I', '-c',
        "from pathlib import Path; import sys; sys.path.insert(0,str(Path.cwd())); "
        "from desktop import configure; configure(); "
        "from streamlit.testing.v1 import AppTest; from src.corpus import list_papers; "
        "s=AppTest.from_file('app.py',default_timeout=90).run(); assert not s.exception,repr(s.exception); "
        "assert list_papers(); print('APP_RENDERED')"], cwd=app, env=env, timeout=150, text=True, encoding='utf-8',
        errors='replace')
    check('APP_RENDERED' in offline_records, 'The installed application could not render widgets')
    receipt['app_executed'] = True
    completed('streamlit_application_rendered')
    blocker = socket.socket()
    proc = None
    try:
        # If another service already owns 8501 it provides the same occupied-port case.
        try:
            blocker.bind(('127.0.0.1', 8501))
            blocker.listen(1)
        except OSError:
            blocker.close()
        proc, state = launch()
        check(':8501/' not in state['url'], 'Occupied port used')
        subprocess.run([launcher, '--no-browser'], env=env, check=True, timeout=10)
        check(json.loads(session.read_text('utf-8')) == state, 'Second launch changed the service instance')
        completed('occupied_port_and_repeated_launch')
        subprocess.run([launcher, '--stop'], env=env, check=True, timeout=50)
        check(proc.wait(10) == 0 and not session.exists(), 'Stop did not release the owned service')
        with socket.socket() as probe:
            probe.settimeout(1)
            from urllib.parse import urlparse
            check(probe.connect_ex(('127.0.0.1', urlparse(state['url']).port)) != 0, 'Stopped service still listening')
        completed('owned_service_stopped')
        blocker.close()
        sentinel = home / 'data/reports/smoke.txt'
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text('保留', encoding='utf-8')
        proc, _ = launch()
        nsis(setup, flags, '/D=' + str(install), env)
        check(proc.wait(10) == 0 and sentinel.read_text('utf-8') == '保留', 'Upgrade lost data or server lock')
        proc, _ = launch()
        completed('upgrade_preserved_user_data_and_restarted')
        if not keep_install:
            uninstall('/S')
            check(proc.wait(10) == 0 and not launcher.exists() and sentinel.is_file(), 'Data retention uninstall failed')
            completed('uninstalled_kept_reports')
            nsis(setup, flags, '/D=' + str(install), env)
            uninstall('/S /PURGEDATA')
            check(not launcher.exists() and not home.exists(), 'Opt-in data removal failed')
            completed('uninstalled_and_purged_owned_data')
    finally:
        blocker.close()
        if proc and proc.poll() is None:
            if launcher.is_file():
                subprocess.run([launcher, '--stop'], env=env, timeout=55)
            proc.wait(10)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('setup', type=Path)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--registered', action='store_true', help='Use only on a clean Windows CI runner')
    parser.add_argument('--keep-install', action='store_true', help='Preserve the installation for paper acceptance')
    args = parser.parse_args()
    root = args.work.resolve() if args.work else Path(tempfile.mkdtemp(prefix='ar-smoke-'))
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        parser.error('--work must point to an empty directory')
    print('Smoke workspace:', root, flush=True)
    report = run_smoke(args.setup.resolve(), root, args.registered, args.keep_install)
    (root / 'windows-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
