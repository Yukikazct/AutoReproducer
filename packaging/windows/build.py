"""Build the offline x64 per-user installer with Python 3.11+ on Windows."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
APP = REPO / 'AutoReproducer'
COMPONENTS = {
    'python': ('https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg',
               '0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8'),
    'git': ('https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2/MinGit-2.56.1.2-64-bit.zip',
            'e9a9cad9be796c049d2bf709aadb728d85615011675b8e0c67548bda66f30d28'),
    'nsis': ('https://downloads.sourceforge.net/project/nsis/NSIS%203/3.11/nsis-3.11.zip',
             'c7d27f780ddb6cffb4730138cd1591e841f4b7edb155856901cdf5f214394fa1'),
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(cache, url, expected):
    target = cache / url.rsplit('/', 1)[-1]
    if target.is_file() and sha256(target) == expected:
        return target
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as output:
        pending = Path(output.name)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, pending.open('wb') as stream:
            shutil.copyfileobj(response, stream)
        if sha256(pending) != expected:
            raise RuntimeError(f'Download checksum mismatch for {target.name}')
        pending.replace(target)
        return target
    finally:
        pending.unlink(missing_ok=True)


def extract(archive, dest, prefix=''):
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            if item.is_dir() or not item.filename.startswith(prefix):
                continue
            path = (dest / item.filename[len(prefix):]).resolve()
            if not path.is_relative_to(dest):
                raise ValueError('Invalid component archive path')
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as content, path.open('wb') as output:
                shutil.copyfileobj(content, output)


def runtime_file(name):
    path = PurePosixPath(name)
    if name in {'app.py', 'requirements.txt', '.streamlit/config.toml',
                'references/paperbench/aggregate-final.json', 'samples/paper/minimal_linear_regression.pdf'}:
        return True
    if path.parts[0] in {'src', 'scripts', 'frontend'} and path.suffix in {'.py', '.css', '.png'}:
        return True
    if path.parts[:2] == ('assets', 'fonts') and path.suffix in {'.ttf', '.md', '.txt'}:
        return True
    return (path.parts[:3] == ('references', 'paperbench', 'submissions') and
            len(path.parts) == 6 and path.parts[4] == 'submission' and
            path.name in {'requirements.txt', 'reproduce.sh'})


def copy_application(target):
    names = subprocess.check_output(['git', '-C', str(APP), 'ls-files', '-z'], encoding='utf-8')
    for name in filter(None, names.split('\0')):
        if runtime_file(name):
            output = target / name
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(APP / name, output)
    shutil.copyfile(REPO / 'LICENSE', target / 'LICENSE')
    shutil.copyfile(HERE / 'THIRD-PARTY.md', target / 'THIRD-PARTY.md')
    shutil.copyfile(HERE / 'desktop.py', target / 'desktop.py')


def build(output, cache, version):
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    archives = {name: download(cache, *component) for name, component in COMPONENTS.items()}
    with tempfile.TemporaryDirectory(prefix='ar-win-', dir=output, ignore_cleanup_errors=True) as build_dir:
        work = Path(build_dir)
        payload = work / 'payload'
        runtime = payload / 'python'
        copy_application(payload / 'app')
        extract(archives['python'], runtime, 'tools/')
        extract(archives['git'], payload / 'git')
        extract(archives['nsis'], work / 'nsis', 'nsis-3.11/')
        py = runtime / 'python.exe'
        pip = [py, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check']
        wheelhouse = cache / 'wheels'
        subprocess.run([*pip, 'download', '--index-url', 'https://pypi.org/simple', '--only-binary=:all:',
                        '--require-hashes', '-r', HERE / 'requirements-win312.lock', '-d', wheelhouse], check=True)
        subprocess.run([*pip, 'install', '--no-index', '--find-links', wheelhouse, '--no-compile',
                        '--require-hashes', '-r', HERE / 'requirements-win312.lock'], check=True)
        # The CPython NuGet has its own older VC runtime. Keep both the interpreter
        # and child-venv launcher next to the matching, unmodified CRT DLLs.
        for name in ('vcruntime140.dll', 'vcruntime140_1.dll'):
            shutil.copyfile(runtime / 'Scripts' / name, runtime / name)
        subprocess.run([*pip, 'check'], check=True)
        report = work / 'app-requirements.json'
        subprocess.run([*pip, 'install', '--dry-run', '--no-index', '--find-links', wheelhouse,
                        '--report', report, '-r', APP / 'requirements.txt'], check=True)
        if json.loads(report.read_text('utf-8'))['install']:
            raise ValueError('Application requirements changed; refresh the Windows wheel lock.')
        csc = Path(os.environ['SystemRoot']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
        subprocess.run([csc, '/nologo', '/codepage:65001', '/target:winexe', '/platform:x64', '/optimize+',
                        '/r:System.Windows.Forms.dll', '/r:System.Drawing.dll',
                        '/out:' + str(payload / 'AutoReproducer.exe'), HERE / 'Launcher.cs'], check=True)
        manifest = {'version': version, 'commit': subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
            'components': {name: {'url': url, 'sha256': digest} for name, (url, digest) in COMPONENTS.items()},
            'wheel_lock_sha256': sha256(HERE / 'requirements-win312.lock'),
            'application_files': {p.relative_to(payload / 'app').as_posix(): sha256(p)
                                  for p in sorted((payload / 'app').rglob('*')) if p.is_file()}}
        (payload / 'VERSION.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        installer = work / 'AutoReproducerSetup.exe'
        subprocess.run([work / 'nsis/makensis.exe', '/V2', '/INPUTCHARSET', 'UTF8',
                        f'/DPRODUCT_VERSION={version}', f'/DPAYLOAD={payload}', f'/DOUTPUT={installer}',
                        HERE / 'installer.nsi'], check=True)
        installer.replace(output / installer.name)
    installer = output / 'AutoReproducerSetup.exe'
    (output / 'AutoReproducerSetup.exe.sha256').write_text(f'{sha256(installer)}  {installer.name}\n', encoding='ascii')
    print(installer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    if sys.platform != 'win32' or not re.fullmatch(r'(?:0|[1-9]\d{0,3})(?:\.(?:0|[1-9]\d{0,3})){3}', args.version):
        parser.error('Use Windows and a four-component numeric version, e.g. 0.1.0.0')
    build(args.output.resolve(), args.cache.resolve(), args.version)
