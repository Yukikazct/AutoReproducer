"""Run the installed Neural ODE CPU experiment, export its report, then verify offline source reuse."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from smoke import check, clean_environment, nsis


def accept(setup, root):
    env = clean_environment(root)
    data = root / '实验 数据'
    install = root / '程序'
    nsis(setup, '/S /PORTABLE', '/D=' + str(install), env)
    package = install / 'package'
    py = package / 'python/python.exe'
    app = package / 'app'
    env['PATH'] = str(package / 'git/cmd') + ';' + str(package / 'python') + ';' + env['PATH']
    env['AUTOREPRO_DATA_ROOT'] = str(data)
    env['PIP_CACHE_DIR'] = str(root / 'pip-cache')
    command = [py, '-I', '-u', app / 'scripts/reproduce_repository.py', '--profile', 'neural_ode_spiral']

    def run(argv, filename):
        print('Running', filename, flush=True)
        with (root / filename).open('wb') as log:
            subprocess.run(argv, check=True, cwd=app, env=env, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, timeout=3600)

    # Before any source is available, an offline request must record failure.
    unavailable = {**env, 'AUTOREPRO_DATA_ROOT': str(root / '空缓存')}
    with (root / 'offline-unavailable.log').open('wb') as log:
        rejection = subprocess.run([*command, '--offline', '--prepare-only'], cwd=app, env=unavailable,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    check(rejection.returncode != 0, 'Missing offline source was marked successful')
    run(command, 'cpu-paper.log')
    runs = list((data / 'runs').glob('*/result.json'))
    check(len(runs) == 1, 'Expected a terminal CPU experiment')
    saved = json.loads(runs[0].read_text('utf-8'))
    result = saved['data']
    final = result['execution']['final']
    check(not saved['error'] and final['success'] and final['exit_code'] == 0
          and result['validation']['status'] == 'author_code_completed', 'Author CPU experiment failed')
    losses = [(int(step), float(loss)) for step, loss in re.findall(
        r'(?m)^Iter (\d+) \| Total Loss ([0-9.eE+-]+)', final['stdout'])]
    check(losses and losses[-1][0] == 2000 and math.isfinite(losses[-1][1]), 'Final author loss missing')
    check(result['environment_cleanup']['status'] == 'released', 'Experiment environment was not released')
    run([py, '-I', app / 'scripts/export_reproduction_report.py', '--result', runs[0],
         '--output-dir', root / '导出 报告'], 'report-export.log')
    run([*command, '--prepare-only', '--offline'], 'offline-prepare.log')
    history = subprocess.check_output([py, '-I', '-c',
        'import sys; from pathlib import Path; sys.path.insert(0,str(Path.cwd())); '
        'from frontend.history_manager import list_sessions; print(len(list_sessions()))'],
        cwd=app, env=env, text=True).strip()
    check(history.isdigit() and int(history) >= 1, 'No saved run visible to the installed history reader')
    with setup.open('rb') as stream:
        installer_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    receipt = {'setup_sha256': installer_hash, 'profile': 'neural_ode_spiral',
               'result': str(runs[0]), 'validation': result['validation']['status'],
               'author_last_iteration': losses[-1][0], 'author_final_total_loss': losses[-1][1],
               'execution_elapsed_s': result['execution_elapsed_s'], 'history_sessions': int(history),
               'environment_cleanup_status': result['environment_cleanup']['status'],
               'freed_bytes': result['environment_cleanup']['freed_bytes'],
               'exported_files': [p.name for p in (root / '导出 报告').iterdir()],
               'missing_offline_source': 'rejected', 'offline_prepare': 'completed'}
    (root / 'windows-cpu-paper.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print('CPU run, report export, and offline source preparation passed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('setup', type=Path)
    parser.add_argument('--work', required=True, type=Path)
    args = parser.parse_args()
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        parser.error('--work must point to an empty directory')
    accept(args.setup.resolve(), root)
