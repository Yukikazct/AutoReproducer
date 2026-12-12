"""Check error reporting by the installed application without exhausting real hardware."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from smoke import check, clean_environment


def installed_runner(package, root):
    env = clean_environment(root)
    env.update(PATH=str(package / 'git/cmd') + ';' + str(package / 'python') + ';' + env['PATH'],
               AUTOREPRO_DATA_ROOT=str(root / 'data'), AUTOREPRO_DEPS_ROOT=str(root / 'deps'),
               PIP_CACHE_DIR=str(root / 'pip-cache'))
    app = package / 'app'
    cli = [package / 'python/python.exe', '-I', '-B', '-X', 'utf8', app / 'scripts/reproduce_repository.py']

    def run(args, overrides, name):
        data = Path(overrides['AUTOREPRO_DATA_ROOT']) if 'AUTOREPRO_DATA_ROOT' in overrides else Path(env['AUTOREPRO_DATA_ROOT'])
        previous = set(data.glob('runs/*/result.json'))
        with (root / (name + '.log')).open('wb') as log:
            done = subprocess.run([*cli, *args], cwd=app, env={**env, **overrides}, stdout=log,
                                  stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=600)
        result, = set(data.glob('runs/*/result.json')) - previous
        return done.returncode, json.loads(result.read_text('utf-8'))

    return run


def verify_download_failure(run, root):
    # Exercise the real fetch path on a cache miss. MinGit rejects HTTPS
    # before connecting, and only this child inherits the protocol restriction.
    trace = root / 'blocked-fetch.jsonl'
    rc, result = run(['--profile', 'neural_ode_spiral', '--prepare-only'],
                     {'AUTOREPRO_DATA_ROOT': str(root / 'empty-source-cache'), 'GIT_ALLOW_PROTOCOL': 'file',
                      'GIT_CONFIG_NOSYSTEM': '1', 'GIT_TRACE2_EVENT': str(trace), 'LC_ALL': 'C'}, 'blocked-fetch')
    events = [json.loads(line) for line in trace.read_text('utf-8').splitlines()]
    check(any(e['event'] == 'start' and e['argv'][1:2] == ['clone'] for e in events)
          and any(e['event'] == 'error' and "transport 'https' not allowed" in e['msg'] for e in events),
          'The bundled Git did not attempt and reject the HTTPS download')
    error = result['error']
    validation, execution = result['data']['validation'], result['data']['execution']
    check(rc != 0 and result['state'] == 'ERROR' and '固定仓库下载失败' in error
          and error in (root / 'blocked-fetch.log').read_text('utf-8')
          and validation['failure_phase'] == 'prepare_repository' and validation['result_level'] == 'failed'
          and execution['executed'] is False and execution['success'] is False,
          'A failed author download must show the reason and stop before training')
    return {'download_transport': 'git_https_blocked', 'download_status': 'rejected_before_training',
            'download_reason': error}


def verify(package, root):
    run = installed_runner(package, root)
    download = verify_download_failure(run, root)
    rc, gpu = run(['--profile', 'siren_camera_quick', '--assess-resources', '--resource-probe', '--offline'],
                  {'CUDA_VISIBLE_DEVICES': '-1'}, 'gpu-masked')
    assessment = gpu['data']['resource_assessment']
    check(rc == 0 and assessment['recommendation']['status'] == 'unavailable' and
          assessment['probe']['status'] == 'skipped' and not gpu['data'].get('execution', {}).get('executed'),
          'No visible GPU must produce an unavailable recommendation and no training')
    prep, _ = run(['--profile', 'neural_ode_spiral', '--prepare-only'], {}, 'prepare-source')
    check(prep == 0, 'Source preparation failed before the disk capacity test')
    # Ask for more free space than the actual volume can hold. Leave the volume untouched.
    limit = str(shutil.disk_usage(root).total // 1024**3 + 2)
    rc, disk = run(['--profile', 'neural_ode_spiral', '--prepare-environment'],
                   {'AUTOREPRO_DEPS_MIN_FREE_GB': limit}, 'disk-reserve')
    check(rc != 0 and '磁盘空间不足' in str(disk['error']) and
          not any(s.get('kind') == 'train' and s.get('executed')
                  for s in disk['data'].get('execution', {}).get('steps', [])),
          'Insufficient free space must stop preparation and return the disk diagnosis')
    receipt = {**download, 'gpu_visibility': 'masked', 'gpu_status': assessment['recommendation']['status'],
               'gpu_reason': assessment['recommendation']['reason'], 'disk_reserve_gib': int(limit),
               'disk_status': 'rejected_before_training', 'disk_reason': str(disk['error'])}
    (root / 'windows-resource-failures.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Blocked download, masked GPU and insufficient disk reserve verified.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path, help='Installed package directory')
    parser.add_argument('--work', required=True, type=Path)
    args = parser.parse_args()
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        parser.error('--work must point to an empty directory')
    verify(args.package.resolve(), root)
