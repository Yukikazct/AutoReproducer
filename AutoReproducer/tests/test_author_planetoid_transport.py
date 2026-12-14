"""Only the original Planetoid source metadata GET can repeat after a reset."""
import hashlib
import sys
from types import SimpleNamespace

import pytest

from src.experiments.author_planetoid_transport import PlanetoidProbeRetry


BASE = 'https://github.com/kimiyoung/planetoid/raw/master/data'
URL = BASE + '/ind.cora.x'


class ClientOSError(OSError):
    pass


def reset():
    error = ClientOSError(10054, 'reset')
    error.__cause__ = ConnectionResetError(10054, 'reset')
    return error


def case(tmp_path, monkeypatch, responses, *, updates=0, base=BASE, version='2.6.1',
         suffix='x', pinned=True, during_copy=False, destination='raw', caller='dataset.download()'):
    probes, writes = [], []

    def isdir(path):
        probes.append(path)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    isdir.__module__ = 'torch_geometric.io.fs'
    fs = SimpleNamespace(isdir=isdir)

    def cp(path1, path2):
        result = fs.isdir(path1)
        if during_copy:
            raise reset()
        writes.append(path2)
        return result

    fs.cp = cp

    class Planetoid:
        name = 'Cora'
        url = base
        raw_dir = 'raw'

        def download(self):
            name = 'ind.cora.' + suffix
            return fs.cp(self.url + '/' + name, destination)

    for module, value in [('torch_geometric', SimpleNamespace(__version__=version)), ('torch_geometric.io.fs', fs),
                          ('torch_geometric.datasets.planetoid', SimpleNamespace(Planetoid=Planetoid)),
                          ('aiohttp.client_exceptions', SimpleNamespace(ClientOSError=ClientOSError))]:
        monkeypatch.setitem(sys.modules, module, value)
    source = tmp_path / 'loader.py'
    source.write_text(caller, encoding='utf-8')
    sources = {source.name: hashlib.sha256(source.read_bytes()).hexdigest() if pinned else 'a' * 64}
    probe = PlanetoidProbeRetry(tmp_path, sources, lambda: updates)
    probe.install()

    def run():
        exec(compile(source.read_bytes(), str(source), 'exec'), {'dataset': Planetoid(), 'fs': fs, 'url': URL})
    return run, probe, probes, writes, isdir, fs


def test_reset_only_repeats_the_initial_identical_probe_and_never_restarts_copy(tmp_path, monkeypatch):
    run, retry, probes, writes, original, fs = case(tmp_path, monkeypatch, [reset(), False, reset()])
    run()
    assert probes == [URL, URL] and writes == ['raw']
    assert retry.record['status'] == 'probe_completed' and retry.record['optimizer_steps_at_retry'] == 0
    assert retry.record['caller_path'] == 'loader.py' and retry.record['url'] == URL
    with pytest.raises(ClientOSError):
        run()
    assert probes == [URL, URL, URL] and writes == ['raw']
    retry.close()
    assert fs.isdir is original


def test_second_reset_and_failed_copy_remain_failures(tmp_path, monkeypatch):
    run, retry, probes, writes, _, _ = case(tmp_path, monkeypatch, [reset(), reset()])
    with pytest.raises(ClientOSError):
        run()
    assert probes == [URL, URL] and not writes and retry.record['status'] == 'probe_failed'
    retry.close()
    run, retry, probes, writes, _, _ = case(tmp_path, monkeypatch, [False], during_copy=True)
    with pytest.raises(ClientOSError):
        run()
    assert probes == [URL] and not writes and retry.record is None


@pytest.mark.parametrize('options', [
    {'updates': 1}, {'pinned': False}, {'version': '2.7.0'}, {'base': 'https://different.example/data'},
    {'suffix': 'payload'}, {'destination': 'other'}, {'caller': 'fs.cp(url, "raw")'},
    {'caller': 'fs.isdir(url)'},
])
def test_other_call_paths_sources_versions_and_started_training_are_never_retried(tmp_path, monkeypatch, options):
    run, retry, probes, writes, _, _ = case(tmp_path, monkeypatch, [reset()], **options)
    with pytest.raises(ClientOSError):
        run()
    assert len(probes) == 1 and not writes and retry.record is None


@pytest.mark.parametrize('error', [TimeoutError(), ConnectionResetError(10054, 'reset'),
                                   ClientOSError(10054, 'message without reset cause'), PermissionError()])
def test_other_transport_or_validation_failures_propagate_unchanged(tmp_path, monkeypatch, error):
    run, retry, probes, writes, _, _ = case(tmp_path, monkeypatch, [error])
    with pytest.raises(type(error)) as caught:
        run()
    assert caught.value is error and probes == [URL] and not writes and retry.record is None
