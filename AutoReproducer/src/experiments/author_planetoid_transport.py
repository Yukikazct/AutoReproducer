"""Retry a reset during PyG's read-only HTTP source probe, inside the original process."""
import errno
import hashlib
import sys
from threading import Lock
from pathlib import Path


_BASE = 'https://github.com/kimiyoung/planetoid/raw/master/data'
_RAW_SUFFIXES = ('x', 'tx', 'allx', 'y', 'ty', 'ally', 'graph', 'test.index')


def _connection_reset(error):
    client = sys.modules.get('aiohttp.client_exceptions')
    cause = error.__cause__
    return (type(error) is getattr(client, 'ClientOSError', None)
            and isinstance(cause, ConnectionResetError)
            and cause.errno in {errno.ECONNRESET, 10054}
            and error.errno in {errno.ECONNRESET, 10054})


class PlanetoidProbeRetry:
    def __init__(self, workspace, sources, update_count):
        self.workspace, self.sources, self.update_count = workspace, sources, update_count
        self.fs = self.original = self.wrapper = None
        self.record = None
        self.lock = Lock()

    def install(self):
        # Do not import an optional framework or alter its import order.
        fs = sys.modules.get('torch_geometric.io.fs')
        version = getattr(sys.modules.get('torch_geometric'), '__version__', None)
        if (version != '2.6.1' or self.fs is not None
                or getattr(getattr(fs, 'isdir', None), '__module__', None) != 'torch_geometric.io.fs'):
            return
        self.fs, self.original = fs, fs.isdir

        def observed(path):
            try:
                return self.original(path)
            except OSError as error:
                if self.record is not None or self.update_count() != 0 or not _connection_reset(error):
                    raise
                evidence = self._source_probe(path, sys._getframe(1))
                if evidence is None:
                    raise
                with self.lock:
                    if self.record is not None or self.update_count() != 0:
                        raise
                    self.record = {**evidence, 'kind': 'pyg_planetoid_source_probe_reset',
                                   'optimizer_steps_at_retry': 0, 'status': 'retrying'}
                print('Retrying original PyG Planetoid source probe after a connection reset: ' + path,
                      file=sys.stderr, flush=True)
                try:
                    answer = self.original(path)
                except BaseException:
                    self.record['status'] = 'probe_failed'
                    raise
                self.record['status'] = 'probe_completed'
                return answer

        self.wrapper = observed
        fs.isdir = observed

    def _source_probe(self, path, frame):
        # fs.cp checks the remote source before opening a destination. A reset
        # whilst copying bytes, processing data or doing training never enters here.
        download = frame.f_back
        cls = getattr(sys.modules.get('torch_geometric.datasets.planetoid'), 'Planetoid', None)
        if (not isinstance(path, str) or frame.f_code is not getattr(self.fs.cp, '__code__', None)
                or frame.f_locals.get('path1') != path or cls is None or download is None
                or download.f_code is not getattr(cls.download, '__code__', None)):
            return None
        dataset = download.f_locals.get('self')
        if type(dataset) is not cls or dataset.url != _BASE:
            return None
        name, filename = str(dataset.name).lower(), download.f_locals.get('name')
        if (name not in ('cora', 'citeseer', 'pubmed') or filename not in
                {'ind.' + name + '.' + suffix for suffix in _RAW_SUFFIXES}
                or path != _BASE + '/' + filename or frame.f_locals.get('path2') != dataset.raw_dir):
            return None
        cursor = download.f_back
        while cursor:
            try:
                source = Path(cursor.f_code.co_filename).resolve()
                relative = source.relative_to(self.workspace).as_posix()
            except (OSError, ValueError):
                cursor = cursor.f_back
                continue
            expected = self.sources.get(relative)
            if not expected or not source.is_file():
                return None
            try:
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
            except OSError:
                return None
            if digest != expected:
                return None
            return {'caller_path': relative, 'caller_line': cursor.f_lineno, 'caller_sha256': expected,
                    'url': path, 'dataset': name, 'pyg_version': '2.6.1'}
        return None

    def close(self):
        if self.fs is not None and self.fs.isdir is self.wrapper:
            self.fs.isdir = self.original
