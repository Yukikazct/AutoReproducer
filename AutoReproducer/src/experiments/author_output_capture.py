"""Observe author text outputs without altering tracked examples.

Only direct calls from frozen author Python sources are eligible. The observer
preserves the original prefix and redirects subsequent accesses to a run-local
copy. Append receipts expose only new bytes. A proven terminal JSON dump
receives a separate replacement receipt with both original and new hashes.
"""
import ast
import builtins
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import uuid


_LIMIT = 2 * 1024 * 1024
_SUFFIXES = {'.txt', '.log', '.csv', '.jsonl'}
_active_capture = None
_audit_installed = False


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _io_path(path):
    """Keep logical receipt paths portable; use extended paths only for I/O."""
    value = os.path.abspath(os.fspath(path))
    if os.name == 'nt' and not value.startswith('\\\\?\\'):
        value = '\\\\?\\UNC\\' + value[2:] if value.startswith('\\\\') else '\\\\?\\' + value
    return Path(value)


def _observe_json_open(event, args):
    capture = _active_capture
    if capture is None or event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    name = os.fsdecode(args[0])
    if name.lower().endswith('.json') or os.path.islink(name):
        path = Path(os.path.realpath(name))
        if os.name == 'nt' and str(path).startswith('\\\\?\\'):
            name = str(path)[4:]
            path = Path('\\\\' + name[4:] if name.startswith('UNC\\') else name)
        relative = capture.tracked_json.get(path)
        if relative is not None:
            if relative in capture.files and capture.files[relative].get('kind') == 'json_replacement':
                raise RuntimeError('Original JSON output accessed outside the author output mirror: ' + relative)
            if args[2] & (os.O_WRONLY | os.O_RDWR) != os.O_WRONLY:
                capture.read_inputs.add(relative)


def _json_dump_writer(frame, source, destination):
    """Bind the actual destination to the author's output directory and JSON writer."""
    for node in ast.walk(ast.parse(source)):
        if (not isinstance(node, ast.With) or node.lineno != frame.f_lineno or len(node.items) != 1
                or len(node.body) != 1 or not isinstance(node.body[0], ast.Expr)):
            continue
        item, call = node.items[0], node.body[0].value
        opening = item.context_expr
        if not (isinstance(opening, ast.Call) and isinstance(opening.func, ast.Name)
                and opening.func.id == 'open' and opening.args):
            continue
        filename = opening.args[0]
        if (not isinstance(filename, ast.Call) or not isinstance(filename.func, ast.Attribute)
                or filename.func.attr != 'join' or len(filename.args) < 2 or not isinstance(filename.args[0], ast.Name)):
            continue
        directory = filename.args[0].id
        if directory not in {'out_dir', 'outdir', 'output_dir', 'result_dir', 'results_dir'}:
            continue
        output_dir = frame.f_locals.get(directory, frame.f_globals.get(directory))
        if not isinstance(output_dir, (str, os.PathLike)) or Path(output_dir).resolve() != destination.parent:
            continue
        if (isinstance(item.optional_vars, ast.Name)
                and isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == 'dump' and isinstance(call.func.value, ast.Name)
                and frame.f_locals.get(call.func.value.id, frame.f_globals.get(call.func.value.id)) is json
                and len(call.args) == 2 and isinstance(call.args[1], ast.Name)
                and call.args[1].id == item.optional_vars.id):
            return True
    return False


class AppendOutputCapture:
    def __init__(self, workspace, runtime, sources, step_id, input_files=(), *, terminal_json=False):
        self.workspace = Path(workspace).resolve()
        self.runtime = Path(runtime).resolve()
        if not self.runtime.is_relative_to(self.workspace) or not step_id.replace('_', '').replace('-', '').isalnum():
            raise ValueError('Output capture requires a run-local directory and a valid step ID')
        self.sources = sources
        self.step_id = step_id
        self.inputs = set(input_files)
        self.tracked_json = {(self.workspace / name).resolve(): name for name in sources
                             if terminal_json and name.lower().endswith('.json') and name not in self.inputs}
        self.read_inputs = set()
        self.original_open = builtins.open
        self.original_io_open = io.open
        self.json_mirrors = {}
        self.files = {}
        self.handles = []
        self.attempt_id = uuid.uuid4().hex

    def install(self):
        global _active_capture, _audit_installed
        if self.tracked_json:
            if not _audit_installed:
                sys.addaudithook(_observe_json_open)
                _audit_installed = True
            _active_capture = self
            io.open = self.io_open
        builtins.open = self.open

    def close(self):
        global _active_capture
        if _active_capture is self:
            _active_capture = None
            io.open = self.original_io_open
        builtins.open = self.original_open

    def io_open(self, file, mode='r', *args, **kwargs):
        if self.json_mirrors and mode in ('r', 'rt', 'rb') and isinstance(file, (str, bytes, os.PathLike)):
            file = self.json_mirrors.get(Path(os.fsdecode(file)).resolve(), file)
        return self.original_io_open(file, mode, *args, **kwargs)

    def open(self, file, mode='r', *args, **kwargs):
        if not isinstance(file, (str, bytes, os.PathLike)) or kwargs.get('opener') is not None:
            return self.original_open(file, mode, *args, **kwargs)
        try:
            path = Path(os.fsdecode(file)).absolute()
            resolved = path.resolve()
            relative = resolved.relative_to(self.workspace).as_posix()
            tracked_json = resolved in self.tracked_json
            if ((resolved.suffix.lower() not in _SUFFIXES and not tracked_json) or '.git' in resolved.parts
                    or relative in self.inputs or resolved.is_relative_to(self.runtime)):
                return self.original_open(file, mode, *args, **kwargs)
            if any(_io_path(parent).is_symlink() or (_io_path(parent).exists()
                       and getattr(_io_path(parent).lstat(), 'st_file_attributes', 0) & 0x400)
                   for parent in (path, *path.parents) if parent != self.workspace):
                return self.original_open(file, mode, *args, **kwargs)
            if relative in self.files:
                record = self.files[relative]
                if record.get('kind') == 'json_replacement' and mode not in ('r', 'rt', 'rb'):
                    raise RuntimeError('Repeated writes to a tracked JSON output are unsupported: ' + relative)
                return self._redirect(record, mode, args, kwargs)
            replace_json = tracked_json and mode in ('w', 'wt') and relative not in self.read_inputs
            if (not isinstance(mode, str) or (not replace_json and (tracked_json or 'a' not in mode))
                    or len(self.files) >= 16):
                return self.original_open(file, mode, *args, **kwargs)
            frame = sys._getframe(1)
            caller = Path(frame.f_code.co_filename).resolve()
            source = caller.relative_to(self.workspace).as_posix()
            author_source = _io_path(caller).read_bytes()
            if self.sources.get(source) != _sha(author_source):
                return self.original_open(file, mode, *args, **kwargs)
            if replace_json and not _json_dump_writer(frame, author_source, resolved):
                return self.original_open(file, mode, *args, **kwargs)
            physical = _io_path(path)
            if physical.exists() and (not physical.is_file() or physical.stat().st_size > _LIMIT):
                return self.original_open(file, mode, *args, **kwargs)
            prefix = physical.read_bytes() if physical.exists() else b''
            # A tracked text file is preserved byte-for-byte; source changes
            # remain visible to the regular frozen-input verification.
            if relative in self.sources and self.sources[relative] != _sha(prefix):
                return self.original_open(file, mode, *args, **kwargs)
            directory = self.runtime / 'output_logs' / self.step_id / self.attempt_id
            _io_path(directory).mkdir(parents=True, exist_ok=True)
            mirror = directory / (_sha(relative.encode())[:24] + path.suffix)
            with self.original_open(_io_path(mirror), 'xb') as stream:
                if not replace_json:
                    stream.write(prefix)
            record = {'path': relative, 'source_path': source, 'source_sha256': self.sources[source],
                'source_line': frame.f_lineno, 'step_id': self.step_id,
                'captured_path': mirror.relative_to(self.workspace).as_posix(),
                'redirected': relative in self.sources,
                'original_bytes': len(prefix), 'original_sha256': _sha(prefix)}
            self.files[relative] = record
            if replace_json:
                record['kind'] = 'json_replacement'
                self.json_mirrors[resolved] = _io_path(mirror)
            return self._redirect(record, mode, args, kwargs)
        except (OSError, ValueError, TypeError):
            # Observation cannot suppress the author's normal file error.
            return self.original_open(file, mode, *args, **kwargs)

    def _redirect(self, record, mode, args, kwargs):
        handle = self.original_open(_io_path(self.workspace / (record['captured_path'] if record['redirected'] else record['path'])),
                                    mode, *args, **kwargs)
        self.handles.append(handle)
        return handle

    def finish(self):
        for handle in self.handles:
            if not handle.closed:
                handle.flush()
        records = []
        for record in self.files.values():
            path = _io_path(self.workspace / record['captured_path'])
            if not record['redirected']:
                original = _io_path(self.workspace / record['path'])
                if not original.is_file() or original.stat().st_size > _LIMIT:
                    continue
                with self.original_open(path, 'wb') as stream:
                    stream.write(original.read_bytes())
            if path.stat().st_size > _LIMIT:
                continue
            raw = path.read_bytes()
            if record.get('kind') == 'json_replacement':
                # The mirror was opened with 'w' and never inherited any old bytes.
                json.loads(raw)
                records.append({**record, 'captured_sha256': _sha(raw), 'captured_bytes': len(raw)})
                continue
            offset = record['original_bytes']
            if len(raw) < offset or _sha(raw[:offset]) != record['original_sha256']:
                continue  # A rewritten log cannot be confused with new append output.
            suffix = raw[offset:]
            if not suffix:
                continue
            records.append({**record, 'captured_sha256': _sha(raw), 'captured_bytes': len(raw),
                'appended_sha256': _sha(suffix), 'appended_bytes': len(suffix)})
        return records
