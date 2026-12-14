"""Best-effort retention of one owned pip verbose log before scratch cleanup."""
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile

from src.safety.paths import filesystem_path, is_link, workspace_path


MAX_INSTALL_LOG_BYTES = 8 * 1024 * 1024
MAX_SOURCE_READ_BYTES = 32 * 1024 * 1024
_TRUNCATED = b'\n[... sanitized pip log truncated; middle omitted ...]\n'
_SOURCE_OMITTED = '\n[... pip source log exceeded read limit; middle and boundary lines omitted ...]\n'


def _checked_root(value):
    root = Path(value).absolute()
    if any(is_link(part) for part in (root, *root.parents)):
        raise ValueError('linked evidence root')
    return workspace_path(root, '.', 'pip evidence root')


def archive_install_log(work_root, evidence_root, installation_id, status, *, redact,
                        max_bytes=MAX_INSTALL_LOG_BYTES, max_source_bytes=MAX_SOURCE_READ_BYTES):
    """Archive only ``pip-progress.log``; never propagate a storage failure.

    Hashes and sizes describe sanitized UTF-8 bytes. ``source_bytes`` records
    the original size without storing an unsanitized digest or source path.
    Each archive gets a fresh directory, so repeated ids cannot replace evidence.
    """
    receipt = {'status': 'failed', 'installation_id': '',
               'installation_status': status if status in {'success', 'error', 'timeout', 'cancelled'} else 'error',
               'complete': False, 'truncated': False}
    stage = 'source'
    staging = None
    try:
        if not isinstance(installation_id, str) or not re.fullmatch(r'[a-f0-9]{32}', installation_id):
            receipt['reason'] = 'invalid_installation_id'
            return receipt
        receipt['installation_id'] = installation_id
        if (type(max_bytes) is not int or max_bytes <= len(_TRUNCATED) + 8
                or type(max_source_bytes) is not int or max_source_bytes < 8):
            receipt['reason'] = 'invalid_size_limit'
            return receipt
        source = workspace_path(_checked_root(work_root), 'pip-progress.log',
                                'pip evidence source', must_exist=True)
        before = source.stat()
        if not stat.S_ISREG(before.st_mode):
            receipt['reason'] = 'source_not_regular'
            return receipt
        # Recheck the opened file as well as the path, without following a
        # linked final component on hosts that support O_NOFOLLOW.
        flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
        descriptor = os.open(filesystem_path(source), flags)
        with os.fdopen(descriptor, 'rb') as stream:
            opened = os.fstat(stream.fileno())
            if (not stat.S_ISREG(opened.st_mode)
                    or (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino)):
                receipt['reason'] = 'source_changed'
                return receipt
            incomplete_source = opened.st_size > max_source_bytes
            if incomplete_source:
                half = max_source_bytes // 2
                head = stream.read(half)
                stream.seek(-(max_source_bytes - half), os.SEEK_END)
                tail = stream.read(max_source_bytes - half)
                source_read_bytes = len(head) + len(tail)
                # Never pass a cut URL/header/token line to the redactor: a
                # fragment could hide the credential prefix it needs to see.
                head = head.rpartition(b'\n')[0] + b'\n' if b'\n' in head else b''
                tail = tail.partition(b'\n')[2]
                sanitized = (redact(head.decode('utf-8', 'replace')) + _SOURCE_OMITTED
                             + redact(tail.decode('utf-8', 'replace'))).encode('utf-8')
            else:
                raw = stream.read(max_source_bytes + 1)
                source_read_bytes = len(raw)
                sanitized = redact(raw.decode('utf-8', 'replace')).encode('utf-8')
            if os.fstat(stream.fileno()).st_size != opened.st_size:
                receipt['reason'] = 'source_changed'
                return receipt
        # Output selection always follows sanitization. Source reading has its
        # own fixed bound and explicitly cannot claim completeness above it.
        receipt.update(source_bytes=opened.st_size, source_read_bytes=source_read_bytes,
                       sanitized_bytes=len(sanitized), sanitized_bytes_complete=not incomplete_source,
                       incomplete_source=incomplete_source, max_bytes=max_bytes,
                       max_source_bytes=max_source_bytes)
        truncated = incomplete_source or len(sanitized) > max_bytes
        stored = sanitized
        if len(sanitized) > max_bytes:
            available = max_bytes - len(_TRUNCATED)
            head = sanitized[:available // 2].decode('utf-8', 'ignore').encode('utf-8')
            tail = sanitized[-(available - available // 2):].decode('utf-8', 'ignore').encode('utf-8')
            stored = head + _TRUNCATED + tail
        stage = 'destination'
        root = _checked_root(evidence_root)
        root.mkdir(parents=True, exist_ok=True)
        root = workspace_path(root, '.', 'pip evidence directory', must_exist=True)
        folder = Path(tempfile.mkdtemp(prefix=f'install-{installation_id}-', dir=filesystem_path(root)))
        folder = workspace_path(root, folder.name, 'pip evidence attempt', must_exist=True)
        final = workspace_path(folder, 'pip.log', 'pip evidence log')
        staging = workspace_path(folder, '.pip.log.tmp', 'pip evidence staging')
        with open(filesystem_path(staging), 'xb') as stream:
            stream.write(stored)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(filesystem_path(staging), filesystem_path(final))
        staging = None
        receipt.update(status='retained', path=str(final),
                       relative_path=final.relative_to(root).as_posix(),
                       sha256=hashlib.sha256(stored).hexdigest(), stored_bytes=len(stored),
                       truncated=truncated, complete=not truncated)
    except FileNotFoundError:
        receipt.update(status='missing' if stage == 'source' else 'failed',
                       reason='source_missing' if stage == 'source' else 'destination_unavailable')
    except ValueError:
        receipt['reason'] = 'unsafe_source_path' if stage == 'source' else 'unsafe_destination_path'
    except Exception:
        # Exception messages may include private URLs or paths. A stable code
        # preserves the evidence failure without copying those values to JSON.
        receipt['reason'] = 'source_unreadable' if stage == 'source' else 'destination_unavailable'
    finally:
        if staging is not None:
            try:
                staging.unlink(missing_ok=True)
            except OSError:
                pass
    return receipt
