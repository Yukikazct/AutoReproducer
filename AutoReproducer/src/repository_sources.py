"""Verified Git snapshot export and revision resolution shared by repository flows."""
import hashlib
import io
import json
import re
import shutil
import stat
import subprocess
import tarfile
import time
import uuid
from urllib.parse import urljoin, urlsplit
from pathlib import Path

from filelock import FileLock

from src.repository_archive import validated_archive
from src.safety.paths import workspace_path


def spec_digest(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _git(repo, *args, timeout=30, binary=False):
    command = ["git", "-C", str(repo)]
    if args and args[0] == "archive":
        # Export the same committed source bytes on every host. User checkout
        # defaults must not alter the immutable archive or its evidence hashes.
        command += ["-c", "core.autocrlf=false", "-c", "core.eol=lf"]
    result = subprocess.run([*command, *args], capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace").strip()[-1000:])
    return result.stdout if binary else result.stdout.decode("utf-8", "replace").strip()


def _canonical_url(url):
    return url.rstrip("/").removesuffix(".git").lower()


def _verified_repository_archive(source, url, revision):
    origin = _git(source, "remote", "get-url", "origin")
    commit = _git(source, "rev-parse", "--verify", f"{revision}^{{commit}}")
    if _canonical_url(origin) != _canonical_url(url) or commit != revision:
        raise RuntimeError("仓库缓存来源或固定版本校验失败")
    # rev-parse can succeed even when a referenced tree/blob is missing. Read
    # the committed archive before selecting a cache so online preparation can
    # recover broken objects rather than failing later in a new workspace.
    return _git(source, "archive", "--format=tar", revision, binary=True)


def _discard_temporary_repository(source, parent):
    source, parent = Path(source), Path(parent).resolve()
    resolved = source.resolve()
    if resolved.parent != parent or not source.name.startswith(".fetch-"):
        raise ValueError("临时仓库清理路径超出固定缓存目录")

    def clear_read_only(operation, filename, error_info):
        error = error_info[1]
        path = Path(filename)
        if not isinstance(error, PermissionError) or not path.resolve().is_relative_to(resolved):
            raise error
        # Git marks pack/index files read-only on Windows. Only the checked
        # temporary tree is writable here; cached author trees stay untouched.
        path.chmod(path.stat().st_mode | stat.S_IWRITE)
        operation(filename)

    if source.exists():
        shutil.rmtree(source, onerror=clear_read_only)


def _transient_git_error(error):
    if isinstance(error, subprocess.TimeoutExpired):
        return True
    return bool(re.search(
        r"could not resolve host|failed to connect|connection (?:reset|timed out)|"
        r"operation timed out|remote end hung up|early eof|rpc failed|"
        r"http/?[12](?:\.[01])? (?:408|429|5\d\d)|returned error:\s*(?:408|429|5\d\d)",
        str(error), re.I))


def _fetch_repository(cache, url, revision):
    """Fetch exact author objects, then atomically publish a verified cache."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        source = cache.parent / f".fetch-{uuid.uuid4().hex}"
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", "--single-branch", url, str(source)],
                capture_output=True, timeout=300)
            if result.returncode:
                raise RuntimeError(result.stderr.decode("utf-8", "replace")[-1000:])
            _git(source, "fetch", "--depth", "1", "origin", revision, timeout=120)
            _git(source, "checkout", "--detach", revision)
            if _git(source, "rev-parse", "HEAD") != revision:
                raise RuntimeError("固定仓库版本校验失败，停止执行")
            archive = _verified_repository_archive(source, url, revision)
            break
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            _discard_temporary_repository(source, cache.parent)
            if attempt == 3 or not _transient_git_error(error):
                raise RuntimeError(f"固定仓库下载失败；已尝试 {attempt} 次，来源或固定版本未通过核验") from None
            time.sleep(2 ** (attempt - 1))
    with FileLock(str(cache.parent / f".{revision}.prepare.lock"), timeout=30):
        if cache.exists():
            try:
                current_archive = _verified_repository_archive(cache, url, revision)
            except (OSError, subprocess.SubprocessError, RuntimeError):
                # Preserve a corrupt cache for diagnosis; never rewrite Git
                # objects in place while another preparation may use them.
                checked_cache = workspace_path(cache.parent, cache.name, "repository cache", must_exist=True)
                quarantine = workspace_path(cache.parent, f".invalid-{revision}-{uuid.uuid4().hex}", "repository cache")
                checked_cache.rename(quarantine)
            else:
                _discard_temporary_repository(source, cache.parent)
                return cache, current_archive
        try:
            source.rename(cache)
            source = cache
        except OSError:
            pass  # The verified unique tree remains usable if publication fails.
    return source, archive


def _submodule_url(parent_url, value):
    """Resolve Git-relative URLs without changing a submodule's pinned commit."""
    if not value:
        raise ValueError('子模块缺少固定来源 URL')
    if '://' not in parent_url and Path(parent_url).is_absolute():
        return str((Path(parent_url) / value).resolve()) if value.startswith('.') else value
    if value.startswith(('./', '../')):
        value = urljoin(parent_url.rstrip('/') + '/', value)
    if value.startswith('git@github.com:'):
        value = 'https://github.com/' + value.split(':', 1)[1]
    parsed = urlsplit(value)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('子模块需要公开 HTTPS 来源')
    return value


def materialize_submodules(data_root, snapshot, *, offline=False, _ancestors=()):
    """Export each committed gitlink, retaining hashes and nested source provenance."""
    identity = (snapshot['url'], snapshot['resolved_sha'])
    if identity in _ancestors or len(_ancestors) >= 8:
        raise ValueError('子模块引用循环或嵌套超过八层')
    dest, source = Path(snapshot['path']), Path(snapshot['cache_path'])
    gitlinks = []
    for record in _git(source, 'ls-tree', '-r', '-z', snapshot['resolved_sha'], binary=True).split(b'\0'):
        if not record:
            continue
        header, path = record.split(b'\t', 1)
        mode, kind, revision = header.decode('ascii').split()
        if mode == '160000' and kind == 'commit':
            gitlinks.append((path.decode('utf-8'), revision))
    if len(gitlinks) > 64:
        raise ValueError('单个仓库的子模块数量超过六十四个')
    modules = dest / '.gitmodules'
    configured = {}
    if gitlinks:
        if not modules.is_file():
            raise ValueError('固定 gitlink 缺少 .gitmodules 来源声明')
        raw = _git(source, 'config', '--file', str(modules.resolve()), '--null', '--get-regexp',
                   r'^submodule\..*\.(path|url)$', binary=True)
        for item in raw.split(b'\0'):
            if item:
                key, value = item.decode('utf-8').split('\n', 1)
                name, field = key.rsplit('.', 1)
                configured.setdefault(name, {})[field] = value
    by_path = {}
    for item in configured.values():
        if 'path' in item:
            if item['path'] in by_path:
                raise ValueError('子模块路径声明重复')
            by_path[item['path']] = item.get('url', '')
    snapshots = []
    for name, revision in gitlinks:
        target = workspace_path(dest, name, 'submodule', forbid_git=True)
        child_url = _submodule_url(snapshot['url'], by_path.get(name, ''))
        if target.exists():
            target.rmdir()  # Only a Git archive's empty gitlink placeholder is allowed.
        child = export_repository(data_root, {'repository': {'url': child_url, 'revision': revision}},
            target, offline=offline, required_files=[], include_submodules=False)
        materialize_submodules(data_root, child, offline=offline, _ancestors=(*_ancestors, identity))
        snapshots.append({'mount_path': name, **child})
        for path, sha in child['files'].items():
            qualified = f'{name}/{path}'
            if qualified in snapshot['files']:
                raise ValueError('子模块不能覆盖父仓库文件')
            snapshot['files'][qualified] = sha
        for alias in child.get('file_aliases', []):
            snapshot.setdefault('file_aliases', []).append({
                **alias, 'path': f"{name}/{alias['path']}",
                'resolved_target': f"{name}/{alias['resolved_target']}"})
    snapshot['submodules'] = snapshots
    snapshot['submodules_pending'] = False
    return snapshot


def resolve_repository_revision(data_root, url, revision=""):
    """Resolve a legacy SHA/ref request to a commit without falling back to HEAD."""
    requested = revision.strip() or "HEAD"
    if re.fullmatch(r"[a-fA-F0-9]{40}", requested):
        return requested.lower()
    if requested.startswith("-") or "\x00" in requested:
        raise ValueError("固定仓库版本无效")
    if re.fullmatch(r"[a-fA-F0-9]{7,39}", requested):
        # A server need not accept abbreviated commits. Failure is explicit;
        # FETCH_HEAD is used only after this exact request succeeds.
        parent = workspace_path(data_root, "repository_cache/resolution", "revision resolution")
        parent.mkdir(parents=True, exist_ok=True)
        source = parent / f".fetch-{uuid.uuid4().hex}"
        source.mkdir()
        try:
            _git(source, "init")
            _git(source, "fetch", "--depth", "1", url, requested, timeout=120)
            resolved = _git(source, "rev-parse", "--verify", "FETCH_HEAD^{commit}")
        finally:
            _discard_temporary_repository(source, parent)
    else:
        names = {requested, f"refs/heads/{requested}", f"refs/tags/{requested}"}
        patterns = sorted(names | {name + "^{}" for name in names})
        result = subprocess.run(["git", "ls-remote", "--exit-code", "--", url, *patterns],
                                capture_output=True, timeout=120)
        if result.returncode:
            raise RuntimeError("无法解析请求的固定仓库版本，停止获取源码")
        refs = {}
        for line in result.stdout.decode("utf-8", "replace").splitlines():
            sha, separator, name = line.partition("\t")
            if separator:
                refs[name] = sha
        candidates = {refs.get(name + "^{}", refs[name]) for name in names if name in refs}
        if len(candidates) != 1:
            raise RuntimeError("请求的仓库版本不存在或存在歧义，停止获取源码")
        resolved = candidates.pop()
    if not re.fullmatch(r"[a-f0-9]{40}", resolved):
        raise RuntimeError("无法确定完整仓库 commit，停止获取源码")
    return resolved


def export_repository(data_root, profile, destination, *, offline=False, required_files=None,
                      include_submodules=True):
    """Export the requested commit, not potentially modified cached working files."""
    root, dest = Path(data_root), Path(destination)
    request = profile["repository"]
    url, revision = request["url"], request["revision"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("仓库复现需要完整固定commit SHA")
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    cache = root / "repository_cache" / key / revision
    source = None
    for candidate in [cache]:
        if not (candidate / ".git").exists():
            continue
        try:
            archive = _verified_repository_archive(candidate, url, revision)
            source = candidate
            break
        except (OSError, subprocess.SubprocessError, RuntimeError):
            continue
    acquisition = "cached" if source is not None else "cloned"
    if source is None:
        if offline:
            raise RuntimeError("离线模式中没有来源与固定版本均可核验的仓库缓存")
        source, archive = _fetch_repository(cache, url, revision)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        # Validate the entire archive before creating any extracted files.
        members, file_sources, file_aliases = validated_archive(tar, dest)
        dest.mkdir(parents=True, exist_ok=False)
        for name, member in members.items():
            # Recheck immediately before writing; earlier entries may exist now.
            target = workspace_path(dest, name, "archive", forbid_git=True)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = tar.extractfile(members[file_sources[name]]).read()
                target.write_bytes(payload)
                files[name] = hashlib.sha256(payload).hexdigest()
        for alias in file_aliases:
            alias['target_sha256'] = files[alias['path']]
    snapshot = {"url": url, "revision": revision, "resolved_sha": revision,
            "acquisition": acquisition,
            "path": str(dest.resolve()), "cache_path": str(source.resolve()),
             "archive_sha256": hashlib.sha256(archive).hexdigest(), "files": files,
             "file_aliases": file_aliases,
             "submodules_pending": (dest / '.gitmodules').is_file(), "submodules": []}
    if include_submodules and snapshot['submodules_pending']:
        materialize_submodules(root, snapshot, offline=offline)
    for path in required_files or ():
        if not workspace_path(dest, path, "required file", forbid_git=True).is_file():
            raise RuntimeError(f"固定仓库缺少必需入口: {path}")
    return snapshot
