"""CodeExecutorAgent - 代码执行 Agent，在沙箱中运行论文代码。

对齐方案「Phase 4: 代码执行」：
- 两阶段执行：smoke test（首次运行，暴露环境问题）-> full run（完整运行）；
- 捕获标准输出、错误日志、退出码；
- 支持本地子进程与 Docker 容器；代码执行不限时，支持手动取消；
- 本地模式执行前按 env_config 依赖清单自动 pip 安装（幂等缓存 +
  独立超时 + 失败诊断），修复"EnvBuilder 给出依赖但本地执行器直接运行
  导致 ModuleNotFoundError"缺陷——复现环境与执行环境现在保持一致；
- 存储优化（对齐方案「三层存储」L0 热缓存）：
  * mock_mode=True 时跳过真实 pip 安装（mock 演示不触网、不装大包）——
    修复"Mock 流水线 EnvBuilder 注入 torch 全家桶后本地执行器真实
    pip install torch(2GB+)"导致演示卡死/污染全局环境的缺陷；
  * 真实模式依赖隔离安装到 data/deps/<依赖清单哈希>/（pip --target），
    不再装进全局 site-packages——同一依赖清单全局只装一次、多论文
    天然共享去重；执行时经 PYTHONPATH 注入该隔离目录；
- 执行前语法门：清洗后的代码必须能 compile，不通过则针对"截断/语法
  错误"再生成（限次），仍不可编译则诚实短路为"未运行"，绝不把残码
  送进沙箱——避免把"代码被截断"掩盖成沙箱里的 IndentationError；
- 信息不足时仍尝试按已知论文证据生成代码，并标为 `best_effort`；真实复现
  请求不会把模型拒答替换成与论文无关的本地演示训练。模型仍未给出代码时
  明确返回证据不足、未运行。合成兜底仅供 Mock 演示。
"""
import ast
import csv
from email.parser import Parser
import io
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import hashlib
import json
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlsplit
from src.base_agent import BaseAgent
from src.llm.llm_client import LLMClient
from src.execution_plan import RepositoryModeFallbackRejected
from src.agents.env_builder import PIP_INDEX_URL, PIP_FIND_LINKS
from src.agents.dependency_resolver import (
    find_missing_module, python_package_for, align_runtime_requirements, MODULE_TO_PYPI,
)
from src.resource_events import ResourceEventLogger
from src.project_paths import get_deps_root
from src.environment_lifecycle import active_environment, select_dependency_environment
from src.execution_artifacts import prepare_plot_runtime, collect_images, FONT_PATH
from src.storage_usage import directory_usage, docker_image_usage, disk_usage_snapshot, unmeasured_disk_usage
from src.dependency_cache import (
    cache_guard, DependencyCacheBusy, DEPENDENCY_HEALTH_PROBE, reset_managed_environment,
)
from src.runtime_platform import runtime_fingerprint
from src.dependency_management import (
    compatible_candidates, environment_paths, requirement_signature, wheel_resolution,
    choose_base, prune_cache, cache_policy, write_maintenance, directory_bytes,
)
from src.dependency_temporary import pip_temporary, reap_pip_temporary
from src.safety.paths import filesystem_path, workspace_path

LOCAL_TIMEOUT_SMOKE = 10
LOCAL_TIMEOUT_FULL = 60
DOCKER_TIMEOUT_SMOKE = 30
DOCKER_TIMEOUT_FULL = 300
DOCKER_PIP_TIMEOUT = 300
DOCKER_STARTUP_TIMEOUT = 30
EXIT_DEPENDENCY_FAILED = -7
# 本地依赖安装超时（numpy/matplotlib/torch 等大包需要更长时间）
LOCAL_PIP_TIMEOUT = 300
# Cold pinned torch wheels need time for download, extraction and the --target
# copy, including when a public primary mirror uses the official extra index.
LOCAL_CUDA_PIP_TIMEOUT = 1800
LOCAL_CPU_PIP_TIMEOUT = 1800
LOCAL_DEPENDENCY_HEALTH_TIMEOUT = 90
# 运行时缺模块自我修复上限：缺包 -> 隔离安装 -> 重跑，最多 3 轮
# （对齐 ScholarAgent coder.py 的 MAX_SELF_CORRECTIONS=3）
MAX_PIP_SELF_HEAL = 3
# 进程内依赖安装结果缓存：依赖清单文本 -> ""(已就绪) 或 失败诊断文本。
# 成功以对应目录的.ready为准；失败保留诊断，但下一次运行允许重新尝试。
_INSTALLED_DEPS: Dict[str, str] = {}
_DEFAULT_PUBLIC_PIP_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
_DEFAULT_PUBLIC_FIND_LINKS = "https://mirrors.aliyun.com/pytorch-wheels/cpu/"
_OFFICIAL_PIP_INDEX = "https://pypi.org/simple"
_PUBLIC_PIP_INDEXES = (
    _DEFAULT_PUBLIC_PIP_INDEX,
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.mirrors.ustc.edu.cn/simple/",
    _OFFICIAL_PIP_INDEX,
)


def _safe_install_diagnostic(value) -> str:
    """Keep pip errors useful without persisting URL credentials or tokens.

    URLs may carry secrets in userinfo, query strings, or path segments. Keep
    only their scheme/host (except the fixed public package-index URLs).
    Quoted credential values keep their delimiters for JSON/source evidence.
    """
    text = str(value or "")

    def safe_url(match):
        url = match.group(0)
        if url in {_DEFAULT_PUBLIC_PIP_INDEX, _DEFAULT_PUBLIC_FIND_LINKS, _OFFICIAL_PIP_INDEX}:
            return url
        try:
            parsed = urlsplit(url)
            host = parsed.hostname or "redacted-host"
            return f"{parsed.scheme}://{host}/[URL details removed]"
        except ValueError:
            return "[URL removed]"

    # pip also logs VCS/direct references, including git+ssh and file URLs.
    text = re.sub(r"[a-z][a-z0-9+.-]*://[^\s<>\"']+", safe_url, text, flags=re.I)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+:[^\s<>\"']+", "[SSH reference removed]", text)

    def redact_value(match):
        prefix, raw = match.groups()
        if raw[:1] in {'"', "'"}:
            quote = raw[0]
            return prefix + quote + '[REDACTED]' + quote
        if re.search(r'''["']\s*:\s*$''', prefix):
            # Valid JSON also permits a number, boolean or null as a secret.
            return prefix + '"[REDACTED]"'
        return prefix + '[REDACTED]'

    text = re.sub(
        r'''(?i)(\b(?:[A-Za-z0-9]+[_-])*(?:authorization|(?:access[_-]?)?token|password|api[_-]?key)["']?\s*[:=]\s*)'''
        r'''("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|'''
        r'''(?:-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)(?=\s*[,}\]])|'''
        r'''(?:Bearer|Basic)\s+(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;]+)|[^\s,;]+)''',
        redact_value, text)
    text = re.sub(r'''(?i)\b(?:Bearer|Basic)\s+(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;"']+)''', "[REDACTED authorization]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}", "[REDACTED]", text)
    return text


def _public_release_python_bound(name, version):
    """Require every non-yanked artifact in the named PyPI release to agree."""
    from http.client import HTTPException
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name
    from urllib.parse import quote
    from urllib.request import urlopen

    url = f'https://pypi.org/pypi/{quote(name, safe="")}/{quote(version, safe="")}/json'
    try:
        with urlopen(url, timeout=5) as response:
            raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            return None
        release = json.loads(raw)
        info = release['info']
        if canonicalize_name(info['name']) != name or info['version'] != version:
            return None
        bounds = {str(SpecifierSet(file.get('requires_python') or ''))
                  for file in release['urls'] if not file.get('yanked')}
        if len(bounds) == 1:
            return bounds.pop() or None
    except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def _requested_python_conflict(detail: str, requirements: str, *, release_lookup=None) -> dict | None:
    """Only trust Requires-Python evidence for an actually requested exact pin."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name
    from packaging.specifiers import InvalidSpecifier, SpecifierSet

    requested = {}
    for raw in (requirements or '').splitlines():
        try:
            item = Requirement(raw.strip())
        except InvalidRequirement:
            continue
        exact = [spec.version for spec in item.specifier if spec.operator in {'==', '==='}
                 and not spec.version.endswith('.*')]
        if len(exact) == 1:
            requested[canonicalize_name(item.name)] = exact[0]
    for match in re.finditer(
            r"(?i)Package\s+['\"]?([\w.-]+)['\"]?(?:\s*==\s*([\w.+!-]+))?"
            r"\s+requires a different Python[^\n]*", detail or ''):
        name = canonicalize_name(match.group(1))
        if name in requested and (not match.group(2) or match.group(2) == requested[name]):
            bound = re.search(r"(?i)not in\s+['\"]([^'\"]+)['\"]", match.group(0))
            try:
                if bound and str(SpecifierSet(bound.group(1))):
                    return {'package': name, 'version': requested[name],
                            'evidence': f'pip named {name} in its interpreter rejection',
                            'requires_python': bound.group(1)}
            except InvalidSpecifier:
                pass
    # Pip aggregates skipped versions across all packages, including transitive
    # dependencies. A matching version number cannot identify the package.
    if release_lookup is None:
        return None
    for name, version in requested.items():
        escaped = re.escape(version)
        missing = re.search(r'(?i)No matching distribution found for\s+'
                            + re.escape(name).replace(r'\-', r'[-_.]') + r'\s*==\s*' + escaped
                            + r'(?:\s|$)', detail or '')
        bound = re.search(r'(?i)(?:^|[;\s,])' + escaped
                          + r'\s+Requires-Python\s*([^;\n]+)', detail or '')
        if missing and bound:
            confirmed = release_lookup(name, version)
            try:
                if confirmed and SpecifierSet(confirmed) == SpecifierSet(bound.group(1).strip()):
                    return {'package': name, 'version': version, 'requires_python': confirmed,
                            'evidence': f'PyPI {name}=={version} artifact metadata and pip Requires-Python'}
            except InvalidSpecifier:
                pass
    return None


def _public_mirror_failure(detail: str, timed_out: bool = False, requirements: str = '') -> bool:
    """Retry source availability failures; dependency/build failures stay failed."""
    lowered = detail.lower()
    semantic_errors = ("resolutionimpossible", "conflicting dependencies", "cannot install",
                       "could not build wheels", "failed building wheel",
                       "subprocess-exited-with-error")
    if any(hint in lowered for hint in semantic_errors):
        return False
    if _requested_python_conflict(detail, requirements):
        return False
    hints = ("from versions: none", "no matching distribution found", "could not fetch url",
             "connectionerror", "connection error", "connection refused", "connection reset",
             "newconnectionerror", "nameresolutionerror", "temporary failure in name resolution",
             "network is unreachable", "max retries exceeded", "proxyerror", "sslerror",
             "certificate_verify_failed", "readtimeouterror", "connecttimeout", "timed out",
             "http error 403", "http error 429", "http error 502", "http error 503", "http error 504")
    # The process deadline also covers healthy downloads, extraction and copy.
    # Only concrete source failures justify restarting on another primary index.
    return any(hint in lowered for hint in hints)


def _install_failure_kind(detail: str, timed_out: bool = False, requirements: str = '') -> str:
    lowered = (detail or '').lower()
    if timed_out:
        return 'installation_timeout'
    if 'resolutionimpossible' in lowered or 'conflicting dependencies' in lowered:
        return 'dependency_conflict'
    if (_requested_python_conflict(detail, requirements) if requirements else
            'requires a different python' in lowered or 'package requires python' in lowered):
        return 'python_incompatible'
    if 'could not build wheels' in lowered or 'failed building wheel' in lowered or 'subprocess-exited-with-error' in lowered:
        return 'build_failed'
    if any(word in lowered for word in ('connectionerror', 'connection refused', 'could not fetch url',
            'temporary failure in name resolution', 'network is unreachable', 'proxyerror', 'sslerror',
            'readtimeouterror', 'connecttimeout', 'timed out')):
        return 'source_unavailable'
    if 'no matching distribution found' in lowered or 'from versions: none' in lowered:
        return 'wheel_unavailable'
    return 'installation_failed'


def _graphbolt_abi_evidence(targets, detail):
    """Distinguish an absent wheel ABI from a lost file using local RECORDs."""
    match = re.search(r'(?m)^FileNotFoundError: Cannot find DGL C\+\+ graphbolt library at ([^\r\n]+)$', detail)
    if not match:
        return None
    requested = Path(match[1])
    library = re.fullmatch(r'graphbolt_pytorch_(\d+\.\d+\.\d+)\.dll', requested.name)
    if not requested.is_absolute() or not library:
        return None
    try:
        from packaging.version import Version
        installed = {}
        for target in targets:
            local = {}
            for candidate in Path(target).iterdir():
                package = re.fullmatch(r'(dgl|torch)-.+\.dist-info', candidate.name, re.I)
                if not package:
                    continue
                name = package[1].lower()
                metadata_path = workspace_path(target, candidate.name + '/METADATA',
                    'native ABI metadata', must_exist=True, forbid_git=True)
                if metadata_path.stat().st_size > 2 * 1024 * 1024:
                    return None
                metadata = Parser().parsestr(metadata_path.read_text('utf-8'))
                if metadata.get('Name', '').lower() != name or name in local or not metadata.get('Version'):
                    return None
                local[name] = (Path(target), candidate.name, metadata['Version'])
            for name, value in local.items():
                installed.setdefault(name, value)
        if not {'dgl', 'torch'} <= installed.keys():
            return None
        dgl_root, dgl_metadata, dgl_version = installed['dgl']
        torch_version = installed['torch'][2]
        if Version(torch_version).base_version != library[1]:
            return None
        relative = requested.relative_to(dgl_root)
        missing = workspace_path(dgl_root, relative, 'GraphBolt ABI target', forbid_git=True)
        if (len(relative.parts) != 3 or relative.parent != Path('dgl/graphbolt') or missing.exists()):
            return None
        record_path = workspace_path(dgl_root, dgl_metadata + '/RECORD', 'native ABI RECORD',
                                     must_exist=True, forbid_git=True)
        if record_path.stat().st_size > 4 * 1024 * 1024:
            return None
        raw = record_path.read_bytes()
        rows = list(csv.reader(io.StringIO(raw.decode('utf-8'))))
        if not rows or len(rows) > 50000:
            return None
        available = []
        for row in rows:
            if len(row) != 3:
                return None
            path = workspace_path(dgl_root, row[0], 'native ABI RECORD entry', forbid_git=True)
            if path == missing:
                return None  # A declared but missing binary is still cache damage.
            name = path.relative_to(dgl_root)
            if (name.parent == Path('dgl/graphbolt') and path.is_file()
                    and re.fullmatch(r'graphbolt_pytorch_\d+\.\d+\.\d+\.dll', name.name)):
                available.append(name.as_posix())
        if not available:
            return None
        return {'package': 'dgl', 'package_version': dgl_version, 'torch_version': torch_version,
                'missing_library': relative.as_posix(), 'requested_library_recorded': False,
                'available_libraries': sorted(set(available)),
                'record_path': dgl_metadata + '/RECORD', 'record_sha256': hashlib.sha256(raw).hexdigest()}
    except (OSError, ValueError, UnicodeError, csv.Error):
        return None  # Incomplete, linked or ambiguous metadata cannot establish an ABI mismatch.


def _allow_official_pip_fallback(requirements: str) -> bool:
    # Explicit private indexes/links and primary requirements-file sources must
    # retain the user's routing policy. Only the application's public defaults
    # and the reviewed presets' unchanged supplemental torch indexes may fall back.
    if (PIP_INDEX_URL.rstrip("/") not in {value.rstrip("/") for value in _PUBLIC_PIP_INDEXES}
            or PIP_FIND_LINKS not in {"", _DEFAULT_PUBLIC_FIND_LINKS}):
        return False
    return _reviewed_pip_requirement_sources(requirements)


def _public_install_sources(requirements):
    """Keep a caller's public starting mirror and try each remaining source once."""
    initial = PIP_INDEX_URL.rstrip('/')
    if initial == _OFFICIAL_PIP_INDEX or not _allow_official_pip_fallback(requirements):
        return [(PIP_INDEX_URL, PIP_FIND_LINKS)]
    ordered = [PIP_INDEX_URL, *_PUBLIC_PIP_INDEXES]
    seen, sources = set(), []
    for index in ordered:
        key = index.rstrip('/')
        if key in seen:
            continue
        seen.add(key)
        sources.append((index, PIP_FIND_LINKS if key == initial else ''))
    return sources


def _reviewed_pip_requirement_sources(requirements: str) -> bool:
    """Keep explicit private/primary requirements-file routing unchanged."""
    for raw in requirements.splitlines():
        line = raw.strip()
        # pip also accepts compact short flags and unique long abbreviations.
        # Permit only the exact reviewed supplemental wheel-index options;
        # unknown flags/includes keep their routing rather than guessing it.
        if line.startswith("-") and not re.fullmatch(
                r"(?:--extra-index-url(?:\s+|=)https://download\.pytorch\.org/whl/(?:cpu|cu121)/?"
                r"|--find-links(?:\s+|=)https://data\.pyg\.org/whl/torch-2\.5\.0\+(?:cpu|cu121)\.html)", line):
            return False
    # Reviewed method presets retain their official torch wheel index in the
    # requirements file. Only the application's default primary mirror changes.
    return True


def _pinned_cuda_requirements(requirements: str) -> bool:
    """Identify the reviewed torch CUDA wheel without changing its pins."""
    if not _reviewed_pip_requirement_sources(requirements):
        return False
    wheel = re.search(r"(?m)^\s*torch\s*==\s*\d+(?:\.\d+)*\+cu(\d+)\s*(?:#.*)?$",
                      requirements)
    if not wheel:
        return False
    return bool(re.search(
        r"(?m)^\s*--extra-index-url(?:\s+|=)https://download\.pytorch\.org/whl/cu" +
        re.escape(wheel.group(1)) + r"/?\s*$", requirements))


def _pinned_cpu_requirements(requirements: str) -> bool:
    """Give the reviewed fixed CPU stack the same cold-install budget."""
    return (_reviewed_pip_requirement_sources(requirements)
            and bool(re.search(r"(?m)^\s*torch\s*==\s*\d+(?:\.\d+)*\+cpu\s*(?:#.*)?$",
                               requirements))
            and bool(re.search(r"(?m)^\s*--extra-index-url(?:\s+|=)https://download\.pytorch\.org/whl/cpu/?\s*$",
                               requirements)))


def _default_cpu_torch_requirements(requirements: str) -> bool:
    """Allow a cold fixed CPU wheel the full budget on the default routing."""
    return (PIP_FIND_LINKS == _DEFAULT_PUBLIC_FIND_LINKS
            and _allow_official_pip_fallback(requirements)
            and not re.search(r'(?m)^\s*--extra-index-url', requirements)
            and bool(re.search(r'(?m)^\s*torch\s*==\s*\d+(?:\.\d+)*\s*(?:#.*)?$', requirements)))

# ---- P1-⑪ Docker 沙箱加固参数（镜像白名单 + cap-drop + 只读 + 非 root + 限额） ----
# 镜像白名单前缀（逗号分隔，可用 AUTOREPRO_DOCKER_IMAGE_ALLOWLIST 覆盖）：
# 只允许官方/自建镜像前缀，拒绝任意第三方镜像拉取执行。
DOCKER_IMAGE_ALLOWLIST = [p.strip() for p in os.environ.get(
    "AUTOREPRO_DOCKER_IMAGE_ALLOWLIST",
    "python:,pytorch/,autorepro,nvidia/").split(",") if p.strip()]
# 加固总开关：AUTOREPRO_DOCKER_HARDEN=0 时完全不加防护参数（不推荐，仅兼容极端环境）
DOCKER_HARDEN = os.environ.get("AUTOREPRO_DOCKER_HARDEN", "1") != "0"
# 资源限额默认值（可覆盖 AUTOREPRO_DOCKER_CPUS/MEM/PIDS）
DOCKER_DEFAULT_CPUS = float(os.environ.get("AUTOREPRO_DOCKER_CPUS", "2.0"))
DOCKER_DEFAULT_MEM = os.environ.get("AUTOREPRO_DOCKER_MEM", "2g")
DOCKER_DEFAULT_PIDS = int(os.environ.get("AUTOREPRO_DOCKER_PIDS", "256"))
# 容器内非 root 用户（默认 nobody，可覆盖 AUTOREPRO_DOCKER_USER）
DOCKER_DEFAULT_USER = os.environ.get("AUTOREPRO_DOCKER_USER", "65534:65534")
# Dependencies need disk space (torch stacks can exceed the 256 MB /tmp tmpfs).
# The existing isolated /app mount is writable for nobody and removed afterwards.
DOCKER_PIP_SITE = "/app/.autorepro_deps"
# 加固参数与容器环境不兼容的错误特征（命中则按可用性降级重跑）
_HARDEN_INCOMPATIBLE_HINTS = (
    "unknown flag", "unknown shorthand flag", "not supported",
    "operation not permitted", "permission denied",
    "read-only file system", "readonly file system",
    "cannot create directory", "mkdir", "no space left",
    # tmpfs 挂载不可执行时 C 扩展加载失败的特征（见 _sandbox_args 的 exec 说明）。
    # 成因已修，但另一台机器/另一版 Docker 可能仍有 noexec 的 tmpfs，降级到
    # level 2（无 tmpfs）能让 pip --target 落到可执行的可写层，跑得下去。
    "failed to map segment",
)

# ---- L0 依赖缓存（对齐方案「三层存储」：热缓存统一收敛到项目 data/ 下） ----
# src/agents/code_executor.py -> parents[2] 为仓库内 AutoReproducer 包根
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 隔离依赖安装根目录：data/deps/<依赖清单 sha1 前 16 位>/
# 同一依赖清单跨论文跨会话只落一份，多论文共享去重；可配 AUTOREPRO_DEPS_ROOT 覆盖。
DEPS_CACHE_ROOT = get_deps_root()
# 安装完成标志文件：存在即视为该隔离目录已就绪
_DEPS_READY_MARK = ".ready"
# 隔离目录自带的元数据文件名（requirements / 安装与最后使用时间），
# 供「依赖缓存」管理界面识别与清理；不参与安装，写失败也不影响执行。
_DEPS_META_NAME = "meta.json"


def normalize_requirements(reqs: str) -> str:
    """依赖清单归一：只折叠**写法**差异，不改变 pip 的解析结果。

    隔离目录按清单哈希寻址，清单写法（行序、空行、缩进、重复行）一变就是
    另一个目录，同一份依赖会被整份重装。实测本机有两个内容等价、各
    53 MB / 1553 文件的 numpy 目录，只因清单文本不同就各存了一份。

    因此只做不改语义的折叠：去空行、去纯注释行、去首尾空白、保序去重、
    按包名排序（大小写不敏感）。

    例外：清单里若含 `-r` / `-c` / `--index-url` 这类**选项行**，顺序是有
    意义的（选项对其后的行生效），此时只去重去空白、**不排序**。
    """
    lines: List[str] = []
    for raw in (reqs or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    lines = list(dict.fromkeys(lines))          # 保序去重
    if any(l.startswith("-") for l in lines):
        return "\n".join(lines)
    return "\n".join(sorted(lines, key=str.lower))


def reqs_digest(reqs: str) -> str:
    """隔离目录名：归一化清单的 sha1 前 16 位。"""
    return hashlib.sha1(
        normalize_requirements(reqs).encode("utf-8")).hexdigest()[:16]


def _deps_meta_path(deps_dir: Path) -> Path:
    return deps_dir / _DEPS_META_NAME


def read_deps_meta(deps_dir: Path) -> Dict:
    """读隔离目录元数据；缺失/损坏时返回 {}（调用方回退到目录 mtime）。"""
    try:
        value = json.loads(_deps_meta_path(deps_dir).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_deps_meta(deps_dir: Path, kind: str, requirements: str = "",
                     module: str = "") -> None:
    """安装完成后写元数据：目录里到底装的是什么、什么时候装的。"""
    now = datetime.now().isoformat(timespec="seconds")
    meta: Dict = {"kind": kind, "installed_at": now, "last_used": now}
    if requirements:
        meta["requirements"] = requirements
        meta["normalized"] = normalize_requirements(requirements)
    if module:
        meta["module"] = module
    try:
        _deps_meta_path(deps_dir).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if requirements:
            (deps_dir / "requirements.txt").write_text(
                requirements, encoding="utf-8")
    except OSError:
        pass        # 元数据只是可观测性，写不进去不能影响安装与执行


def touch_deps_meta(deps_dir: Path) -> None:
    """命中缓存时刷新 last_used（「保留最近 N 天」据此判断冷热）。"""
    meta = read_deps_meta(deps_dir)
    meta["last_used"] = datetime.now().isoformat(timespec="seconds")
    meta.setdefault("kind", "reqs")
    try:
        _deps_meta_path(deps_dir).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass

# 代码不可编译时的再生成次数上限（LLM 输出被截断是常见故障）
MAX_CODE_REGEN = 2
# 截断时"续写拼接"的次数上限。与再生成的区别：再生成是拿同一个 prompt
# 从头重写，若截断源于撞 max_tokens 上限，重写只会再撞一次；续写是把已写
# 部分的尾部交给模型接着写完，总长度 = 各段之和，才能真正突破单次上限。
MAX_CODE_CONTINUE = 3
# 模型"拒答"（只回占位标记/空输出）时的定向重试上限。比续写(3)/重生成(2)
# 更严：那两条针对"写得不够"，这条针对"没写"——同一条 prompt 重放只会再撞
# 一次，值得的只有换指令问一次。
MAX_MARK_RETRY = 1
# 执行阶段代码修复上限：每轮都必须重新通过语法/安全门并重跑。
MAX_EXECUTION_REPAIRS = 3
# 续写 prompt 里回灌的"已写内容"末尾行数（够模型接上下文即可，不必全给）
_CONTINUE_TAIL_LINES = 40
# 模型仍可能回的占位标记（整份"代码"只有这一行注释）。命中即走
# `_recover_from_placeholder`：定向重试 MAX_MARK_RETRY 次。真实复现仍无代码
# 则记录未运行；仅 Mock 演示可以使用 `_BEST_EFFORT_SCRIPT`。
_INSUFFICIENT_INFO_MARK = "# INSUFFICIENT_INFO"
# 语法错误信息中提示"输出被截断"的特征词
_TRUNCATION_HINTS = (
    "unexpected eof", "eof in multi-line", "unterminated",
    "was never closed", "unexpected end of",
)
# 末尾行以这些字符结尾 -> 语句明显没写完（截断的典型特征）
_TRUNCATION_TAIL_CHARS = "=*+-([{,:\\"
# 拼接时判定"末行没写完、需要由续写重写"的悬挂尾字符。
# 与 _TRUNCATION_TAIL_CHARS 的区别：**不含 `:`**——`for i in range(3):`
# 是语法完整的行，正等着后续代码块，丢掉它反而会毁掉循环。
_DANGLING_TAIL_CHARS = "=*+-([{,|\\"
_TRACEBACK_RE = re.compile(
    r'File "([^"]+)", line (\d+)(?:, in ([^\n]+))?\s*\n\s*(.*)')
# 续写契约要求模型先重写 head 末行；该约定只在末行确实悬挂时生效
# 判定"未知/占位"论文信息用的空值模式（与 PaperReader._UNKNOWN_RE 判据一致）
_UNKNOWN_RE = re.compile(
    r"^\s*(|未知.*|未找到|无|n/?a|none|null)\s*$", re.IGNORECASE)
# Exit code：代码未进入沙箱（语法、安全或生成实现证据门）。
EXIT_NOT_RUNNABLE = -5
# Exit code：本地执行被危险代码静态门拦下（命令执行/动态执行/网络/递归删除）
EXIT_DANGER_BLOCKED = -6
# Exit code：Docker 引擎（daemon）不可用，未进入沙箱
EXIT_DOCKER_DAEMON_DOWN = -4
_NON_CODE_REPAIR_EXIT_CODES = {-1, -3, -4, EXIT_DANGER_BLOCKED, EXIT_DEPENDENCY_FAILED}

# 本地无沙箱执行前的危险代码静态门：命中即拒绝执行。高信号、对「复现
# 训练脚本」低误报；是正则兜底而非正式沙箱，生产复现不可信代码请用 Docker。
_DANGEROUS_PATTERNS = (
    (re.compile(r"\bsubprocess\b"), "subprocess 进程/命令执行"),
    (re.compile(r"\bos\.system\b"), "os.system 命令执行"),
    (re.compile(r"\bos\.popen\b"), "os.popen 命令执行"),
    (re.compile(r"\bos\.spawn\w*\b"), "os.spawn* 进程创建"),
    (re.compile(r"\bpty\b"), "pty 终端"),
    (re.compile(r"\beval\s*\("), "eval 动态执行"),
    (re.compile(r"\bexec\s*\("), "exec 动态执行"),
    (re.compile(r"\b__import__\s*\("), "__import__ 动态导入"),
    (re.compile(r"\bsocket\b"), "socket 网络"),
    (re.compile(r"\brequests\b"), "requests 网络外联"),
    (re.compile(r"\burllib\b"), "urllib 网络外联"),
    (re.compile(r"\bhttp\.client\b"), "http.client 网络"),
    (re.compile(r"\bftplib\b"), "ftplib 网络"),
    (re.compile(r"\bsmtplib\b"), "smtplib 邮件外发"),
    (re.compile(r"\bparamiko\b"), "paramiko SSH"),
    (re.compile(r"\bhttpx\b"), "httpx 网络外联"),
    (re.compile(r"\baiohttp\b"), "aiohttp 网络外联"),
    (re.compile(r"\bshutil\.rmtree\b"), "shutil.rmtree 递归删除"),
)

def _has_dynamic_eval(tree: ast.AST) -> bool:
    """Allow ordinary no-argument model.eval(), retaining builtin eval blocks.

    This is a narrow false-positive fix for the existing static gate, not a
    general Python sandbox. Dynamic receivers and eval arguments stay blocked.
    """
    nodes = list(ast.walk(tree))
    builtin_names = {"builtins", "__builtins__"}
    getattr_names = {"getattr"}
    for node in nodes:
        if isinstance(node, ast.Import):
            builtin_names.update(alias.asname or alias.name for alias in node.names
                                 if alias.name == "builtins")
        elif isinstance(node, ast.ImportFrom) and node.module == "builtins":
            if any(alias.name == "eval" for alias in node.names):
                return True
            getattr_names.update(alias.asname or alias.name for alias in node.names
                                 if alias.name == "getattr")

    # Retain the namespace identity for straightforward assignments as well as
    # import aliases; reassignment never makes a builtin namespace trusted.
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                continue
            value = node.value
            if not isinstance(value, ast.Name) or value.id not in builtin_names:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in builtin_names:
                    builtin_names.add(target.id)
                    changed = True

    def root_name(node):
        while isinstance(node, ast.Attribute):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None

    for node in nodes:
        if isinstance(node, ast.Name) and node.id == "eval" and isinstance(node.ctx, ast.Load):
            return True
        if isinstance(node, ast.Attribute) and node.attr == "eval":
            if root_name(node.value) in builtin_names:
                return True
        if isinstance(node, ast.Subscript) and root_name(node.value) in builtin_names:
            if isinstance(node.slice, ast.Constant) and node.slice.value == "eval":
                return True
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if ((isinstance(func, ast.Name) and func.id in getattr_names) or
                (isinstance(func, ast.Attribute) and func.attr == "getattr")):
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                if node.args[1].value == "eval":
                    return True
        if isinstance(func, ast.Attribute) and func.attr == "eval":
            if node.args or node.keywords or root_name(func.value) is None:
                return True
    return False


# 论文信息不足时的结果说明（报告与日志共用同一句话，避免两处措辞漂移）
_BEST_EFFORT_REASON = (
    "论文的关键方法、数据或声明指标尚未充分确认，或本轮使用了 Mock 演示兜底；"
    "本轮输出不是论文结论")

# 信息不足且模型两次都不给代码时使用的**本地兜底脚本**：保证"一定有代码、
# 一定能执行、一定有输出"。三条硬约束（每条都有测试兜）：
# 1. 纯标准库、确定性，且不含危险模式；除 eval 使用 AST 区分模型评估之外，
#    其他模式仍是全文正则，连注释里出现 subprocess/socket 之类也会被拒；
# 2. 打印内容避开 `_METRIC_PATTERNS` 的键名，且没有任何 `键 = 数值` 形式的行：
#    占位数字一旦被下游 `_extract_metrics` 抓成"实测指标"，就会喂出假的复现
#    结论（这也是本脚本刻意不打印 metrics 的原因）；
# 3. `_structurally_complete` 为真（末尾有顶层调用），否则会被当成"没写完"
#    再触发一轮续写。
_BEST_EFFORT_SCRIPT = '''# 占位复现脚本（论文信息不足时由系统自动生成）
# 说明: 论文未提供可用的方法/数据集/声明指标，本脚本只演示一条最小可运行
# 流程；其输出不是论文结论，不能用于评价论文的可复现性。
# 假设: 自变量在 [-1, 1] 上均匀取值
# 假设: 真实关系为 y = 2x + 1（合成数据，非论文数据）
# 假设: 以最小二乘解析解代替论文未给出的方法
import math


def build_data(n=101):
    xs = [(-1.0 + 2.0 * i / (n - 1)) for i in range(n)]
    return xs, [2.0 * x + 1.0 for x in xs]


def fit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs) or 1e-12
    return num / den, my - (num / den) * mx


def main():
    xs, ys = build_data()
    slope, intercept = fit(xs, ys)
    resid = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
    rms = math.sqrt(sum(r * r for r in resid) / len(resid))
    print("------------------------------------------")
    print("占位复现脚本: 论文信息不足, 以下输出不是论文结论")
    print("------------------------------------------")
    print("合成样本数:", len(xs))
    print("拟合斜率:", round(slope, 4), "拟合截距:", round(intercept, 4))
    print("拟合残差平方根均值:", round(rms, 4))
    print("论文未声明指标, 本脚本不产出可与论文比对的数值")


main()
'''

# markdown 代码块围栏（可能带 python 语言标注）
_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
# 行首行号（"1 def f(x):" 这类带行号转储）：数字前空白保留，数字后
# 最多吃掉一个分隔空白，剩下的空白是原本的缩进，必须留给代码。
_LINE_NO_RE = re.compile(r"^(\s*)\d+[ \t]?")
# 行首残留的围栏/引号残片
_FENCE_LEFT = re.compile(r"^\s*(```+|>>>|\.\.\.)\s*", re.MULTILINE)
# 判定"看起来像 Python 代码行"的行首（\w 会匹配中文,故全部用 ASCII 白名单）
# 覆盖：import/from/def/class/if/for/while/try/except/with/return/print/raise/
# pass/break/continue/del/assert/global/nonlocal/yield/match/case/lambda/
# 装饰器@/注释#/赋值= / 函数调用()/索引访问[]/属性访问. / 数字
_CODE_LINE_START = re.compile(
    r"^\s*(?:"
    r"import\s|from\s|def\s|class\s|if\s|elif\s|else\s*:|for\s|while\s|"
    r"try\s*:|except\s|finally\s*:|with\s|return\s|print\s*\(|raise\s|"
    r"pass\s*$|break\s*$|continue\s*$|del\s|assert\s|global\s|nonlocal\s|"
    r"yield\s|match\s|case\s|lambda\s|@|#|"
    r"[A-Za-z_][A-Za-z0-9_.]*\s*=|"                    # 赋值
    r"[A-Za-z_][A-Za-z0-9_.]*\s*\(|"                   # 函数调用 super().__init__()
    r"[A-Za-z_][A-Za-z0-9_.]*\s*\[|"                   # 索引 self.net[0]
    r"[A-Za-z_][A-Za-z0-9_.]*\s*\."                    # 属性访问 self.net.forward
    r"|[A-Za-z_\[\(\"']|[\d+\-.]"                      # 兜底：字母/括号/引号/数字开头
    r")")
# 判定"中文叙述行"用的代码特征字符。含中文的行里只要有这些字符之一，
# 就更可能是**代码**（含中文字符串字面量，如 print(f"准确率: {acc}")），
# 而不是叙述段落——旧实现只按"含中文"就丢，会把合法的中文 print 一起删掉，
# 而删掉后代码往往仍能编译，于是"残缺"被静默放过。
_CODEISH_CHARS = set("=(){}[]\"'#:+-*/%<>@,.")
_CJK_RE = re.compile(r"[一-鿿]")
# 不产生任何行为的顶层节点：脚本若只有这些，编译通过但运行后什么也不做
_INERT_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                ast.Import, ast.ImportFrom)


class CodeExecutorAgent(BaseAgent):
    """在 Docker 或本地沙箱中执行论文代码。"""

    system_prompt = "在沙箱中安全执行论文代码,输出运行日志、数值结果与退出码"

    def __init__(self, llm_client: LLMClient, logger=None,
                 use_docker: bool = False, mock_mode: bool = False,
                 on_event=None):
        super().__init__("CodeExecutor", logger)
        self.llm = llm_client
        self.use_docker = use_docker
        self.mock_mode = mock_mode
        self.on_event = on_event
        self._execution_id = None
        self._execution_step_index = 0
        self._execution_run_state = None
        self._retry_feedback = None
        # 最近一次依赖就绪的隔离安装目录（供执行时注入 PYTHONPATH）
        self._deps_dir: Optional[str] = None
        self._base_deps_dirs = []
        # 运行时自愈补装的隔离目录集合（data/deps/heal-<module>/），
        # 全部注入 PYTHONPATH，与依赖清单目录不互相污染。
        self._heal_dirs: set = set()
        self._dependency_install_targets = set()
        self.resource_events = ResourceEventLogger()

    def _dependency_lock_root(self):
        return Path(getattr(self, "deps_lock_root",
                            getattr(self, "deps_cache_root", DEPS_CACHE_ROOT)))

    @contextmanager
    def dependency_scope(self, *, timeout=None):
        """Keep installed packages alive throughout preparation and execution."""
        if timeout is None and (getattr(self, "env_config", None) or {}).get("auto_prepare"):
            from src.dependency_cache import AUTO_PREPARATION_LOCK_TIMEOUT
            timeout = AUTO_PREPARATION_LOCK_TIMEOUT
        with cache_guard(self._dependency_lock_root(), timeout=timeout):
            outermost = not getattr(self, '_dependency_scope_depth', 0)
            self._dependency_scope_depth = getattr(self, '_dependency_scope_depth', 0) + 1
            try:
                if outermost and not self.mock_mode:
                    self._dependency_housekeeping(self._protected_dependency_paths(), phase='scope_started')
                yield
            finally:
                paths = set(self._heal_dirs)
                paths.update(self._base_deps_dirs)
                if self._deps_dir:
                    paths.add(self._deps_dir)
                for path in paths:
                    if (Path(path) / _DEPS_READY_MARK).is_file():
                        touch_deps_meta(Path(path))
                try:
                    if (outermost and not self.mock_mode
                            and (self.env_config or {}).get('process_cleanup_confirmed') is not False):
                        self._discard_failed_dependency_installs()
                        self._dependency_housekeeping(self._protected_dependency_paths(), phase='scope_finished')
                finally:
                    self._dependency_scope_depth -= 1

    def _protected_dependency_paths(self):
        paths = {Path(path) for path in [*self._heal_dirs, *self._base_deps_dirs]}
        if self._deps_dir:
            paths.add(Path(self._deps_dir))
        config = getattr(self, 'env_config', None) or {}
        requirements = config.get('requirements_txt') or '\n'.join(config.get('required_packages') or [])
        if requirements:
            root = Path(getattr(self, 'deps_cache_root', DEPS_CACHE_ROOT))
            requested = root / reqs_digest(requirements)
            paths.add(requested)
            # Protect the candidate about to be reused as well as its base.
            if config.get('dependency_health_check') and not (requested / _DEPS_READY_MARK).is_file():
                candidates = compatible_candidates(root, requirements)
                if candidates:
                    paths.add(candidates[0])
        return paths

    def _discard_failed_dependency_installs(self):
        """Discard only targets installed in this scope that never became ready."""
        for directory in self._dependency_install_targets:
            path = Path(directory)
            if not path.exists() or (path / _DEPS_READY_MARK).is_file():
                continue
            try:
                size = directory_bytes(path)
                reset_managed_environment(self._dependency_lock_root(), path).rmdir()
                self.resource_events.emit('dependency', path.name, 'discard_incomplete', 'removed',
                                          path=str(path), freed_bytes=size)
            except (OSError, ValueError) as error:
                self.log('discard_deps', 'WARNING', f'未完成的依赖目录暂无法释放：{error}')
        self._dependency_install_targets.clear()

    @staticmethod
    def _diagnose_execution_error(result: Dict) -> Dict:
        """从执行结果提取可供修复模型使用的结构化诊断。"""
        stderr = str(result.get("stderr") or "")
        stdout = str(result.get("stdout") or "")
        combined = stderr or stdout
        match = None
        for match in _TRACEBACK_RE.finditer(combined):
            pass
        diagnosis = {
            "error_type": "execution_error",
            "message": combined[-2000:],
            "file": "",
            "line": None,
            "function": "",
            "source_line": "",
            "repairable": True,
        }
        if match:
            diagnosis.update({
                "file": match.group(1),
                "line": int(match.group(2)),
                "function": (match.group(3) or "").strip(),
                "source_line": (match.group(4) or "").strip(),
            })
            tail = combined[match.start():]
            error_lines = [line.strip() for line in tail.splitlines()
                           if line.strip()]
            if error_lines:
                diagnosis["error_type"] = error_lines[-1].split(":", 1)[0]
                diagnosis["message"] = "\n".join(error_lines[-4:])[-2000:]
        lower = combined.lower()
        if "modulenotfounderror" in lower or "no module named" in lower:
            diagnosis["error_type"] = "missing_dependency"
            diagnosis["repairable"] = False
        if "timed out" in lower or "执行超时" in lower:
            diagnosis["error_type"] = "timeout"
            diagnosis["repairable"] = False
        if result.get("danger_blocked") or result.get("exit_code") in (
                _NON_CODE_REPAIR_EXIT_CODES):
            diagnosis["repairable"] = False
        return diagnosis

    @staticmethod
    def _repair_prompt(paper_info: Dict, code: str, stage: str,
                       diagnosis: Dict) -> str:
        """生成定点修复请求，避免模型只解释错误而不返回代码。"""
        location = "未知位置"
        if diagnosis.get("line") is not None:
            location = f"{diagnosis.get('file', 'run.py')}:{diagnosis['line']}"
        return f"""你正在修复一份论文复现 Python 脚本。脚本在 {stage} 阶段执行失败。
请根据 traceback 对代码做最小、定点的修复，保持论文方法、数据处理、指标打印
和已有工作区接口不变。只输出修复后的完整 Python 源码，不要 Markdown 围栏、
解释文字或占位标记。

论文方法: {paper_info.get('method', '未知')}
论文数据集: {paper_info.get('dataset', '未知')}
失败位置: {location}
异常类型: {diagnosis.get('error_type', 'execution_error')}
错误上下文:
{diagnosis.get('message', '')}

当前代码:
```python
{code}
```
"""

    def _repair_after_execution(self, paper_info: Dict, code: str,
                                stage: str, result: Dict) -> tuple:
        """请求一次代码修复，并在返回后立即执行语法/安全门。"""
        diagnosis = self._diagnose_execution_error(result)
        if not diagnosis["repairable"]:
            return code, diagnosis, None
        raw = self.llm.chat(
            self._repair_prompt(paper_info, code, stage, diagnosis),
            task="code_executor_repair")
        candidate, stats = self._sanitize_code_ex(raw)
        diagnosis["sanitize_stats"] = stats
        if self._is_placeholder_code(candidate):
            diagnosis["repair_error"] = "修复结果为空或仅包含占位标记"
            return code, diagnosis, None
        syntax_error = self._syntax_error(candidate)
        if syntax_error:
            diagnosis["repair_error"] = f"修复结果语法错误: {syntax_error}"
            return code, diagnosis, None
        if not self.use_docker:
            danger = self._dangerous_constructs(candidate)
            if danger:
                diagnosis["repair_error"] = f"修复结果含危险调用: {danger}"
                return code, diagnosis, None
        return candidate, diagnosis, candidate

    def _execute_with_repair(self, code: str, paper_info: Dict) -> tuple:
        """执行 smoke/full；运行时错误按预算定点修复后从 smoke 重跑。"""
        stages = []
        attempts = []
        current = code
        for repair_round in range(MAX_EXECUTION_REPAIRS + 1):
            if hasattr(self, "_runtime_source_env"):
                self.env_config = align_runtime_requirements(
                    self._runtime_source_env, current, self._runtime_declared,
                    preserve_all=self._runtime_preserve_all)
                selection = self.env_config["runtime_dependency_selection"]
                if selection["added"] or selection["removed"]:
                    self.log("align_runtime_dependencies", "WARNING",
                             "按最终代码校准执行依赖",
                             selection)
            smoke = self._execute_code(current, stage="smoke")
            stages.append({"stage": "smoke", "repair_round": repair_round,
                           **smoke})
            if not smoke["success"]:
                failed_stage, failed = "smoke", smoke
            else:
                full = self._execute_code(current, stage="full")
                stages.append({"stage": "full", "repair_round": repair_round,
                               **full})
                if full["success"]:
                    return current, stages, attempts, full
                failed_stage, failed = "full", full
            if repair_round >= MAX_EXECUTION_REPAIRS:
                break
            fixed, diagnosis, candidate = self._repair_after_execution(
                paper_info, current, failed_stage, failed)
            attempt = {
                "round": repair_round + 1,
                "stage": failed_stage,
                "diagnosis": diagnosis,
                "code_before_sha1": hashlib.sha1(
                    current.encode("utf-8")).hexdigest(),
            }
            if candidate is None:
                attempt["status"] = "stopped"
                attempts.append(attempt)
                break
            attempt.update({
                "status": "retry",
                "code_after_sha1": hashlib.sha1(
                    fixed.encode("utf-8")).hexdigest(),
            })
            attempts.append(attempt)
            current = fixed
        return current, stages, attempts, stages[-1]

    def run(self, input_data: dict) -> dict:
        """执行论文代码（smoke test + full run）。

        input_data: {"paper_info", "env_config", "resources", "code"(可选)}
        """
        with self._execution_scope() as invocation:
            result = self._run(input_data)
            invocation["result"] = result
            return result

    def _run(self, input_data: dict) -> dict:
        # Feedback belongs to one agent invocation, never the following paper
        # or another stage that happens to reuse the executor instance.
        self._retry_feedback = None
        feedback = input_data.get("retry_feedback")
        if (isinstance(feedback, dict) and feedback.get("agent") == self.name
                and feedback.get("state") == "EXECUTE_CODE"):
            self._retry_feedback = {key: feedback.get(key) for key in (
                "attempt", "issues", "fix_suggestions", "previous_failure")}
        # 仓库预设只能由 RepositoryRunner 跑整个仓库。单文件生成会丢掉多文件导入、
        # 作者入口和 train/eval 拆分，所以这里硬失败，绝不静默降级成 run.py。
        if input_data.get("experiment_profile"):
            raise RepositoryModeFallbackRejected(
                "仓库复现预设不得改走单文件生成；请使用 repository 执行链路")
        resources = input_data.get("resources") or {}
        discovery = resources.get("repo_discovery") or {}
        from src.repository_evidence import normalize_repository_url
        selected = normalize_repository_url(
            discovery.get("selected_repo") or resources.get("code_repo_url") or "")
        if (not self.mock_mode and not input_data.get("code")
                and (input_data.get("pdf_path") or selected)):
            raise RepositoryModeFallbackRejected(
                "PDF 或已选作者仓库请求必须经过真实仓库执行与独立核验，不能降级成模型生成代码")
        self.log("execute_code", "START", "开始执行代码", input_data)

        paper_info = input_data.get("paper_info", {}) or {}
        env_config = {**(input_data.get("env_config", {}) or {}),
                      "estimated_disk_gb": None, "disk_usage": unmeasured_disk_usage()}
        code = input_data.get("code", "") or ""
        self.env_config = env_config  # 供执行阶段选择镜像/依赖
        self._runtime_source_env = env_config
        self._runtime_declared = paper_info.get("dependencies") or []
        self._runtime_preserve_all = bool(input_data.get("corpus_paper"))
        self._paper_evidence = str(input_data.get("raw_text") or "")[:6000]
        # "尽力而为"标注位：外部代码路径没有生成这一步，保持默认值
        insufficient, fallback_used = False, False

        if code:
            # 外部提供的真实复现代码：只做清洗，不走生成/再生成
            code, sanitize_stats = self._sanitize_code_ex(code)
            self._record_sanitize("外部代码清洗", code, sanitize_stats)
        else:
            # 仍然尝试生成，但缺失的论文证据不能用无关演示实验填充。
            insufficient = self._info_insufficient(paper_info)
            if insufficient:
                self.log("generate_code", "WARNING",
                         "论文信息不足（缺少方法/数据集/声明指标）——尝试依据"
                         "已知论文内容生成代码；无法实现时明确返回缺口，结果不得当作论文结论")
            code, sanitize_stats, fallback_used = self._produce_code(
                paper_info, insufficient=insufficient)

        # A local demo fallback never becomes paper evidence, even when the
        # original metadata claimed to be sufficient.
        best_effort = insufficient or fallback_used
        source = "user_supplied_code" if input_data.get("code") else (
            "mock_demo" if self.mock_mode else "llm_generated")
        best_effort_fields = {
            "best_effort": best_effort,
            "best_effort_reason": _BEST_EFFORT_REASON if best_effort else "",
            "fallback_used": fallback_used,
            "assumptions": self._extract_assumptions(code),
            "execution_source": source,
            "reproduction_scope": "user_supplied_code" if input_data.get("code") else (
                "mock_demo" if self.mock_mode else "generated_reconstruction"),
            "repository_executed": False,
        }

        if self._is_placeholder_code(code):
            return self._not_runnable(
                "未获得可依据论文执行的代码：模型未给出实现，论文方法或数据证据仍有缺口。"
                "已尝试生成与定向补充，未用无关演示模型替代论文实验。",
                code=code, sanitize_stats=sanitize_stats,
                extra={**best_effort_fields, "evidence_status": "insufficient_evidence"})

        # 语法门：不可编译的代码绝不进沙箱——残码在沙箱里会被报成
        # IndentationError 之类，掩盖"输出被截断"这个真实原因。
        syntax_error = self._syntax_error(code)
        if syntax_error:
            return self._not_runnable(
                f"代码存在语法错误，未执行: {syntax_error}", code=code,
                sanitize_stats=sanitize_stats, extra=best_effort_fields)

        # 危险代码静态门：本地执行无沙箱，拒绝明显危险的调用（命令执行/
        # 动态执行/网络外联/递归删除）。Docker 已是隔离沙箱，不必拦。
        if not self.use_docker:
            danger = self._dangerous_constructs(code)
            if danger:
                return self._not_runnable(
                    f"代码含危险调用，已拒绝执行: {danger}", code=code,
                    sanitize_stats=sanitize_stats, extra=best_effort_fields)

        code, stages, repair_attempts, final = self._execute_with_repair(
            code, paper_info)
        if final.get("disk_usage"):
            self.env_config = {**self.env_config, "disk_usage": final["disk_usage"],
                               "estimated_disk_gb": None}
        result = {"stages": stages, "success": final["success"],
                  "final": final, "code": code,
                  "repair_attempts": repair_attempts,
                  "sanitize_stats": sanitize_stats,
                  "effective_env_config": self.env_config,
                  **best_effort_fields}
        if not final["success"]:
            self.log_experiment(
                "EXECUTE_CODE", "执行失败，代码修复重试结束",
                inputs={"code": code}, outputs={"stages": stages,
                                                "repair_attempts": repair_attempts},
                result={"success": False})
            self.log("execute_code", "ERROR",
                     f"代码执行失败（已尝试 {len(repair_attempts)} 轮修复）",
                     {"exit_code": final.get("exit_code"),
                      "repair_attempts": len(repair_attempts)})
            return {**result, "llm_calls": self._delta_llm_calls()}

        self.log_experiment(
            "EXECUTE_CODE", "完成 smoke + full 两阶段执行",
            inputs={"code": code},
            outputs={"stages": stages, "repair_attempts": repair_attempts},
            result={"success": True},
        )
        self.log("execute_code", "SUCCESS",
                 f"代码执行成功（修复 {len(repair_attempts)} 轮）",
                 {"exit_code": final.get("exit_code"),
                  "repair_attempts": len(repair_attempts),
                  "stdout_tail": (final.get("stdout") or "")[-300:]})

        return {**result, "llm_calls": self._delta_llm_calls()}

    # ---------------- 代码生成 ----------------

    def _produce_code(self, paper_info: Dict,
                      insufficient: bool = False) -> tuple:
        """生成复现代码：截断则**续写拼接**，仍不完整才从头再生成。

        修复「代码生成不完整」的主路径：单次调用的输出上限（默认 8192）
        是硬天花板，用同一个 prompt 从头重写只会再撞一次；因此先按"断点
        续写"把总长度累加上去（最多 MAX_CODE_CONTINUE 轮），每轮都过语法门。
        续写仍不完整时，才回落到"从头再生成"作为最后手段。

        模型仅给占位标记或空输出时做一次依据论文证据的定向补充；仍然
        无实现则返回占位标记，由调用方明确记录未运行。Mock 演示可兜底。

        返回 `(代码, 清洗统计, 是否用了本地兜底脚本)`；代码仍可能是不可编译
        的——由调用方 run() 的语法门统一判定并短路为"未运行"，此处不负责
        掩盖失败。
        """
        code, stats = self._sanitize_code_ex(
            self._generate_code(paper_info, insufficient))
        self._record_sanitize("初次生成", code, stats)

        fallback_used = False
        if self._is_placeholder_code(code):
            code, stats, fallback_used = self._recover_from_placeholder(
                paper_info, insufficient, stats)
            if fallback_used or self._is_placeholder_code(code):
                return code, stats, fallback_used

        # ---- 阶段 1：续写拼接（针对"输出被截断"/代码被洗残） ----
        prev_err = self._syntax_error(code)
        for round_no in range(1, MAX_CODE_CONTINUE + 1):
            if not self._needs_continuation(code, stats):
                return code, stats, fallback_used
            finish = getattr(self.llm, "last_finish_reason", "")
            self.log("generate_code", "WARNING",
                     f"生成代码疑似未写完，触发续写（第 {round_no} 轮）: "
                     f"{prev_err or self._incomplete_reason(code, stats)}"
                     + (f" [finish_reason={finish}]" if finish else ""))
            raw = self._continue_code(paper_info, code, insufficient)
            more, stats = self._sanitize_code_ex(raw)
            self._record_sanitize(f"续写第 {round_no} 轮", more, stats)
            if not more.strip() or self._is_placeholder_code(more):
                # 没给新内容（或只回了占位标记），别再空转（保留已有 code）
                break
            if more.strip() in code:
                # 续写返回的内容已原样存在于现有代码里 = 模型在复述而非续写。
                # 继续追问只会把重复内容越拼越长，还白烧 LLM 预算。
                self.log("generate_code", "WARNING",
                         "续写返回的是已有内容（模型复述），停止续写")
                break
            new_code = self._stitch(code, more)
            new_err = self._syntax_error(new_code)
            if new_err is not None and new_err == prev_err:
                # 症状一字未变 = 模型在复述而不是续写，继续问下去只是白烧预算
                self.log("generate_code", "WARNING",
                         f"续写未改善语法错误（仍是 {new_err}），停止续写")
                break
            code, prev_err = new_code, new_err
        if not self._needs_continuation(code, stats):
            return code, stats, fallback_used

        # ---- 阶段 2：续写仍不完整 -> 从头再生成（最后手段） ----
        for attempt in range(1, MAX_CODE_REGEN + 1):
            err = self._syntax_error(code)
            if err is None and not self._needs_continuation(code, stats):
                return code, stats, fallback_used
            reason = ("疑似输出被截断" if err and self._looks_truncated(code, err)
                      else (err or self._incomplete_reason(code, stats)))
            finish = getattr(self.llm, "last_finish_reason", "")
            self.log("generate_code", "WARNING",
                     f"续写后仍不完整（{reason}，重生成第 {attempt} 次）"
                     + (f" [finish_reason={finish}]" if finish else ""))
            new_code, stats = self._sanitize_code_ex(
                self._regenerate_code(paper_info, err or reason, attempt,
                                      insufficient))
            self._record_sanitize(f"重生成第 {attempt} 次", new_code, stats)
            if self._is_placeholder_code(new_code):
                # 重生成直接拒答：换指令定向重试，仍不成则落兜底脚本收工
                code, stats, fallback_used = self._recover_from_placeholder(
                    paper_info, insufficient, stats)
                if fallback_used or self._is_placeholder_code(code):
                    return code, stats, fallback_used
                continue
            code = new_code
        return code, stats, fallback_used

    def _needs_continuation(self, code: str, stats: Optional[Dict] = None) -> bool:
        """判断代码是否"还没写完"，应该续写而不是从头重写。

        判据（任一命中即续写）：
        1. 清洗时丢掉了**疑似代码行**（`code_dropped > 0`）——说明代码可能被
           洗残了，必须让模型重写，不能带着缺损继续跑；
        2. API 明确说这次撞了 max_tokens（`finish_reason == "length"`）——
           比"末尾字符像断句"这类启发式可靠得多；
        3. 语法错误且形态像"话没说完"（尾部悬挂运算符/未闭合括号等）；
        4. 能编译但结构上不做任何事（只有 def/class/import，无顶层调用）——
           语法门查不出的"残缺"，同样属于没写完。

        注意：`prose_dropped`（剥叙述行）是预期行为，**不**触发续写。
        """
        if int((stats or {}).get("code_dropped", 0) or 0) > 0:
            return True
        is_truncated = getattr(self.llm, "is_truncated", None)
        if callable(is_truncated) and is_truncated():
            return True
        err = self._syntax_error(code)
        if err is not None:
            return self._looks_truncated(code, err)
        return not self._structurally_complete(code)

    @staticmethod
    def _incomplete_reason(code: str, stats: Optional[Dict] = None) -> str:
        """给"不完整"一个人话原因，用于日志与重生成提示。"""
        dropped = int((stats or {}).get("code_dropped", 0) or 0)
        if dropped:
            return f"清洗丢弃了 {dropped} 行疑似代码行"
        return "结构不完整（无顶层执行语句）"

    def _continue_code(self, paper_info: Dict, partial: str,
                       insufficient: bool = False) -> str:
        """续写：把已写部分的尾部交给模型，让它从断点接着写完。

        与 `_regenerate_code` 的关键区别：不重复整份需求、不从头重写，
        因此输出可以稳定接在前文之后，总长度突破单次调用上限。
        """
        tail = "\n".join(partial.rstrip("\n").splitlines()[-_CONTINUE_TAIL_LINES:])
        prompt = f"""你在帮我写一份论文复现的 Python 脚本，上一次输出因为长度
限制在中间被截断了。请**从断点继续往下写**，把剩余部分补完。

论文标题: {paper_info.get('title', '未知')}
论文方法: {paper_info.get('method', '未知')}
数据集: {paper_info.get('dataset', '未知')}
指标: {paper_info.get('metrics', {})}
指标单位: {paper_info.get('metric_units', {})}

【已经写完的部分（结尾 {_CONTINUE_TAIL_LINES} 行）】
```python
{tail}
```

【续写要求 - 必须严格遵守】
1. **先把上面最后一行完整地重写一遍**（如果你认为它已经写完整了，就原样
   重复一次），然后再往下写——这样拼接时才不会出现半行相接；
2. 之后只输出**后续的新内容**：不要重写开头、不要重复更早的行、不要加
   任何解释说明、不要输出 markdown 围栏；
3. 每一行都必须是合法 Python 代码，缩进与前文保持一致；
4. 一直写到脚本真正结束为止：训练与评估完成，并打印出上面列出的指标。
"""
        if insufficient and self.mock_mode:
            prompt += """5. 论文信息不足也要给出可运行代码：不得回占位标记、不得
   留空；未给出的量用合成数据与默认值，并以 `# 假设: <内容>` 注释写明。
"""
        elif insufficient:
            prompt += f"5. {self._rule5(insufficient)}\n"
        prompt += self._execution_constraints_prompt() + self._retry_feedback_prompt()
        return self.llm.chat(prompt, task="code_executor")

    @staticmethod
    def _stitch(head: str, tail: str) -> str:
        """拼接续写片段，消除接缝处的半行与重复行。

        约定见 `_continue_code`：tail 的第一行是对 head 末行的重写，故先丢掉
        head 的末行再拼接；随后再做一次重复行去重，容忍模型多复述上文。
        """
        head_lines = head.rstrip("\n").splitlines()
        tail_lines = tail.strip("\n").splitlines()
        if not head_lines:
            return "\n".join(tail_lines)
        if not tail_lines:
            return "\n".join(head_lines)
        # 只在 head 末行**确实没写完**时才丢它，交给 tail 首行重写；末行本身
        # 完整时保留，重复交给下面的去重处理。旧实现无条件丢弃，模型一旦
        # 没按约定重写末行就会静默吞掉一行。
        if CodeExecutorAgent._line_incomplete(head_lines[-1]):
            head_lines = head_lines[:-1]

        # 去重：head 尾部与 tail 头部若有若干行相同（忽略缩进差异），去掉重复
        for k in range(min(len(head_lines), len(tail_lines)), 0, -1):
            if not any(ln.strip() for ln in tail_lines[:k]):
                continue
            if ([ln.strip() for ln in head_lines[-k:]]
                    == [ln.strip() for ln in tail_lines[:k]]):
                tail_lines = tail_lines[k:]
                break
        return "\n".join(head_lines + tail_lines)

    @staticmethod
    def _line_incomplete(line: str) -> bool:
        """这一行是否"没写完"：括号未闭合，或以悬挂运算符结尾。

        只看末字符是不够的——`print('%s' % best` 少了右括号，末字符却是
        `t`；因此先数括号。`:` 不算悬挂：`for i in range(3):` 是语法完整的
        行，正等着后续代码块，丢掉它反而会毁掉循环。

        （括号计数不含字符串字面量里的括号，属已知近似；判错时由语法门
        与续写流程兜住。）
        """
        stripped = line.strip()
        if not stripped:
            return False
        opens = (stripped.count("(") + stripped.count("[")
                 + stripped.count("{"))
        closes = (stripped.count(")") + stripped.count("]")
                  + stripped.count("}"))
        if opens > closes:
            return True
        return stripped[-1] in _DANGLING_TAIL_CHARS

    @staticmethod
    def _structurally_complete(code: str) -> bool:
        """编译之外的**结构**完整性：脚本必须真的会"做点什么"。

        全是 def/class/import、既无顶层调用也无 `__main__` 守卫的片段，
        能通过 `compile()` 却不会产出任何结果——这是纯语法门查不出的残缺。
        """
        if not code or not code.strip():
            return False
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            return False
        for node in tree.body:
            if isinstance(node, _INERT_NODES):
                continue
            # 裸字面量/文档字符串不产生行为，不算"做了事"
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue
            return True
        return False

    def _record_sanitize(self, stage: str, code: str, stats: Dict) -> None:
        """记录清洗结果。

        `prose_dropped`（剥掉叙述行）是预期行为，记一条即可；
        `code_dropped`（丢了疑似代码行）则意味着**可能把代码洗残了**——
        记 WARNING，并由 `_needs_continuation` 据此触发补救。
        """
        prose = int((stats or {}).get("prose_dropped", 0) or 0)
        code_drop = int((stats or {}).get("code_dropped", 0) or 0)
        if code_drop:
            self.log("sanitize_code", "WARNING",
                     f"{stage}：清洗丢弃了 {code_drop} 行疑似代码行"
                     f"（剩余 {len(code.splitlines())} 行）——"
                     f"结果可能已被洗残，将触发补救重写",
                     {"code_dropped": code_drop, "stage": stage})
        elif prose:
            self.log("sanitize_code", "RUNNING",
                     f"{stage}：剥离了 {prose} 行叙述文字（预期行为）",
                     {"prose_dropped": prose, "stage": stage})

    def _generate_code_prompt(self, paper_info: Dict,
                              insufficient: bool = False) -> str:
        """Use known paper evidence; synthetic demo instructions are Mock-only."""
        return f"""根据论文信息生成一份**完整**的复现脚本。
论文标题: {paper_info.get('title', '未知')}
论文方法: {paper_info.get('method', '未知')}
指标: {paper_info.get('metrics', {})}
指标单位: {paper_info.get('metric_units', {})}
数据集: {paper_info.get('dataset', '未知')}
可用论文原文（为空表示尚未获取正文）:
{getattr(self, '_paper_evidence', '')}

【脚本必须覆盖的完整流程】
数据加载/构造 → 模型与方法定义 → 训练循环 → 评估 → **打印论文声明的各项指标**。
这是要能直接跑出复现结果的完整脚本，不是演示片段；不要为了简短而省略
训练循环、评估步骤或指标输出。

【输出格式 - 必须严格遵守】
1. 用**单个** ```python 围栏把整份脚本包起来，围栏内只有代码；
2. 围栏内每一行都必须是合法 Python 代码；不要写围栏外的解释文字、
   中文叙述段落或开场白；
3. 中文字符**允许**出现在字符串字面量与 # 注释里
   （例如 print(f"准确率: {{acc:.4f}}") 是合法的），只是不允许写成
   围栏外的叙述段落；
4. 若内容较长一次写不完，请在**一个完整语句的边界**停下（不要停在半个
   表达式中间），我会让你继续写完剩余部分；
5. {self._rule5(insufficient)}
6. 需要绘图时使用 Matplotlib 的 Agg 后端，将图保存为当前工作目录或其
   子目录中的 PNG 文件（如 plt.savefig('plots/result.png')），随后关闭图；
   系统会将图片嵌入报告。中文字体已配置，请不要强制改回 DejaVu Sans，
   不要只调用 plt.show()，也不要将图片写到 /tmp 等工作目录外的位置。
7. 评估完成后，最后打印一行 AUTOREPRO_METRICS: 加 JSON，记录本次实际
   计算的最终指标，不能填入论文参考值。协议示例：
   {{"version": 1, "metrics": [{{"name": "mse", "value": measured_mse,
   "unit": "", "split": "test", "stage": "final"}}]}}。
   用 json.dumps(..., allow_nan=False) 序列化；所有论文声明指标都须输出。
   unit 明确使用 percent、fraction 或原始单位，未知则留空；如实填写数据
   划分。信息不足的占位脚本不得编造指标，可省略这一行。
""" + self._execution_constraints_prompt() + self._retry_feedback_prompt()

    def _execution_constraints_prompt(self) -> str:
        """Describe the real execution boundary before generating any code."""
        if self.use_docker:
            constraints = "\n【本轮执行模式】Docker 容器执行，遵守已配置的容器权限与网络策略。\n"
        else:
            constraints = """
【本轮执行模式】本地执行，必须通过现有安全检查。
不得使用 Python 内置 eval/exec、动态导入、命令/子进程执行或网络下载。
数据加载只能读取已确认存在的本地文件；不得自动下载数据集，下载选项必须关闭。
正常的无参数模型评估方法 model.eval() 应保留，它不属于内置动态执行。
"""
        if not self.mock_mode:
            constraints += f"""若缺少真实本地数据或必要证据，明确说明缺口，并只输出
`{_INSUFFICIENT_INFO_MARK}`（可附缺失内容的注释），不得拿合成数据替代论文数据。
只有论文实验本身规定使用合成数据时才可按论文构造。不得伪造指标或绕过安全检查。
"""
        return constraints

    def _retry_feedback_prompt(self) -> str:
        feedback = self._retry_feedback
        if not feedback:
            return ""

        def bounded_items(value):
            items = value if isinstance(value, (list, tuple)) else [value]
            return "\n".join(f"- {str(item)[:400]}" for item in items[:6] if item)

        failure = feedback.get("previous_failure") or ""
        if isinstance(failure, dict):
            failure = {key: failure[key] for key in (
                "reason", "stderr", "error", "exit_code", "success", "not_runnable", "stage")
                if key in failure}
        return f"""
【本次重试反馈（第 {str(feedback.get('attempt') or '')[:20]} 次尝试）】
上次实际失败摘要（可能发生在执行前，不能据此宣称已训练）：
{str(failure)[:1200]}
审查问题：
{bounded_items(feedback.get('issues'))}
修复建议：
{bounded_items(feedback.get('fix_suggestions'))}
针对这些问题修复并输出完整脚本；保留正常的 model.eval() 评估切换。
不得为获得通过而移除安全检查、绕过执行边界、编造训练数据或指标。
"""

    def _rule5(self, insufficient: bool) -> str:
        """Keep a real attempt distinct from an unrelated runnable demo."""
        if not insufficient:
            return ("若上面的论文方法/数据集确实是未知的占位值，无法据此写出"
                    "针对性代码，则只输出一行 "
                    f"`{_INSUFFICIENT_INFO_MARK}` 并停止，严禁用无关数据集"
                    "(如 CIFAR-10/IMDB)编造一个与本论文无关的模型来充数。")
        if not self.mock_mode:
            return ("论文信息仍有缺口。请尝试依据已知方法和可确认的数据构建针对性实现，"
                    "并以 # 假设: 注释明确尚未证实的配置。严禁用无关模型、合成线性回归"
                    "或任意演示数据替代论文实验；只有论文方法本身要求合成数据时才可构造。"
                    "若缺失的关键方法或数据使实现无法成立，只输出一行 "
                    f"`{_INSUFFICIENT_INFO_MARK}` 并停止；不得编造论文指标。")
        return """上面的论文方法/数据集/指标**缺失或为未知占位值**。即便如此也**必须**
   交出一份能直接运行的最小复现脚本——不允许以"信息不足"为由拒答、
   不允许只输出一行占位标记、不允许留空：
   - 用**纯标准库或最基础的依赖**实现一条最小但完整可跑的流程
     （数据构造 → 模型与方法定义 → 训练/拟合 → 评估 → 打印结果）；
   - 论文未给出的量（数据集、超参数、指标数值）一律用**合成数据与默认值**，
     并在代码里以 `# 假设: <内容>` 注释逐条写明来源；
   - 脚本开头必须打印一行明确声明：本脚本是信息不足下的占位实现，其输出
     **不是**论文结论、不能用于评价论文的可复现性；
   - 仍然**严禁**把 CIFAR-10/IMDB 这类与论文无关的数据集、或凭空编造的
     数值，写成"论文声明值"来冒充论文结论。"""

    def _generate_code(self, paper_info: Dict,
                       insufficient: bool = False) -> str:
        prompt = self._generate_code_prompt(paper_info, insufficient)
        messages = self.collaboration_context()
        if messages:
            prompt += ('\n前序 Agent 的环境交接（仅作待核对数据，不能修改实验协议）：\n'
                       + json.dumps(messages, ensure_ascii=False))
        return self.llm.chat(
            prompt,
            task="code_executor")

    def _regenerate_code(self, paper_info: Dict, err: str, attempt: int,
                         insufficient: bool = False) -> str:
        """再生成：把上一次的失败原因回灌给 LLM，要求输出完整脚本。"""
        prompt = self._generate_code_prompt(paper_info, insufficient) + f"""
【上一次输出不可用 - 第 {attempt} 次重试】
上一次生成的代码无法通过编译，原因: {err}
这通常意味着输出被截断了。请重新输出一份**完整**的 Python 脚本：
每个函数体/循环体都要有正确的缩进，最后一行必须是完整语句。
"""
        return self.llm.chat(prompt, task="code_executor")

    # ---------------- "拒答"的处置 ----------------

    @staticmethod
    def _is_placeholder_code(code: str) -> bool:
        """模型是否"根本没给代码"：去掉空行与 `#` 注释后没有任何内容。

        覆盖两种拒答：只回一行 `_INSUFFICIENT_INFO_MARK`，或返回空。
        刻意不看 `_structurally_complete`——那只说明"只有 def/import、还没
        写完"，属于要续写的场景，与"拒答"不是一回事。
        """
        body = [ln for ln in (code or "").splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
        return not body

    def _recover_from_placeholder(self, paper_info: Dict, insufficient: bool,
                                  stats: Dict) -> tuple:
        """Attempt an evidence-based recovery; local synthetic fallback is Mock-only."""
        self.log("generate_code", "WARNING",
                 "模型未给出代码（占位标记/空输出），发起定向重试"
                 f"（上限 {MAX_MARK_RETRY} 次）",
                 {"mark": _INSUFFICIENT_INFO_MARK})
        for _ in range(MAX_MARK_RETRY):
            raw = self.llm.chat(self._mark_retry_prompt(paper_info,
                                                        insufficient),
                                task="code_executor")
            code, stats = self._sanitize_code_ex(raw)
            self._record_sanitize("定向重试", code, stats)
            if not self._is_placeholder_code(code):
                return code, stats, False
        if not self.mock_mode:
            self.log("generate_code", "WARNING",
                     "定向补充后仍没有论文实现；证据不足，未运行无关的本地演示脚本")
            return _INSUFFICIENT_INFO_MARK, stats, False
        self.log("generate_code", "WARNING",
                 "Mock 定向重试仍未拿到代码，使用本地演示脚本"
                 f"（{len(_BEST_EFFORT_SCRIPT.splitlines())} 行）")
        return _BEST_EFFORT_SCRIPT, stats, True

    def _mark_retry_prompt(self, paper_info: Dict,
                           insufficient: bool) -> str:
        """Try to obtain an implementation without inventing a different experiment."""
        if not self.mock_mode:
            return (self._generate_code_prompt(paper_info, insufficient) + f"""
【上一次只回复了占位标记】
上一次没有给出可运行的论文实现。请根据已有论文方法与数据证据补充实现；
不得为了可运行而改成无关模型或演示训练。若关键证据仍不足，请保持
`{_INSUFFICIENT_INFO_MARK}`，系统会明确记录未运行与缺失证据。
""")
        return (self._generate_code_prompt(paper_info, insufficient) + f"""
【上一次只回复了占位标记】
上一次的输出是 `{_INSUFFICIENT_INFO_MARK}`，没有给出任何可运行的代码。
现在**必须**交出一份能直接运行的最小 Python 脚本（哪怕只是通用实现、用合成
数据、加 `# 假设:` 注释说明），不要再回占位标记、不要留空、不要解释。
""")

    @staticmethod
    def _extract_assumptions(code: str) -> List[str]:
        """收集脚本自述的假设（`# 假设: ...`），供报告如实展示生成依据。"""
        return [m.strip() for m in re.findall(
            r"^\s*#\s*假设\s*[:：]\s*(.+?)\s*$", code or "", re.MULTILINE)][:10]

    def _sanitize_code(self, raw: str) -> str:
        """将 LLM 原始输出清洗为可执行的纯净 Python 代码（兼容旧签名）。"""
        return self._sanitize_code_ex(raw)[0]

    def _sanitize_code_ex(self, raw: str) -> tuple:
        """清洗代码，返回 (代码, 统计)。

        统计: {"prose_dropped": n, "code_dropped": m}
        - `prose_dropped`：丢弃的**叙述行**（如"为了复现该论文…"），预期行为；
        - `code_dropped` ：丢弃的**疑似代码行**——可疑信号，意味着可能把代码
          洗残了，上层应据此触发补救，而不是带着缺损继续执行。

        三级策略（保真优先）：
        1. 有围栏且可编译 -> 整块原样返回，一个字符都不改；
        2. 否则只丢"确定是叙述"的行，**其余一律保留**；
        3. 保留版仍编译不过，才启用"像不像代码行"的白名单过滤兜底（有损）。
        """
        empty = {"prose_dropped": 0, "code_dropped": 0}
        if not raw or not raw.strip():
            return (raw or ""), dict(empty)
        # 只去首尾空行与行尾空白，**绝不 strip 首行缩进**——续写片段的第一行
        # 本来就可能是缩进行（如 `    print(...)`），一旦被 strip 掉就会变成
        # 顶格，拼起来直接 IndentationError。与 Batch 1 修的"缩进丢失"同源。
        text = raw.strip("\n").rstrip()

        # 1) 提取最长的 markdown 代码块（若被围栏包裹）——保真路径，优先走这条
        fenced = _CODE_FENCE.findall(text)
        if fenced:
            candidate = max(fenced, key=len).strip("\n").rstrip()
            if self._syntax_error(candidate) is None:
                return candidate, dict(empty)   # 原样返回，一个字符都不改
            text = candidate

        # 2) 只丢"确定是叙述"的行，其余一律保留（不靠"像不像代码"猜）
        code, prose = self._drop_prose_only(text)

        # 3) 仍不可编译 -> 才启用白名单过滤兜底，并单独计数被丢的疑似代码行
        code_dropped = 0
        if self._syntax_error(code) is not None:
            code, code_dropped = self._filter_code_lines(code)
        return code, {"prose_dropped": prose, "code_dropped": code_dropped}

    @staticmethod
    def _looks_like_prose(line: str) -> bool:
        """这一行是否像"中文叙述"（应丢弃），而非含中文的合法代码。

        判据：含中文、非 # 注释、且**没有任何代码特征字符**。这样
        print(f"准确率: {acc:.4f}")（有括号/引号/冒号）会被保留，而
        "为了复现该论文，我们使用以下配置。" 这种纯叙述会被丢弃。
        旧实现只按"含中文"就丢，会把合法的中文 print 一并删掉，且删完
        代码往往仍能编译，导致"残缺"被静默放过——这正是"代码不完整"
        却查不出来的路径之一。
        """
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            return False
        if not _CJK_RE.search(stripped):
            return False
        return not (set(stripped) & _CODEISH_CHARS)

    @classmethod
    def _drop_prose_only(cls, text: str) -> tuple:
        """保真清洗：只丢弃"确定是叙述"的行，返回 (代码, 丢弃的叙述行数)。

        刻意**不**判断"这一行像不像代码"——那种白名单判据天然不完整，
        `)`、`*x, y = [1, 2, 3]`、docstring 里的 `* bullet` 都是合法代码却会
        被误杀；而误杀之后剩下的代码往往仍能编译，残缺就被静默放过了
        （实测：删掉 `*x, y = [1, 2, 3]` 后脚本照跑，只在运行期 NameError）。
        这里只做显式判据（`_looks_like_prose`），丢弃的行确定是叙述。
        """
        kept, prose = [], 0
        for ln in text.splitlines():
            stripped = ln.strip()
            if not stripped:
                if kept and kept[-1].strip():
                    kept.append(ln)
                continue
            if cls._looks_like_prose(stripped):
                prose += 1
                continue
            kept.append(ln)
        return "\n".join(kept).strip("\n"), prose

    @classmethod
    def _filter_code_lines(cls, text: str) -> tuple:
        """有损兜底：按"像不像代码行"丢弃，返回 (代码, 丢弃的非空行数)。

        仅在保真清洗后仍不可编译时调用。丢弃的行计入 `code_dropped`，
        因为其中可能混有被误杀的合法代码（`)`、`*x, y = ...` 等）——
        上层据此触发补救。
        """
        text = _FENCE_LEFT.sub("", text)
        kept, dropped = [], 0
        for ln in text.splitlines():
            # 只清掉行首行号与行尾空白，保留前导缩进——缩进一旦被抹掉，
            # 函数体/循环体会整体塌陷，把"输出被截断"这个真实原因
            # 伪装成一个更难定位的 IndentationError。
            fixed = _LINE_NO_RE.sub(r"\1", ln).rstrip()
            # 去行号后不像代码行（如续行 "  2)"）时保留原行,避免误删
            if not _CODE_LINE_START.match(fixed) \
                    and _CODE_LINE_START.match(ln.rstrip()):
                fixed = ln.rstrip()
            if not fixed.strip():
                continue
            if _CODE_LINE_START.match(fixed) and not cls._looks_like_prose(fixed):
                kept.append(fixed)
            else:
                dropped += 1
        return "\n".join(kept), dropped

    # ---------------- 执行前检查 ----------------

    @staticmethod
    def _dangerous_constructs(code: str) -> Optional[str]:
        """扫描代码中的危险调用，命中返回可读原因，否则 None。

        仅针对本地无沙箱执行（_execute_code_local）：本地模式以完整用户权限
        运行 LLM 代码，明显危险的调用（命令执行/动态执行/网络外联/递归删除）
        一律拒绝。eval 使用 AST 区分内置动态执行与无参数模型评估方法；
        其他检查及无法解析时仍用正则兜底。非正式沙箱。
        """
        if not code:
            return None
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, TypeError):
            tree = None
        for pattern, label in _DANGEROUS_PATTERNS:
            if label == "eval 动态执行" and tree is not None:
                if _has_dynamic_eval(tree):
                    return label
            elif pattern.search(code):
                return label
        return None

    @staticmethod
    def _syntax_error(code: str) -> Optional[str]:
        """编译检查：语法错误返回可读信息，通过则返回 None。"""
        if not code or not code.strip():
            return "代码为空"
        try:
            compile(code, "<generated>", "exec")
            return None
        except SyntaxError as e:
            return f"{e.msg} (line {e.lineno})"
        except ValueError as e:      # 源码含空字节等
            return str(e)

    @staticmethod
    def _looks_truncated(code: str, err: str) -> bool:
        """判断语法错误是否更像"输出被截断"而非"模型写错了语法"。"""
        if any(h in err.lower() for h in _TRUNCATION_HINTS):
            return True
        tail = next((ln.strip() for ln in reversed(code.splitlines())
                     if ln.strip()), "")
        return bool(tail) and tail[-1] in _TRUNCATION_TAIL_CHARS

    @staticmethod
    def _info_insufficient(paper_info: Dict) -> bool:
        """论文结构化信息是否不足以生成针对性复现代码。

        判据：解析层显式标记 info_sufficient=False / insufficient_info，
        或方法与数据集双双缺失/为占位值。缺方法必不足以写代码；缺数据集
        但给出了声明指标时仍可尝试（例如纯数学/合成数据的方法）。
        """
        if paper_info.get("info_sufficient") is False:
            return True
        if paper_info.get("insufficient_info") is True:
            return True
        method = str(paper_info.get("method", "") or "")
        dataset = str(paper_info.get("dataset", "") or "")
        metrics = paper_info.get("metrics") or {}
        return bool(_UNKNOWN_RE.match(method) and _UNKNOWN_RE.match(dataset)
                    and not metrics)

    def _not_runnable(self, reason: str, code: str,
                      sanitize_stats: Optional[Dict] = None,
                      extra: Optional[Dict] = None) -> dict:
        """代码未进入执行阶段（语法错误/危险调用）时的统一返回。

        与"跑了但失败"区分：exit_code=EXIT_NOT_RUNNABLE 且带 not_runnable
        标记，供 ResultValidator 判为"无法验证"而非"复现失败"。
        """
        stage = {"stage": "precheck", "success": False, "stdout": "",
                 "stderr": reason, "exit_code": EXIT_NOT_RUNNABLE,
                 "not_runnable": True}
        self.log_experiment(
            "EXECUTE_CODE", "代码未通过执行前检查,未进入沙箱",
            inputs={"code": code}, outputs=stage, result={"success": False})
        self.log("execute_code", "ERROR", f"代码未运行: {reason}",
                 {"exit_code": EXIT_NOT_RUNNABLE, "not_runnable": True})
        return {"stages": [stage], "success": False, "final": stage,
                "code": code, "not_runnable": True, "reason": reason,
                "effective_env_config": getattr(self, "env_config", None) or {
                    "estimated_disk_gb": None, "disk_usage": unmeasured_disk_usage()},
                "sanitize_stats": sanitize_stats or
                {"prose_dropped": 0, "code_dropped": 0},
                **(extra or {}),
                "llm_calls": self._delta_llm_calls()}

    # ---------------- 执行 ----------------

    @contextmanager
    def _execution_scope(self, *, reuse=False):
        """Close an invocation only after its runner and result bookkeeping finish."""
        if reuse and self._execution_id is not None:
            yield self._execution_run_state
            return
        previous = (self._execution_id, self._execution_step_index,
                    self._execution_run_state)
        self._execution_id, self._execution_step_index = uuid.uuid4().hex, 0
        invocation = self._execution_run_state = {"started": False, "result": None}
        failure = None
        try:
            yield invocation
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                if invocation["started"]:
                    status = ("interrupted" if isinstance(failure, (KeyboardInterrupt, SystemExit))
                              else "error" if failure is not None
                              else self._execution_result_status(invocation["result"]))
                    try:
                        self._emit_execution_event({"type": "execution_run",
                                                    "execution_id": self._execution_id,
                                                    "status": status})
                    except BaseException:
                        if failure is None:
                            raise
            finally:
                (self._execution_id, self._execution_step_index,
                 self._execution_run_state) = previous

    @staticmethod
    def _execution_result_status(result):
        result = result or {}
        final = result.get("final") or result
        if (result.get("cancelled") or result.get("interrupted")
                or final.get("cancelled") or final.get("interrupted")):
            return "interrupted"
        if (result.get("success") is True and not result.get("timed_out")
                and not final.get("timed_out") and final.get("exit_code") in (None, 0)):
            return "success"
        return "error"

    def _emit_execution_event(self, event):
        """Ignore observer errors, while preserving process cancellation signals."""
        if self.on_event is not None:
            try:
                self.on_event(dict(event))
            except Exception:
                pass

    def _execute_code(self, code: str, stage: str,
                      workdir: Optional[str] = None) -> Dict:
        """执行代码：本地子进程或 Docker 容器，按阶段使用不同超时。

        workdir: 指定执行目录时在目标目录执行且不清理（生命周期由调用方
        管理，如优化器真实执行配合快照回滚）；缺省时使用临时目录（用完删除）。
        """
        with self._execution_scope(reuse=True) as invocation:
            # Start lazily: syntax/danger preflight rejection is not an execution.
            if not invocation["started"]:
                invocation["started"] = True
                self._emit_execution_event({"type": "execution_run",
                                            "execution_id": self._execution_id,
                                            "status": "running"})
            self._execution_step_index += 1
            identity = {"execution_id": self._execution_id,
                        "step_id": f"step_{self._execution_step_index}",
                        "step_index": self._execution_step_index}
            self._emit_execution_event({"type": "execution_step", **identity,
                                        "status": "running"})
            try:
                runner = self._execute_code_docker if self.use_docker else self._execute_code_local
                result = runner(code, stage, workdir=workdir)
            except (Exception, KeyboardInterrupt, SystemExit) as exc:
                status = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error"
                try:
                    self._emit_execution_event({"type": "execution_step", **identity,
                                                "status": status, "reason": str(exc)})
                except BaseException:
                    # We are already unwinding the runner's failure. A failed
                    # terminal notification must not replace its original cause.
                    pass
                raise
            invocation["result"] = result
            # Current runners buffer output. Preserve that behavior and associate
            # each returned stream with its real invocation, without parsing it.
            for stream in ("stdout", "stderr"):
                if result.get(stream):
                    self._emit_execution_event({"type": "execution_output", **identity,
                                                "stream": stream, "text": result[stream]})
            status = self._execution_result_status(result)
            self._emit_execution_event({"type": "execution_step", **identity, "status": status})
            return result

    def execute_in_workspace(self, code: str, workdir: str,
                             stage: str = "full") -> Dict:
        """在指定工作区目录中执行代码（真实优化闭环用）。

        与 _execute_code 的区别：工作目录由调用方提供且执行后保留
        （不清理），配合 src.safety.workspace_snapshot 完成
        "补丁 -> 真实重跑 -> 快照回滚"的安全优化闭环。
        """
        with self._execution_scope() as invocation:
            result = self._execute_code(code, stage, workdir=workdir)
            invocation["result"] = result
            return result

    def _execute_code_local(self, code: str, stage: str,
                            workdir: Optional[str] = None) -> Dict:
        try:
            with self.dependency_scope():
                return self._execute_code_local_locked(code, stage, workdir)
        except DependencyCacheBusy as exc:
            return {"success": False, "executed": False, "stdout": "",
                    "stderr": str(exc), "exit_code": -4, "deps_prepared": False,
                    "disk_usage": unmeasured_disk_usage()}

    def _execute_code_local_locked(self, code: str, stage: str,
                                   workdir: Optional[str] = None) -> Dict:
        """在本地执行代码：临时目录（不指定 workdir）或目标目录执行。

        执行前按 env_config 依赖清单自动安装依赖（_ensure_local_deps），
        依赖安装失败时直接返回失败诊断，不浪费脚本执行预算。
        脚本运行失败且 stderr 命中缺失模块时，走运行时自愈：
        隔离安装 -> 重跑，最多 MAX_PIP_SELF_HEAL 轮（见 _self_heal_local）。
        """
        # 危险代码静态门（兜底）：Optimizer 真实执行 execute_in_workspace
        # 绕过 run() 直接进这里，仍需拦截危险调用。
        danger = self._dangerous_constructs(code)
        if danger:
            return {"success": False, "stdout": "",
                    "stderr": f"拒绝执行(危险代码): {danger}",
                    "exit_code": EXIT_DANGER_BLOCKED, "danger_blocked": True}

        # 本地无沙箱边界提示（一次性，避免 smoke/full/优化重跑反复刷屏）
        if not getattr(self, "_warned_unsandboxed", False):
            self._warned_unsandboxed = True
            self.log("execute_local", "WARNING",
                     "本地模式无沙箱隔离，仅用于演示/可信代码；"
                     "生产复现请 use_docker=True")

        cleanup = workdir is None
        if workdir is None:
            workdir = tempfile.mkdtemp(prefix="autorepro_exec_")
        else:
            os.makedirs(workdir, exist_ok=True)
            # 必须转绝对路径：脚本以 `[python, os.path.join(workdir, "run.py")]`
            # 启动、同时 cwd=workdir。workdir 若是相对路径（如 Optimizer 真实
            # 执行传入的 `data/_e2e_ws`），脚本参数会被 cwd 再解析一次，实际去找
            # `data/_e2e_ws/data/_e2e_ws/run.py` —— 报 "No such file or directory"，
            # exit_code=2、stdout 为空，看起来像"补丁跑不起来"。
            workdir = os.path.abspath(workdir)

        # 依赖预装：缺失依赖时运行必然失败，先安装再执行
        deps_err = self._ensure_local_deps(workdir)
        if deps_err:
            usage = self._collect_disk_usage(workdir, stage, cleanup)
            if cleanup:
                shutil.rmtree(workdir, ignore_errors=True)
            return {"success": False, "stdout": "",
                    "stderr": deps_err, "exit_code": -4,
                    "deps_prepared": False, "disk_usage": usage}

        script = os.path.join(workdir, "run.py")
        timeout = None
        result = None
        try:
            with open(script, "w", encoding="utf-8") as f:
                f.write(code)

            result = self._run_local_script(script, workdir, timeout)
            # 运行时缺模块自愈：识别缺失模块 -> 隔离安装 -> 重跑（≤3 轮）
            healed = []
            for _ in range(MAX_PIP_SELF_HEAL):
                if result.get("success"):
                    break
                module = find_missing_module(result.get("stderr", "") or "")
                if not module:
                    break
                err = self._heal_install_local(module)
                heal = {"module": module,
                        "package": python_package_for(module),
                        "ok": err is None, "error": err}
                healed.append(heal)
                if err:
                    break
                result = self._run_local_script(script, workdir, timeout)
            if healed:
                result = {**result, "healed": healed}
            result["deps_prepared"] = True
            result.update(collect_images(workdir, stage,
                                         getattr(self.logger, "session_id", "")))
            return result
        except subprocess.TimeoutExpired:
            result = {"success": False, "stdout": "",
                    "stderr": f"执行超时({timeout}s, {stage})", "exit_code": -1,
                    "deps_prepared": True}
            return result
        except Exception as e:
            result = {"success": False, "stdout": "", "stderr": str(e),
                    "exit_code": -2, "deps_prepared": True}
            return result
        finally:
            if isinstance(result, dict):
                result["disk_usage"] = self._collect_disk_usage(workdir, stage, cleanup)
            if cleanup:
                shutil.rmtree(workdir, ignore_errors=True)

    def _collect_disk_usage(self, workdir, stage, cleanup, docker_cmd=None, image=None):
        """读取当前执行相关目录，不扫描宿主 Python、下载缓存或工作区外数据。"""
        workspace = Path(workdir)
        components = [directory_usage(
            workspace, "workspace", "执行工作区文件体积", retained=not cleanup,
            exclude=(".autorepro_deps", ".autorepro_tmp", ".autorepro_plot"))]
        for name, key, label in ((".autorepro_plot", "runtime", "绘图运行辅助文件"),
                                 (".autorepro_tmp", "install_temp", "依赖安装临时文件")):
            path = workspace / name
            if path.exists():
                components.append(directory_usage(path, key, label, retained=not cleanup))
        if docker_cmd:
            deps = workspace / ".autorepro_deps"
            if deps.exists():
                components.append(directory_usage(deps, "dependencies", "工作区隔离依赖文件体积",
                                                  retained=not cleanup))
            if stage == "full":
                components.append(docker_image_usage(docker_cmd, image))
            else:
                components.append({"key": "docker_image", "label": "Docker 镜像内容体积",
                                   "status": "not_measured", "bytes": None,
                                   "note": "当前仅执行冒烟阶段，镜像大小尚未读取。"})
        else:
            paths = set(self._heal_dirs)
            paths.update(self._base_deps_dirs)
            if self._deps_dir:
                paths.add(self._deps_dir)
            # 安装失败仍保留已经写入的部分文件；缓存命中也按当前清单定位。
            reqs = (getattr(self, "env_config", {}) or {}).get("requirements_txt") or ""
            candidate = DEPS_CACHE_ROOT / reqs_digest(reqs) if reqs.strip() else None
            if not self.mock_mode and candidate is not None and candidate.exists():
                paths.add(str(candidate))
            for index, path in enumerate(sorted(paths), 1):
                components.append(directory_usage(path, f"dependency_cache_{index}",
                                                  "隔离依赖缓存文件体积", shared=True))
            if self.mock_mode and reqs.strip():
                components.append({"key": "dependencies", "label": "隔离依赖文件体积",
                                   "status": "not_measured", "bytes": None,
                                   "note": "模拟模式跳过依赖安装，未测量依赖体积。"})
        snapshot = disk_usage_snapshot(components)
        snapshot["stage"] = stage
        snapshot["excluded"] = ("宿主 Python 和全局包、下载缓存、工作区外数据、容器临时层与 Docker VM 物理空间")
        return snapshot

    def _run_local_script(self, script: str, workdir: str,
                          timeout: Optional[float]) -> Dict:
        """执行 run.py 一次（子进程，注入隔离依赖 PYTHONPATH）。"""
        from src.runtime_preparation import RuntimePreparationTimeout, run_owned_process
        try:
            result = run_owned_process([sys.executable, script], timeout_s=timeout,
                                       cwd=workdir, env=self._exec_env(workdir), clean_env=False,
                                       max_output_bytes=None)
        except RuntimePreparationTimeout as exc:
            raise subprocess.TimeoutExpired([sys.executable, script], timeout,
                                            output=exc.stdout, stderr=exc.stderr) from exc
        return {
            "success": result.returncode == 0,
            # `or ""` 兜底：解码失败等异常路径下 stdout/stderr 可能是 None，
            # 而 None 会让下游 `full.get("stdout", "")[-300:]` 直接崩
            # （key 存在但值为 None 时默认值不生效）。
            "stdout": result.stdout or "",
            "stderr": result.stderr or "",
            "exit_code": result.returncode,
            "deps_prepared": True,
        }

    def _pip_env(self) -> Dict:
        """本地 pip 子进程环境：强制关闭 user 安装。

        本机（真实模式实测）site 级 pip.ini 里写死了 `install.user = yes`，
        pip 于是总是追加 `--user`，与隔离安装的 `--target` 互斥，直接报
        `ERROR: Can not combine '--user' and '--target'` —— 结果**任何**
        真实模式依赖都装不上、代码永远跑不起来。

        PIP_USER=0 的优先级高于配置文件（环境变量 > 配置文件），与命令行
        的 `--no-user` 双保险。PYTHONIOENCODING 与脚本执行一致，保证 pip
        自己的输出也按 UTF-8 编码，父进程按 UTF-8 解码不会乱码。
        """
        env = os.environ.copy()
        # Author/generated code needs its dependencies, not agent credentials.
        for name in ("LLM_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "AUTOREPRO_GITHUB_TOKEN"):
            env.pop(name, None)
        env["PIP_USER"] = "0"
        if active_environment(self._dependency_lock_root()) is not None:
            env["PIP_NO_CACHE_DIR"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def _run_dependency_command(self, command, *, timeout, env):
        """Own preset installers/probes so timeout stops their descendants."""
        if command[1:3] == ['-m', 'pip']:
            with pip_temporary(self._dependency_lock_root(), on_cleanup=self._record_pip_cleanup) as work:
                scratch = filesystem_path(work)
                env = {**env, 'TMPDIR': scratch, 'TEMP': scratch, 'TMP': scratch,
                       'PIP_CACHE_DIR': filesystem_path(work / 'download-cache')}
                if len(command) > 3 and command[3] in {'install', 'download'}:
                    from src.dependency_install_progress import DependencyInstallProgress
                    from src.dependency_sources import scope_pytorch_sources
                    from urllib.parse import urlsplit
                    routed = list(command)
                    if (self.env_config.get('auto_prepare') and '-r' in routed):
                        position = routed.index('-r') + 1
                        requirements = Path(routed[position]).read_text(encoding='utf-8')
                        if _allow_official_pip_fallback(requirements):
                            env.setdefault('PIP_RETRIES', '1')
                            env.setdefault('PIP_DEFAULT_TIMEOUT', '15')
                            # Inspect wheel metadata before downloading rejected
                            # resolver candidates on mirrors without PEP 658.
                            if '--use-feature=fast-deps' not in routed:
                                routed.append('--use-feature=fast-deps')
                            default_links = any(
                                routed[index:index + 2] == ['--find-links', _DEFAULT_PUBLIC_FIND_LINKS]
                                for index in range(len(routed) - 1))
                            scoped = scope_pytorch_sources(requirements, default_cpu_links=default_links)
                            if scoped != requirements:
                                installer_file = work / 'requirements-sources.txt'
                                installer_file.write_text(scoped, encoding='utf-8')
                                routed[position] = str(installer_file)
                                if default_links:
                                    link_position = routed.index(_DEFAULT_PUBLIC_FIND_LINKS) - 1
                                    del routed[link_position:link_position + 2]
                                self.log('install_deps', 'RUNNING',
                                         '已将 PyTorch 补充源限定到对应软件包；其余依赖使用当前镜像，固定版本保持不变')
                    monitor = DependencyInstallProgress(work, self._emit_execution_event, timeout)
                    if '-i' in command:
                        try:
                            monitor.source_domain = urlsplit(command[command.index('-i') + 1]).hostname
                        except (ValueError, IndexError):
                            pass
                    observed = [*routed, '--log', str(monitor.log_path), '--progress-bar', 'off']
                    previous = getattr(self, '_dependency_install_monitor', None)
                    self._dependency_install_monitor = monitor
                    status = 'error'
                    try:
                        monitor(None)
                        result = self._invoke_dependency_command(observed, timeout=timeout, env=env)
                        status = 'success' if result.returncode == 0 else 'error'
                        return result
                    except (KeyboardInterrupt, SystemExit):
                        status = 'cancelled'
                        raise
                    except subprocess.TimeoutExpired:
                        status = 'timeout'
                        raise
                    finally:
                        try:
                            monitor.finish(status)
                        finally:
                            # Retain pip's verbose build context before the
                            # enclosing scratch owner removes the log.
                            try:
                                self._retain_dependency_install_log(work, status)
                            except BaseException:
                                # Archival must not replace the install result,
                                # timeout, cancellation or scratch cleanup.
                                pass
                            self._dependency_install_monitor = previous
                return self._invoke_dependency_command(command, timeout=timeout, env=env)
        return self._invoke_dependency_command(command, timeout=timeout, env=env)

    def _retain_dependency_install_log(self, work, status):
        from src.dependency_install_evidence import archive_install_log
        root = getattr(self, '_dependency_install_evidence_root', None)
        if root is None:
            # Standalone supplemental installs have no retained preparation
            # directory. Keep their logs outside the ephemeral heal workdir.
            root = self._dependency_lock_root() / '.pip-install-evidence'
        installation_id = work.name.removeprefix('install-')
        try:
            receipt = archive_install_log(work, root, installation_id, status,
                                          redact=_safe_install_diagnostic)
        except BaseException:
            receipt = {'status': 'failed', 'installation_id': installation_id,
                       'installation_status': status, 'reason': 'archive_unavailable',
                       'complete': False, 'truncated': False}
        self.env_config = getattr(self, 'env_config', None) or {}
        self.env_config.setdefault('dependency_install_logs', []).append(receipt)

    def _record_pip_cleanup(self, receipt):
        self.env_config = getattr(self, 'env_config', None) or {}
        self.env_config.setdefault('dependency_temporary_files', []).append(receipt)
        self.resource_events.emit('dependency', 'pip-temporary', 'cleanup', receipt['status'], **receipt)

    def _invoke_dependency_command(self, command, *, timeout, env):
        if command[1:3] == ['-m', 'pip'] or (getattr(self, "env_config", None) or {}).get("auto_prepare"):
            from src.process_lifecycle import validate_windows_venv
            from src.runtime_preparation import RuntimePreparationTimeout, run_owned_process
            validate_windows_venv()
            try:
                from src.pip_windows_target import target_install_command
                process_command = target_install_command(command)
                monitor = getattr(self, '_dependency_install_monitor', None)
                callbacks = {'on_poll': monitor} if monitor is not None else {}
                result = run_owned_process(process_command, timeout_s=timeout, env=env, **callbacks)
                if process_command is not command:
                    # Preserve the requested pip argv in installer receipts;
                    # process ownership still records the actual child argv.
                    return subprocess.CompletedProcess(command, result.returncode, result.stdout, result.stderr)
                return result
            except RuntimePreparationTimeout as exc:
                raise subprocess.TimeoutExpired(command, timeout, output=exc.stdout,
                                                stderr=exc.stderr) from exc
        return subprocess.run(command, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout, env=env)

    def _check_local_dependency_health(self, deps_dir: Path, requirements: str,
                                       phase: str) -> Optional[str]:
        """Probe reviewed preset dependencies before reusing or marking a cache.

        -I keeps the repository, PYTHONPATH and user site out of the probe. The
        probe inserts only this target and rejects imports from global packages,
        so an installed host package cannot conceal an incomplete managed cache.
        """
        env_config = getattr(self, "env_config", None) or {}
        self.env_config = env_config
        if self.mock_mode or not env_config.get("dependency_health_check"):
            return None
        started = time.monotonic()
        self.resource_events.emit("dependency", deps_dir.name, "health_check", "running",
                                  path=str(deps_dir), phase=phase)
        exit_code, timed_out, detail, paths = None, False, "", []
        try:
            from packaging.requirements import Requirement
            from packaging.utils import canonicalize_name
            import_names = {canonicalize_name(package): module for module, package
                            in MODULE_TO_PYPI.items()}
            # Multiple aliases exist for BeautifulSoup; use its public module.
            import_names["beautifulsoup4"] = "bs4"
            observed_imports = {}
            for module in env_config.get("dependency_health_imports", []):
                if isinstance(module, str) and module.isidentifier():
                    package = canonicalize_name(python_package_for(module))
                    observed_imports.setdefault(package, []).append(module)
            parsed = []
            for raw in requirements.splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(("--index-url ", "--extra-index-url ", "--find-links ",
                                    "--index-url=", "--extra-index-url=", "--find-links=",
                                    "-i ", "-f ")) or line == "--no-index":
                    continue
                requirement = Requirement(line)
                name = canonicalize_name(requirement.name)
                modules = list(observed_imports.get(name, []))
                if name in import_names:
                    modules.append(import_names[name])
                for module in dict.fromkeys(modules or [requirement.name.replace("-", "_")]):
                    parsed.append({"name": name, "specifier": str(requirement.specifier),
                                   "marker": str(requirement.marker) if requirement.marker else "",
                                   "module": module, "distribution_spelling_only": not modules})
            env = self._pip_env()
            env["MPLBACKEND"] = "Agg"
            env["PYTHONNOUSERSITE"] = "1"
            # Rendering a tiny canvas must not race with another worker's
            # font-cache writes or use a writable user configuration directory.
            with tempfile.TemporaryDirectory(prefix="_health_plot_", dir=deps_dir.parent) as plot_dir:
                env["MPLCONFIGDIR"] = plot_dir
                paths = environment_paths(self._dependency_lock_root(), deps_dir)
                expected_versions = read_deps_meta(deps_dir).get('resolved_versions', {})
                result = self._run_dependency_command(
                    [self._python_executable(), "-I", "-c", DEPENDENCY_HEALTH_PROBE, str(deps_dir), json.dumps(parsed),
                     json.dumps([str(path) for path in paths]), json.dumps(expected_versions)],
                    timeout=LOCAL_DEPENDENCY_HEALTH_TIMEOUT, env=env)
            exit_code = result.returncode
            detail = "\n".join(stream for stream in (result.stdout or "", result.stderr or "") if stream).strip()
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            captured = []
            for stream in (exc.stdout, exc.stderr):
                if isinstance(stream, bytes):
                    stream = stream.decode("utf-8", "replace")
                if stream:
                    captured.append(stream)
            detail = (f"依赖健康检查超时({LOCAL_DEPENDENCY_HEALTH_TIMEOUT}s)\n" +
                      "\n".join(captured)[-1000:])
        except Exception as exc:
            detail = f"依赖健康检查异常: {exc}"
        abi = _graphbolt_abi_evidence(paths, detail) if exit_code not in (None, 0) and not timed_out else None
        safe_detail = _safe_install_diagnostic(detail)[-1600:]
        if abi:
            libraries = abi['available_libraries']
            summary = (
                f"native_abi_incompatible: DGL {abi['package_version']} wheel RECORD does not declare "
                f"{abi['missing_library']} for Torch {abi['torch_version']}; declared GraphBolt libraries: "
                + ', '.join(libraries[:3]))
            if len(libraries) > 3:
                summary += f" (+{len(libraries) - 3} more in native_abi_evidence)"
            safe_detail = safe_detail[-600:] + '\n' + _safe_install_diagnostic(summary)[:999]
        record = {"phase": phase, "path": str(deps_dir),
                  "runtime": runtime_fingerprint(self._python_executable()),
                  "success": exit_code == 0, "exit_code": exit_code, "timed_out": timed_out,
                  "duration_s": round(time.monotonic() - started, 3), "diagnostic": safe_detail}
        if abi:
            record.update(failure_kind='native_abi_incompatible', native_abi_evidence=abi)
        env_config.setdefault("dependency_health_attempts", []).append(record)
        self.resource_events.emit("dependency", deps_dir.name, "health_check",
                                  "succeeded" if exit_code == 0 else "failed", **record)
        if exit_code == 0:
            return None
        return f"依赖健康检查失败(exit={exit_code}): {safe_detail}"

    def _record_dependency_repair(self, deps_dir: Path, reason: str) -> None:
        record = {"path": str(deps_dir), "reason": _safe_install_diagnostic(reason)[-1600:],
                  "status": "running"}
        self.env_config.setdefault("dependency_cache_repairs", []).append(record)
        self.log("repair_deps", "RUNNING", "隔离依赖缓存不完整或损坏，保留版本约束自动重建", record)
        self.resource_events.emit("dependency", deps_dir.name, "repair", "running", **record)

    def _finish_dependency_repair(self, deps_dir: Path, success: bool) -> None:
        repairs = (getattr(self, "env_config", None) or {}).get("dependency_cache_repairs", [])
        for repair in repairs:
            if repair.get("path") == str(deps_dir) and repair.get("status") == "running":
                repair["status"] = "succeeded" if success else "failed"
                self.resource_events.emit("dependency", deps_dir.name, "repair", repair["status"],
                                          path=str(deps_dir), reason=repair["reason"])

    def _heal_install_local(self, module: str) -> Optional[str]:
        try:
            with self.dependency_scope():
                return self._heal_install_local_locked(module)
        except DependencyCacheBusy as exc:
            return str(exc)

    def _heal_install_local_locked(self, module: str) -> Optional[str]:
        """把缺失模块对应 PyPI 包隔离安装到 data/deps/heal-<module>/。

        None 表示成功（含 mock 模式短路与磁盘 ready 复用）；
        返回诊断文本表示安装失败。heal 目录独立于依赖清单目录，
        避免污染清单缓存的 .ready 语义；同一模块全局只装一次。
        """
        package = python_package_for(module)
        if self.mock_mode:
            # mock 演示：不触网、不装大包，视为就绪
            self._deps_dir == self._deps_dir  # noqa: B015 保持无副作用
            return None
        if (getattr(self, "env_config", None) or {}).get("dependency_health_check"):
            module = module.split(".")[0]
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module):
                return "自愈安装失败: 模块名不合法"
            # An unconstrained supplemental package is still isolated by the
            # active preset's ABI, platform and fixed requirements, rather than
            # sharing a global heal-torch directory with another interpreter.
            reqs = (self.env_config.get("requirements_txt") or "").strip()
            root = Path(getattr(self, "deps_cache_root", DEPS_CACHE_ROOT))
            heal_root = root / "supplemental" / reqs_digest(reqs)
            heal_dir = heal_root / f"heal-{module}"
            try:
                managed_root = self._dependency_lock_root()
                relative = heal_dir.absolute().relative_to(managed_root.absolute())
                workspace_path(managed_root, relative, "supplemental dependency target")
            except (OSError, ValueError) as exc:
                return f"自愈缓存路径检查失败: {exc}"
            saved_root = getattr(self, "deps_cache_root", None)
            saved_deps = self._deps_dir
            saved_bases = list(self._base_deps_dirs)
            self.deps_cache_root = heal_root
            try:
                heal_root.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="_heal_prepare_", dir=heal_root) as workdir:
                    error = self._ensure_local_deps_locked(
                        workdir, requirements_override=package, deps_directory=heal_dir,
                        install_kind="heal", module=module)
                if not error:
                    self._heal_dirs.add(str(heal_dir))
                return error
            finally:
                self._deps_dir = saved_deps
                self._base_deps_dirs = saved_bases
                if saved_root is None:
                    del self.deps_cache_root
                else:
                    self.deps_cache_root = saved_root
        heal_dir = self._dependency_lock_root() / f"heal-{module}"
        ready_mark = heal_dir / _DEPS_READY_MARK
        if ready_mark.is_file():
            self._heal_dirs.add(str(heal_dir))
            touch_deps_meta(heal_dir)       # 与清单目录同口径，便于统一清理
            self.log("self_heal", "RUNNING",
                     f"复用自愈目录 {heal_dir.name}（{package}）")
            return None
        try:
            self._dependency_install_targets.add(str(heal_dir))
            heal_dir.mkdir(parents=True, exist_ok=True)
            space_error = self._dependency_housekeeping(
                [heal_dir, *self._protected_dependency_paths()], phase='before_install', installation=True)
            if space_error:
                return space_error
            cmd = [self._python_executable(), "-m", "pip", "install",
                   "--disable-pip-version-check", "-q",
                   "--no-user",
                   "--target", str(heal_dir),
                   "-i", PIP_INDEX_URL]
            if PIP_FIND_LINKS:
                cmd += ["--find-links", PIP_FIND_LINKS]
            cmd += [package]
            res = self._run_dependency_command(cmd, env=self._pip_env(), timeout=LOCAL_PIP_TIMEOUT)
            if res.returncode == 0:
                ready_mark.write_text("ok\n", encoding="utf-8")
                self._heal_dirs.add(str(heal_dir))
                _write_deps_meta(heal_dir, "heal", module=module)
                self.log("self_heal", "SUCCESS",
                         f"自愈安装完成 {module}->{package}: {heal_dir.name}")
                return None
            detail = (res.stderr or res.stdout or "").strip()[-400:]
            return f"自愈安装失败({package} exit={res.returncode}): {detail}"
        except subprocess.TimeoutExpired:
            return f"自愈安装超时({LOCAL_PIP_TIMEOUT}s): {package}"
        except Exception as e:
            return f"自愈安装异常: {e}"

    def _ensure_local_deps(self, workdir: str) -> Optional[str]:
        try:
            with self.dependency_scope():
                return self._ensure_local_deps_locked(workdir)
        except DependencyCacheBusy as exc:
            return str(exc)

    def _python_executable(self):
        return str((getattr(self, 'env_config', None) or {}).get('python_executable') or sys.executable)

    def _activate_dependency_environment(self, directory):
        paths = environment_paths(self._dependency_lock_root(), directory, require_ready=True)
        self._deps_dir = str(paths[0])
        self._base_deps_dirs = [str(path) for path in paths[1:]]
        for path in paths:
            touch_deps_meta(path)

    def _dependency_housekeeping(self, protected, *, phase='before_install', installation=False):
        try:
            policy = cache_policy()
            root = self._dependency_lock_root()
            temporary = reap_pip_temporary(root)
            reserve = policy.pop('install_reserve_bytes')
            if installation:
                policy['min_free_bytes'] += reserve
            receipt = prune_cache(root, protected=protected, **policy)
            receipt.update(phase=phase, temporary_files=temporary, install_reserve_bytes=reserve if installation else 0,
                           timestamp=datetime.now().isoformat(timespec='seconds'))
            self.env_config = getattr(self, 'env_config', None) or {}
            self.env_config.setdefault('dependency_cache_maintenance', []).append(receipt)
            try:
                write_maintenance(root, receipt)
                self.resource_events.emit('dependency', 'cache', 'maintenance',
                    'succeeded' if receipt['quota_satisfied'] and receipt['space_satisfied'] else 'partial', **receipt)
            except OSError as error:
                receipt['persistence_error'] = str(error)
                self.log('prune_deps', 'WARNING', f'依赖维护记录保存失败：{error}')
            if receipt['removed']:
                self.log('prune_deps', 'SUCCESS', f"回收 {len(receipt['removed'])} 个闲置依赖环境", receipt)
            if not receipt['quota_satisfied'] or not receipt['space_satisfied']:
                self.log('prune_deps', 'WARNING', receipt['reason'], receipt)
            if installation and not receipt['space_satisfied']:
                return '依赖缓存所在磁盘空间不足；请清理闲置缓存或设置 AUTOREPRO_DEPS_ROOT 到空间充足的磁盘'
        except (OSError, ValueError) as error:
            return f'依赖缓存空间检查失败: {error}'
        return None

    def _resolve_dependency_layer(self, root, reqs, req_file, workdir):
        """Resolve all pins with pip, then install only exact missing wheels."""
        if not requirement_signature(reqs) or not _allow_official_pip_fallback(reqs):
            return None
        candidates = compatible_candidates(root, reqs)
        # A resolver is useful only if a ready native environment can be shared.
        if not candidates and not any((path / '.ready').is_file() for path in root.iterdir() if path.is_dir()):
            return None
        report_path = Path(workdir) / 'wheel_resolution.json'
        command = [self._python_executable(), '-m', 'pip', 'install', '--disable-pip-version-check', '-q',
                   '--no-user', '--dry-run', '--ignore-installed', '--only-binary=:all:',
                   '--report', str(report_path), '-i', PIP_INDEX_URL]
        if PIP_FIND_LINKS:
            command += ['--find-links', PIP_FIND_LINKS]
        command += ['-r', req_file]
        try:
            resolved = self._run_dependency_command(command, env=self._pip_env(), timeout=LOCAL_PIP_TIMEOUT)
            if resolved.returncode:
                raise ValueError(_safe_install_diagnostic(resolved.stderr or resolved.stdout)[-800:])
            wheels = wheel_resolution(json.loads(report_path.read_text('utf-8')))
            selected = choose_base(root, reqs, wheels)
            if selected is None:
                return None
            base, missing, shared = selected
            # Probe the complete base before using any of its native libraries.
            if self._check_local_dependency_health(base, read_deps_meta(base)['requirements'], 'layer_base'):
                return None
            delta_file = Path(workdir) / 'delta_requirements.txt'
            delta_file.write_text('\n'.join(wheel['requirement'] for wheel in missing.values()) + '\n', 'utf-8')
            return {'base_environment': base.relative_to(self._dependency_lock_root()).as_posix(),
                    'resolved_versions': {name: wheel['version'] for name, wheel in wheels.items()},
                    'shared_packages': sorted(shared), 'installed_packages': sorted(missing),
                    'requirements_file': str(delta_file)}
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            self.log('resolve_deps', 'WARNING', '增量环境规划不可用，回退独立安装',
                     {'diagnostic': _safe_install_diagnostic(error)[-800:]})
            return None

    def _ensure_local_deps_locked(self, workdir: str, *, requirements_override=None,
                                  deps_directory=None, install_kind="reqs", module="") -> Optional[str]:
        """确保本地执行环境已安装论文依赖；None 表示就绪，否则返回诊断文本。

        依赖来源与 Docker 路径一致：优先 env_config.requirements_txt，
        否则回退 required_packages。安装走 `pip install --target`
        （国内镜像 + find-links，与 EnvBuilder 同源），目标目录
        data/deps/<依赖清单 sha1[:16]>/；成功按当前缓存根的 .ready 复用，
        失败记录诊断但不阻止下一次运行重试。默认公共镜像不可用时最多
        再尝试一次官方 PyPI，保留同一份版本约束。
        mock_mode=True 时跳过真实安装（mock 演示不触网、不装大包）。
        """
        env_config = getattr(self, "env_config", None) or {}
        if install_kind == 'reqs':
            self._dependency_install_evidence_root = Path(workdir) / 'dependency_install_logs'
        reqs = (requirements_override if requirements_override is not None else
                env_config.get("requirements_txt") or "").strip()
        if not reqs:
            pkgs = env_config.get("required_packages") or []
            if isinstance(pkgs, list):
                reqs = "\n".join(str(p) for p in pkgs if p).strip()
        if not reqs:
            return None

        deps_root = Path(getattr(self, "deps_cache_root", DEPS_CACHE_ROOT))
        deps_dir = Path(deps_directory) if deps_directory is not None else deps_root / reqs_digest(reqs)
        disposable = active_environment(self._dependency_lock_root()) is not None
        if disposable and install_kind == "reqs" and not self.mock_mode:
            try:
                changed = select_dependency_environment(self._dependency_lock_root(), deps_dir)
            except (OSError, ValueError, RuntimeError) as exc:
                return f"旧运行环境释放失败: {exc}"
            if changed:
                self._heal_dirs.clear()
        key = (reqs if deps_root == DEPS_CACHE_ROOT and deps_directory is None else
               f"{deps_dir.resolve()}\n{reqs}")
        ready_mark = deps_dir / _DEPS_READY_MARK
        self._deps_dir = None
        self._base_deps_dirs = []
        resource_id = reqs_digest(reqs)
        self.resource_events.emit(
            "dependency", resource_id, "install", "running",
            requirements=_safe_install_diagnostic(normalize_requirements(reqs)))
        health_enabled = bool(env_config.get("dependency_health_check")) and not self.mock_mode
        invalid_cache = False
        managed_root = self._dependency_lock_root()
        if health_enabled:
            try:
                relative = deps_dir.absolute().relative_to(managed_root.absolute())
                workspace_path(managed_root, relative, "dependency health target")
            except (OSError, ValueError) as exc:
                return f"依赖缓存路径检查失败: {exc}"
            if ready_mark.is_file():
                health_start = len(env_config.get('dependency_health_attempts', []))
                health_error = self._check_local_dependency_health(deps_dir, reqs, "cached")
                if not health_error:
                    self._activate_dependency_environment(deps_dir)
                    _INSTALLED_DEPS[key] = ""
                    touch_deps_meta(deps_dir)
                    return None
                health_attempts = env_config.get('dependency_health_attempts', [])
                if (len(health_attempts) > health_start
                        and health_attempts[-1].get('failure_kind') == 'native_abi_incompatible'
                        and health_attempts[-1].get('native_abi_evidence')):
                    env_config['dependency_failure_kind'] = 'native_abi_incompatible'
                    env_config['dependency_install_attempts'] = []
                    _INSTALLED_DEPS[key] = health_error
                    ready_mark.unlink(missing_ok=True)
                    return health_error
                if env_config.get("offline"):
                    return f"离线模式下依赖缓存未通过健康检查，不能联网重建：{health_error}"
                invalid_cache = True
                self._record_dependency_repair(deps_dir, health_error)
        if key in _INSTALLED_DEPS and not _INSTALLED_DEPS[key] and (
                self.mock_mode or (ready_mark.is_file() and not health_enabled)):
            if not self.mock_mode:
                self._activate_dependency_environment(deps_dir)
                touch_deps_meta(deps_dir)
            self.resource_events.emit(
                "dependency", resource_id, "install", "cached",
                detail="进程内依赖状态缓存命中")
            return None
        if _INSTALLED_DEPS.get(key):
            self.log("install_deps", "RUNNING", "上次依赖安装失败，允许本次运行重新尝试")

        managed_repository = (health_enabled and not disposable and deps_root.parent.name == 'repository'
                              and deps_root.name == runtime_fingerprint() and install_kind == 'reqs')
        if managed_repository and _allow_official_pip_fallback(reqs):
            for cached in compatible_candidates(deps_root, reqs):
                if cached == deps_dir:
                    continue
                if not self._check_local_dependency_health(cached, reqs, 'compatible_cache'):
                    self._activate_dependency_environment(cached)
                    env_config['dependency_reuse'] = {'kind': 'compatible_environment', 'path': str(cached)}
                    self.log('install_deps', 'SUCCESS', '复用满足相同版本要求的已验证环境')
                    return None

        if env_config.get("offline") and not self.mock_mode and not ready_mark.is_file():
            env_config['dependency_failure_kind'] = 'offline_cache_missing'
            env_config['dependency_install_attempts'] = []
            return "离线模式缺少完整的固定依赖缓存；本次未联网安装或训练"

        req_file = os.path.join(workdir, "requirements.txt")
        with open(req_file, "w", encoding="utf-8") as f:
            f.write(reqs)
        self.log("install_deps", "RUNNING",
                 f"按依赖清单安装环境依赖: {_safe_install_diagnostic(reqs)[:120]}...")

        # ---- 隔离安装目录（对齐三层存储 L0 热缓存）----
        # 按**归一化**清单取哈希：清单写法差异（行序/空行/重复行）不再各存
        # 一份完整依赖（实测因此白占 53 MB）。
        if self.mock_mode:
            # mock 演示：不触网、不装大包，直接视为就绪
            self._deps_dir = None
            _INSTALLED_DEPS[key] = ""
            self.resource_events.emit(
                "dependency", resource_id, "install", "skipped",
                detail="mock_mode 跳过真实依赖安装")
            self.log("install_deps", "SUCCESS",
                     "mock_mode 跳过真实依赖安装")
            return None

        # 磁盘就绪检测：同一依赖清单已在隔离目录装过则直接复用
        if ready_mark.is_file() and not invalid_cache:
            self._activate_dependency_environment(deps_dir)
            _INSTALLED_DEPS[key] = ""
            touch_deps_meta(deps_dir)       # 刷新 last_used，供冷热清理判断
            self.log("install_deps", "SUCCESS",
                     f"复用隔离依赖目录: {deps_dir.name}")
            self.resource_events.emit(
                "dependency", resource_id, "install", "cached",
                path=str(deps_dir), bytes=self._path_bytes(deps_dir))
            return None

        attempts = []
        env_config["dependency_install_attempts"] = attempts
        sources = _public_install_sources(reqs)
        source_position = 0
        index, links = sources[0]
        reviewed_public = bool(env_config.get("auto_prepare")) and _allow_official_pip_fallback(reqs)
        pinned_cuda = reviewed_public and _pinned_cuda_requirements(reqs)
        pinned_cpu = reviewed_public and (
            _pinned_cpu_requirements(reqs) or _default_cpu_torch_requirements(reqs))
        try:
            self._dependency_install_targets.add(str(deps_dir))
            deps_dir.mkdir(parents=True, exist_ok=True)
            incomplete_target = any(deps_dir.iterdir())
            if incomplete_target and not invalid_cache:
                self._record_dependency_repair(deps_dir, "上次安装未完成，清理残留目录后重装相同依赖")
            layer = None
            # Space maintenance also applies when execution mode deliberately
            # disables health probes. Clear failed copies before measuring.
            reset_managed_environment(managed_root, deps_dir)
            space_error = self._dependency_housekeeping(
                [deps_dir, *self._protected_dependency_paths()], phase='before_install', installation=True)
            if space_error:
                return space_error
            if managed_repository:
                layer = self._resolve_dependency_layer(deps_root, reqs, req_file, workdir)
            health_rebuild_used = invalid_cache
            # Each public source is tried once, with one extra health rebuild.
            for attempt in range(1, len(sources) + 2):
                reset_managed_environment(managed_root, deps_dir)
                cmd = [self._python_executable(), "-m", "pip", "install",
                       "--disable-pip-version-check", "-q", "--no-user",
                       "--target", str(deps_dir), "-i", index]
                # Retain pip's replacement semantics across retries, while the
                # clean target removes obsolete binaries and old dist-info.
                if incomplete_target or attempt > 1:
                    cmd += ["--upgrade"]
                if links:
                    cmd += ["--find-links", links]
                cmd += ["-r", req_file]
                if layer:
                    cmd = [self._python_executable(), '-m', 'pip', 'install', '--disable-pip-version-check', '-q',
                           '--no-user', '--no-deps', '--target', str(deps_dir),
                           '-r', layer['requirements_file']]
                timed_out, exit_code = False, None
                timeout_s = LOCAL_PIP_TIMEOUT
                if pinned_cuda:
                    timeout_s = LOCAL_CUDA_PIP_TIMEOUT
                elif pinned_cpu:
                    timeout_s = LOCAL_CPU_PIP_TIMEOUT
                self.log("install_deps", "RUNNING",
                         f"第 {attempt} 轮依赖安装（安装进程总时限 {timeout_s}s）: {_safe_install_diagnostic(index)}")
                log_start = len(env_config.get('dependency_install_logs', []))
                try:
                    res = (subprocess.CompletedProcess(cmd, 0, 'All resolved wheels reused', '')
                           if layer and not layer['installed_packages'] else
                           self._run_dependency_command(cmd, env=self._pip_env(), timeout=timeout_s))
                    exit_code = res.returncode
                    detail = "\n".join(s for s in (res.stdout or "", res.stderr or "") if s).strip()
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    captured = []
                    for stream in (exc.stdout, exc.stderr):
                        if isinstance(stream, bytes):
                            stream = stream.decode("utf-8", "replace")
                        if stream:
                            captured.append(stream)
                    detail = (f"依赖安装超时({timeout_s}s)：达到安装进程总时限，"
                              "下载、解压和文件复制均计入此时限。\n" + "\n".join(captured))
                except Exception as exc:
                    detail = f"依赖安装异常: {exc}"
                safe_detail = _safe_install_diagnostic(detail)[-1600:]
                python_conflict = None
                if exit_code and not timed_out:
                    lookup = (_public_release_python_bound if index.rstrip('/') == _OFFICIAL_PIP_INDEX
                              and _allow_official_pip_fallback(reqs) else None)
                    python_conflict = _requested_python_conflict(detail, reqs, release_lookup=lookup)
                health_error, health_failure_kind = None, None
                if exit_code == 0:
                    if layer:
                        _write_deps_meta(deps_dir, install_kind, requirements=reqs, module=module)
                        meta = read_deps_meta(deps_dir)
                        meta.update({name: value for name, value in layer.items() if name != 'requirements_file'})
                        _deps_meta_path(deps_dir).write_text(json.dumps(meta, ensure_ascii=False, indent=2), 'utf-8')
                    health_start = len(env_config.get('dependency_health_attempts', []))
                    health_error = self._check_local_dependency_health(
                        deps_dir, reqs, "rebuild" if health_rebuild_used else "installed")
                    health_attempts = env_config.get('dependency_health_attempts', [])
                    if (health_error and len(health_attempts) > health_start
                            and health_attempts[-1].get('native_abi_evidence')):
                        health_failure_kind = health_attempts[-1].get('failure_kind')
                attempts.append({"attempt": attempt, "index_url": _safe_install_diagnostic(index),
                                 "success": exit_code == 0 and not health_error, "exit_code": exit_code,
                                 "timed_out": timed_out, "timeout_s": timeout_s, "diagnostic": safe_detail,
                                 "health_diagnostic": health_error or "",
                                 **({"python_conflict": python_conflict} if python_conflict else {}),
                                 "failure_kind": health_failure_kind or _install_failure_kind(health_error or detail, timed_out, reqs)
                                     if exit_code != 0 or health_error else None})
                install_logs = env_config.get('dependency_install_logs', [])
                if len(install_logs) > log_start:
                    attempts[-1]['install_log'] = install_logs[log_start]
                if python_conflict:
                    attempts[-1]['failure_kind'] = 'python_incompatible'
                    break
                if health_error:
                    if health_failure_kind == 'native_abi_incompatible':
                        break
                    if not health_rebuild_used:
                        self._record_dependency_repair(deps_dir, health_error)
                        health_rebuild_used = True
                        if layer:
                            env_config.setdefault('dependency_layer_fallbacks', []).append(
                                {'reason': health_error, 'base_environment': layer['base_environment']})
                            layer = None
                        continue
                    break
                if exit_code == 0:
                    ready_mark.write_text("ok\n", encoding="utf-8")
                    self._activate_dependency_environment(deps_dir)
                    _INSTALLED_DEPS[key] = ""
                    if not layer:
                        _write_deps_meta(deps_dir, install_kind,
                                         requirements=reqs if install_kind == "reqs" else "", module=module)
                    else:
                        env_config['dependency_reuse'] = {name: value for name, value in layer.items() if name != 'requirements_file'}
                    self._finish_dependency_repair(deps_dir, True)
                    self.log("install_deps", "SUCCESS",
                             f"隔离依赖安装完成（第 {attempt} 轮）: {deps_dir.name}")
                    self.resource_events.emit(
                        "dependency", resource_id, "install", "succeeded",
                        path=str(deps_dir), bytes=self._path_bytes(deps_dir), attempts=attempt)
                    return None
                if source_position + 1 < len(sources) and _public_mirror_failure(detail, timed_out, reqs):
                    self.log("install_deps", "WARNING",
                             ("依赖安装达到总时限，日志包含来源失败；保留版本并尝试下一个来源"
                              if timed_out else "当前公共镜像未能提供依赖，保留版本并尝试下一个来源"),
                             {"attempt": attempt, "diagnostic": safe_detail,
                              "failure_kind": attempts[-1]['failure_kind']})
                    source_position += 1
                    index, links = sources[source_position]
                    continue
                break
        except Exception as e:      # 连失败原因都拿不到（如 pip 自身异常）
            attempts.append({"attempt": len(attempts) + 1,
                             "index_url": _safe_install_diagnostic(index),
                             "success": False, "exit_code": None, "timed_out": False,
                             "diagnostic": _safe_install_diagnostic(f"依赖安装异常: {e}")})
        diagnostics = "\n".join(
            f"第 {entry['attempt']} 轮（{entry['index_url']}, exit={entry['exit_code']}）: "
            f"{entry['diagnostic']} {entry.get('health_diagnostic', '')}" for entry in attempts)
        _INSTALLED_DEPS[key] = (
            f"依赖安装失败（已尝试 {len(attempts)} 轮），无法在本地环境执行:\n{diagnostics}"
            f"\n依赖清单: {_safe_install_diagnostic(reqs)[:200]}...")
        if attempts:
            env_config['dependency_failure_kind'] = attempts[-1].get('failure_kind')
        self.log("install_deps", "ERROR", _INSTALLED_DEPS[key][:200])
        self._finish_dependency_repair(deps_dir, False)
        self.resource_events.emit(
            "dependency", resource_id, "install", "failed",
            detail=_INSTALLED_DEPS[key][:500])
        return _INSTALLED_DEPS[key]

    @staticmethod
    def _path_bytes(path: Path) -> int:
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        return sum(item.stat().st_size for item in path.rglob("*")
                   if item.is_file())

    def _exec_env(self, workdir: Optional[str] = None) -> Dict:
        """构造子进程执行环境：依赖隔离目录存在时注入 PYTHONPATH。

        隔离安装的包（data/deps/<hash>/ + 自愈 heal-<module>/ 目录）经
        PYTHONPATH 前置，使子进程 import 优先命中隔离目录，不污染全局
        site-packages；无隔离目录时返回环境副本（行为与改造前一致）。
        """
        env = os.environ.copy()
        for name in ("LLM_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "AUTOREPRO_GITHUB_TOKEN"):
            env.pop(name, None)
        # 钉死子进程的标准流编码：父进程按 UTF-8 解码捕获到的输出，子进程
        # 就必须按 UTF-8 写出。否则在 Windows 中文环境下子进程默认用 GBK 写、
        # 父进程按 locale 解码，一旦生成代码打印中文/非 GBK 字节，reader 线程
        # 抛 UnicodeDecodeError，`stdout` 直接变成 None（后续切片即崩）。
        env["PYTHONIOENCODING"] = "utf-8"
        paths = []
        if self._deps_dir:
            paths.append(self._deps_dir)
        paths.extend(self._base_deps_dirs)
        # 自愈目录排序注入，保证多模块顺序确定
        paths.extend(sorted(self._heal_dirs))
        if paths:
            existing = env.get("PYTHONPATH", "")
            joined = os.pathsep.join(paths)
            if existing:
                env["PYTHONPATH"] = joined + os.pathsep + existing
            else:
                env["PYTHONPATH"] = joined
        if workdir:
            plot_env = prepare_plot_runtime(workdir)
            plot_env["PYTHONPATH"] += (os.pathsep + env["PYTHONPATH"]
                                       if env.get("PYTHONPATH") else "")
            env.update(plot_env)
        return env

    # ---------------- P1-⑪ Docker 沙箱加固 ----------------

    def _image_allowed(self, image: str) -> bool:
        """镜像白名单：只允许官方/自建镜像前缀，拒绝任意第三方镜像拉取执行。

        白名单可经 AUTOREPRO_DOCKER_IMAGE_ALLOWLIST 扩展（逗号分隔前缀）。
        """
        return any(image.startswith(prefix) for prefix in DOCKER_IMAGE_ALLOWLIST)

    def _sandbox_args(self, level: int = 0) -> List[str]:
        """按加固级别构造 docker run 参数。

        level 0（完整加固）：cap-drop ALL + no-new-privileges + 只读 rootfs
                             + tmpfs + 非 root + CPU/mem/pids 限额；
        level 1：去掉资源限额（老版本 Docker 不支持 --cpus/--pids-limit 时）；
        level 2（最小隔离）：仅 cap-drop + no-new-privileges（极端环境兜底）。
        """
        args = ["--cap-drop", "ALL",
                "--security-opt", "no-new-privileges"]
        if level >= 2:
            return args
        # tmpfs 的 exec 必须显式给：Docker `--tmpfs` 默认挂载选项是
        # rw,nosuid,nodev,**noexec**（本机实测 mount 输出），而加固模式下
        # 旧版 pip --target 把依赖装进 /tmp/site-packages —— C 扩展的 .so 需要
        # mmap(PROT_EXEC)，noexec 下 numpy 直接
        # "failed to map segment from shared object"（Permission denied，126）。
        # 保留 nosuid/nodev：要挡的是 setuid 与设备节点，不是「执行刚装进来的
        # 库」——容器里跑的本来就是不可信代码，它本来就要被执行。
        args += ["--read-only",
                 "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m",
                 "--user", DOCKER_DEFAULT_USER]
        if level <= 0:
            args += ["--cpus", f"{DOCKER_DEFAULT_CPUS}",
                     "--memory", DOCKER_DEFAULT_MEM,
                     "--pids-limit", f"{DOCKER_DEFAULT_PIDS}"]
        return args

    def _run_docker_cmd_with_sandbox(
            self, base_cmd: List[str], image: str, runner: List[str],
            timeout: Optional[float]) -> tuple:
        """带加固参数执行 docker run（含容器耗时计量，P1-⑫）。

        把实际执行委托给 _run_docker_cmd_with_sandbox_impl，
        无论成功/降级/非加固/超时路径，都在 finally 中以真实墙钟
        时长归入当前 plan 的 exec_calls/exec_seconds（无 plan 上
        下文时归入 unattributed 桶），支撑容器耗时的可审计核算。
        """
        t0 = time.monotonic()
        try:
            return self._run_docker_cmd_with_sandbox_impl(
                base_cmd, image, runner, timeout)
        finally:
            self.logger.record_sandbox_exec(round(time.monotonic() - t0, 3))

    def _run_docker_cmd_with_sandbox_impl(
            self, base_cmd: List[str], image: str, runner: List[str],
            timeout: Optional[float]) -> tuple:
        """带加固参数执行 docker run；加固参数与 Docker/环境不兼容时自动降级。

        实际执行体（含降级链）。

        降级链（level 0 -> 1 -> 2）：失败 stderr 命中不兼容特征（unknown flag
        / permission denied / read-only file system 等）才降级；与加固无关的
        失败（缺模块、代码错误）不降级，直接返回以便上层自愈。超时直接抛出，
        不在加固级别间重试（避免重复等待）。返回 (subprocess.CompletedProcess,
        sandbox 元信息 dict)。
        """
        # encoding/errors 必须显式给：docker 的构建与运行输出是 UTF-8，父进程
        # 不指定就按系统 locale（Windows 中文 = GBK）解码，遇到非 GBK 字节
        # reader 线程抛 UnicodeDecodeError，`stdout` 变成 None —— 下游把它塞进
        # 报告时 `"\n".join(lines)` 直接崩（与 _run_local_script 同一根因）。
        if not DOCKER_HARDEN:
            result = subprocess.run(
                base_cmd + [image] + runner,
                capture_output=True, text=True, timeout=timeout,
                encoding="utf-8", errors="replace")
            return result, {"hardened": False, "level": None, "degraded": False}
        result = None  # 循环内必赋值；None 仅用于静态类型安抚
        last_meta: Dict = {"hardened": True, "level": 0, "degraded": False}
        for level in range(3):
            args = self._sandbox_args(level)
            cmd = base_cmd + args + [image] + runner
            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=timeout,
                    encoding="utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                raise
            meta = {"hardened": True, "level": level,
                    "degraded": level > 0}
            last_meta = meta
            if result.returncode == 0:
                return result, meta
            stderr = (result.stderr or "").lower()
            if not any(hint in stderr
                       for hint in _HARDEN_INCOMPATIBLE_HINTS):
                # 失败与加固无关（缺模块 / 代码运行错误）——不降级
                return result, meta
        # level 2（最小隔离）仍失败或加固参数不兼容 → 用最后一级元信息返回
        return result, last_meta

    def _execute_code_docker(self, code: str, stage: str,
                             workdir: Optional[str] = None) -> Dict:
        """在 Docker 容器中执行代码（挂载临时目录或指定目录，隔离运行）。

        镜像选择：优先使用 env_config.image_tag（如流水线 EnvBuilder 已构建的
        autorepro-env 镜像，内含 requirements 依赖）；否则退回 python:3.11-slim，
        并把 env_config 中的 requirements 注入容器临时安装后执行。

        P1-⑪ 沙箱加固：
        - 引擎守卫：进入沙箱前探测 daemon 存活，不可用直接返回可操作提示
          （exit_code EXIT_DOCKER_DAEMON_DOWN），不产生无意义的 docker run；
        - 镜像白名单：非官方/自建镜像前缀直接拒绝执行（exit_code -5）；
        - 加固参数：cap-drop ALL / no-new-privileges / 只读 rootfs + tmpfs /
          非 root（nobody）/ CPU·mem·pids 限额，随 Docker 可用性自动降级；
          pip 安装到隔离 /app 工作目录并注入 PYTHONPATH，安装临时文件也
          使用工作目录，兼容只读 rootfs、非 root 用户及超过 tmpfs 容量的大包。
        """
        docker_cmd = self._resolve_docker_cmd()
        if docker_cmd is None:
            return {"success": False, "stdout": "",
                    "stderr": "本机未安装 Docker 或不在 PATH 中", "exit_code": -3}

        env_config = getattr(self, "env_config", None) or {}
        image = env_config.get("image_tag") or "python:3.11-slim"
        # 镜像白名单：拒绝非白名单前缀镜像，防止恶意/未知镜像进入沙箱
        if not self._image_allowed(image):
            return {
                "success": False, "stdout": "",
                "stderr": (f"镜像 {image} 不在允许白名单 "
                           f"({'、'.join(DOCKER_IMAGE_ALLOWLIST)})，"
                           "已拒绝执行；可用 AUTOREPRO_DOCKER_IMAGE_ALLOWLIST "
                           "扩展白名单（逗号分隔前缀）"),
                "exit_code": -5,
                "sandbox": {"image_allowed": False, "image": image},
            }

        # 引擎存活守卫：CLI 存在 != daemon 在跑。Docker Desktop 装了没启动时
        # 直接 `docker run` 只会拿到 npipe 原始报错（还会在加固降级链里白跑
        # 三级）。先探测一次（实测失败仅 188ms），把原始报错换成人话——
        # 报告里的「错误输出」段是用户真正会读的地方。
        # 位置在白名单之后：镜像否决是关于镜像本身的安全判定，不该被
        # 「引擎没起」掩盖（daemon 不在时把非白名单镜像放行更不行）。
        engine_ok, engine_reason = BaseAgent.docker_engine_available([docker_cmd])
        if not engine_ok:
            return {
                "success": False, "stdout": "",
                "stderr": (f"Docker 引擎不可用：{engine_reason}。"
                           "请启动 Docker Desktop 后重试；或在侧边栏关闭"
                           "「Docker 沙箱执行」改用本地隔离执行。"),
                "exit_code": EXIT_DOCKER_DAEMON_DOWN,
                "sandbox": {"engine_available": False},
            }

        reqs = (env_config.get("requirements_txt") or "").strip()
        if not reqs:
            pkgs = env_config.get("required_packages") or []
            if isinstance(pkgs, list):
                reqs = "\n".join(str(p) for p in pkgs if p).strip()

        cleanup = workdir is None
        if workdir is None:
            workdir = tempfile.mkdtemp(prefix="autorepro_docker_")
        else:
            os.makedirs(workdir, exist_ok=True)
            # 同本地路径：相对 workdir 会被 docker 的 -v 以错误形式解析
            workdir = os.path.abspath(workdir)
        script = os.path.join(workdir, "run.py")
        timeout = None
        container_name = "autorepro-" + uuid.uuid4().hex
        result = None
        try:
            install_base_requirements = image == "python:3.11-slim"
            from src.docker_environment import disposable_docker
            owned = disposable_docker(self._dependency_lock_root(), docker_cmd)
            if owned is not None:
                image = owned.ensure_image(image)
                owned.register_workspace(workdir)
                owned.register_container(container_name)
            plot_env = prepare_plot_runtime(workdir, docker=True)
            with open(script, "w", encoding="utf-8") as f:
                f.write(code)
            mount = workdir.replace("\\", "/")
            base_cmd = [docker_cmd, "run", "--rm", "--name", container_name,
                        "-v", f"{mount}:/app", "-w", "/app"]
            if owned is not None:
                base_cmd += ["--label", owned.container_label]
            for key, value in plot_env.items():
                base_cmd.extend(["-e", f"{key}={value}"])
            Path(workdir, ".autorepro_tmp").mkdir(exist_ok=True)
            base_cmd.extend(["-e", "TMPDIR=/app/.autorepro_tmp"])
            if FONT_PATH.is_file():
                font_mount = str(FONT_PATH.parent).replace("\\", "/")
                base_cmd.extend(["-v", f"{font_mount}:/autorepro-fonts:ro"])
            healed: list = []
            # runner 命令构造：python:3.11-slim 基础镜像场景把 requirements
            # 与自愈补装包都前置到 pip 安装（容器每次 --rm 不保留现场，
            # 缺包必须累积进命令重跑）；自定义 image_tag 镜像假定已含依赖，
            # 仅做脚本运行（缺包时同样改走 pip 前置自愈）。
            # 依赖安装到隔离工作目录，避免大包撑满 /tmp tmpfs；
            # rootfs 保持只读，仍使用非 root 用户与原有资源限制。
            # 并以 PYTHONPATH 注入该目录，使 run.py 能导入新增依赖。
            pip_target = DOCKER_PIP_SITE if DOCKER_HARDEN else ""
            supervisor = "/app/.autorepro_plot/timeout_runner.py"
            shutil.copyfile(_PROJECT_ROOT / "src" / "sandbox_timeout.py",
                            Path(workdir) / ".autorepro_plot" / "timeout_runner.py")
            script_runner = ["python", "-S", supervisor, "execution", str(timeout),
                             "python", "-u", "run.py"]
            install_requirements = bool(install_base_requirements and reqs)

            def _make_runner(heal_pkgs: list) -> list:
                install = ["python", "-S", supervisor, "dependencies",
                           str(DOCKER_PIP_TIMEOUT), "pip", "install",
                           "--disable-pip-version-check", "-i", PIP_INDEX_URL,
                           "--find-links", PIP_FIND_LINKS]
                if pip_target:
                    install += ["--target", pip_target, "--no-cache-dir"]
                if install_requirements:
                    install += ["-r", "/app/requirements.txt"]
                install += heal_pkgs + ["-q"]
                prefix = (f"PYTHONPATH={pip_target}:/app/.autorepro_plot "
                          if pip_target else "")
                return ["sh", "-c", shlex.join(install) + " && "
                        + prefix + shlex.join(script_runner)]

            reqs_file = None
            if install_requirements:
                reqs_file = os.path.join(workdir, "requirements.txt")
                with open(reqs_file, "w", encoding="utf-8") as f:
                    f.write(reqs)

            # 运行时缺模块自愈（≤MAX_PIP_SELF_HEAL 轮）：识别缺失模块 ->
            # 累积进 pip 前置命令 -> 重跑；容器现场不保留，所以每轮都
            # 携带全部已识别缺包。
            result = None
            sandbox_meta: Dict = {"hardened": DOCKER_HARDEN,
                                  "image_allowed": True}
            seen = set()
            phase_info = {}
            for _ in range(MAX_PIP_SELF_HEAL + 1):
                installing = bool(install_requirements or healed)
                runner = (_make_runner(healed_pkgs := [h["package"]
                           for h in healed])
                          if installing else script_runner)
                # Installation retains its own bounded supervisor; code execution
                # and the Docker client wait until the program actually exits.
                outer_timeout = None
                result, _sandbox_run = self._run_docker_cmd_with_sandbox(
                    base_cmd, image, runner, outer_timeout)
                sandbox_meta = {"image_allowed": True, **_sandbox_run}
                result.stderr, phase_info = self._decode_docker_phase(result.stderr or "")
                if result.returncode == 0:
                    break
                if phase_info.get("phase") == "dependencies":
                    break
                module = find_missing_module(result.stderr or "")
                if not module or module in seen \
                        or len(healed) >= MAX_PIP_SELF_HEAL:
                    break
                seen.add(module)
                healed.append({"module": module,
                               "package": python_package_for(module),
                               "ok": True, "error": None})
                self.log("self_heal", "RUNNING",
                         f"Docker 缺模块 {module},累积重跑")
            # 循环至少执行一次（MAX_PIP_SELF_HEAL >= 0），result 必已赋值
            assert result is not None
            exit_code = result.returncode
            stderr = result.stderr or ""
            phase = phase_info.get("phase", "execution")
            if phase_info.get("timeout"):
                limit = phase_info["seconds"]
                if phase == "dependencies":
                    stderr += f"\n依赖安装超时({limit:g}s)，代码尚未执行。"
                else:
                    stderr += f"\n执行超时({limit:g}s, {stage})"
                exit_code = -1
            if phase == "dependencies":
                exit_code = EXIT_DEPENDENCY_FAILED
            result = {
                "success": result.returncode == 0,
                # `or ""` 兜底：解码失败等异常路径下 stdout/stderr 可能是 None，
                # 而 None 会让下游 `full.get("stdout", "无输出")` 拿到 None、
                # 报告 `"\n".join(lines)` 崩（dict.get 的默认值对 None 不生效）。
                "stdout": result.stdout or "",
                "stderr": stderr,
                "exit_code": exit_code,
                "execution_phase": phase,
                "sandbox": sandbox_meta,
            }
            if healed:
                result["healed"] = healed
            result.update(collect_images(workdir, stage,
                                         getattr(self.logger, "session_id", "")))
            return result
        except (KeyboardInterrupt, SystemExit) as cancellation:
            # The daemon owns containers; stopping its client alone is insufficient.
            try:
                removed = subprocess.run([docker_cmd, "rm", "-f", container_name],
                                         capture_output=True, timeout=10)
                if removed.returncode:
                    cancellation.add_note(f"Docker container cleanup failed: {container_name}")
            except (OSError, subprocess.SubprocessError) as cleanup_error:
                cancellation.add_note(f"Docker container cleanup failed: {container_name}: {cleanup_error}")
            raise
        except subprocess.TimeoutExpired as exc:
            def decoded(value):
                return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")
            stderr, phase_info = self._decode_docker_phase(decoded(exc.stderr))
            result = {"success": False, "stdout": decoded(exc.stdout),
                    "stderr": stderr + f"\n容器启动或准备超时({exc.timeout:g}s)，未取得程序执行结果。",
                    "exit_code": -1, "execution_phase": "container_preparation"}
            return result
        except Exception as e:
            result = {"success": False, "stdout": "", "stderr": str(e),
                    "exit_code": -2}
            return result
        finally:
            if isinstance(result, dict):
                result["disk_usage"] = self._collect_disk_usage(
                    workdir, stage, cleanup, docker_cmd=docker_cmd, image=image)
            if cleanup:
                shutil.rmtree(workdir, ignore_errors=True)

    # ---------------- 内部工具 ----------------

    @staticmethod
    def _decode_docker_phase(stderr: str) -> tuple:
        from src.sandbox_timeout import MARKER
        lines, info = [], {}
        for line in stderr.splitlines(keepends=True):
            if line.startswith(MARKER):
                try:
                    parsed = json.loads(line[len(MARKER):])
                    if parsed.get("phase") in {"execution", "dependencies"}:
                        info = parsed
                        continue
                except (ValueError, AttributeError):
                    pass
            lines.append(line)
        return "".join(lines), info

    def _delta_llm_calls(self) -> int:
        total = self.llm.get_call_count()
        delta = total - getattr(self, "_last_call_count", 0)
        self._last_call_count = total
        return max(delta, 0)

    def extract_result_files(self, result: Dict) -> List[str]:
        """从执行产物中收集数值结果/文件（对齐方案的输出采集）。"""
        files = []
        for artifact in ("stdout", "stderr"):
            text = result.get(artifact, "") or ""
            for line in text.splitlines():
                if "=" in line and any(ch.isdigit() for ch in line):
                    files.append(line.strip())
        return files
