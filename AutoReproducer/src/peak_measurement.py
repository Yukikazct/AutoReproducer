"""Measure the peak memory of a real training process tree with the standard library.

A resource assessment that only projects a static estimate cannot say whether the
author's command fits this machine. This module samples the process tree that the
repository runner actually started, so the report can quote observed peaks instead
of a placeholder:

  RAM  -> working set (Windows) / resident set (POSIX), summed over the tree, max kept
  VRAM -> ``nvidia-smi --query-compute-apps`` per-process usage for the same PIDs

Every failure is recorded in the receipt and never raised: a machine without a
queryable GPU, or a step that ends before the first sample, must still run.
"""
import os
import shutil
import subprocess
import threading

SAMPLE_INTERVAL_S = 1.0
NVIDIA_SMI_TIMEOUT_S = 3
RAM_METHOD = 'process_tree_working_set'
VRAM_METHOD = 'nvidia_smi_compute_apps'


if os.name == 'nt':
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    TH32CS_SNAPPROCESS = 0x00000002
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    MAX_PATH = 260

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
                    ('PrivateUsage', ctypes.c_size_t)]

    class _ProcessEntry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD),
                    ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.POINTER(ctypes.c_ulong)),
                    ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD),
                    ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD),
                    ('szExeFile', ctypes.c_char * MAX_PATH)]

    _PROTOTYPES = {}

    def _kernel32():
        kernel = _PROTOTYPES.get('kernel')
        if kernel is not None:
            return kernel
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        # Default restypes are c_int, which truncates 64-bit HANDLEs.
        kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel.Process32First.restype = wintypes.BOOL
        kernel.Process32First.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessEntry)]
        kernel.Process32Next.restype = wintypes.BOOL
        kernel.Process32Next.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessEntry)]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        _PROTOTYPES['kernel'] = kernel
        return kernel

    def _memory_info():
        call = _PROTOTYPES.get('memory')
        if call is not None:
            return call
        call = getattr(_kernel32(), 'K32GetProcessMemoryInfo', None)
        if call is None:
            call = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        call.restype = wintypes.BOOL
        call.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD]
        _PROTOTYPES['memory'] = call
        return call

    def _process_memory(handle):
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not _memory_info()(handle, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)

    def _open_process(pid):
        kernel = _kernel32()
        # GetProcessMemoryInfo needs the query right plus VM_READ; a limited query
        # handle is only a fallback for processes that deny the wider right.
        handle = kernel.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, int(pid))
        if not handle:
            handle = kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        return handle or None

    def _close_handle(handle):
        try:
            _kernel32().CloseHandle(handle)
        except (OSError, ValueError):
            pass

    def process_table():
        """Map parent pid to its direct children using a Toolhelp snapshot."""
        kernel = _kernel32()
        snapshot = kernel.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snapshot or snapshot == INVALID_HANDLE_VALUE:
            return {}
        children = {}
        try:
            entry = _ProcessEntry()
            entry.dwSize = ctypes.sizeof(entry)
            present = kernel.Process32First(snapshot, ctypes.byref(entry))
            while present:
                children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
                present = kernel.Process32Next(snapshot, ctypes.byref(entry))
        finally:
            _close_handle(snapshot)
        return children

    def process_memory(pid):
        handle = _open_process(pid)
        if not handle:
            return None
        try:
            return _process_memory(handle)
        finally:
            _close_handle(handle)
else:
    _PAGE_SIZE = os.sysconf('SC_PAGE_SIZE') if hasattr(os, 'sysconf') else 4096

    def process_table():
        children = {}
        try:
            entries = os.listdir('/proc')
        except OSError:
            return {}
        for name in entries:
            if not name.isdigit():
                continue
            try:
                with open(f'/proc/{name}/stat', 'rb') as stream:
                    stat = stream.read()
            except OSError:
                continue
            # The command name may contain spaces and parentheses; the parent pid
            # is the second integer after the final ')'. Field 2 is state, field 4 ppid.
            tail = stat[stat.rfind(b')') + 2:].split()
            if len(tail) < 2:
                continue
            try:
                children.setdefault(int(tail[1]), []).append(int(name))
            except ValueError:
                continue
        return children

    def process_memory(pid):
        try:
            with open(f'/proc/{int(pid)}/statm', 'rb') as stream:
                fields = stream.read().split()
            resident = int(fields[1]) * _PAGE_SIZE
        except (OSError, IndexError, ValueError):
            return None
        peak = resident
        try:
            with open(f'/proc/{int(pid)}/status', 'rb') as stream:
                for line in stream:
                    if line.startswith(b'VmHWM:'):
                        peak = max(peak, int(line.split()[1]) * 1024)
                        break
        except (OSError, IndexError, ValueError):
            pass
        return resident, peak


def process_tree(pid, table=None):
    """Return the pid itself plus every live descendant."""
    table = process_table() if table is None else table
    found, pending = {int(pid)}, [int(pid)]
    while pending:
        for child in table.get(pending.pop(), ()):
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def _nvidia_vram():
    """Per-pid GPU memory in bytes, or an empty map when the host has no NVIDIA GPU."""
    executable = shutil.which('nvidia-smi')
    if not executable:
        return {}, 'nvidia-smi 不可用'
    try:
        completed = subprocess.run(
            [executable, '--query-compute-apps=pid,used_memory',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=NVIDIA_SMI_TIMEOUT_S, shell=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    except (OSError, subprocess.SubprocessError) as exc:
        return {}, f'nvidia-smi 查询失败：{exc}'
    if completed.returncode != 0:
        return {}, 'nvidia-smi 查询被拒绝：' + (completed.stderr or '').strip()[:200]
    usage = {}
    for line in (completed.stdout or '').splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        try:
            usage[int(parts[0])] = int(float(parts[1])) * 1024**2
        except ValueError:
            continue
    return usage, ''


class PeakSampler:
    """Sample a running process tree on a background thread.

    ``stop()`` returns the receipt; a sampler that observed nothing reports
    ``status='unavailable'`` with the reason instead of a zero.
    """

    def __init__(self, pid, interval_s=SAMPLE_INTERVAL_S, vram=True):
        self.pid = int(pid)
        self.interval_s = interval_s
        self.vram = vram
        self.peak_ram_bytes = None
        self.peak_vram_bytes = None
        self.samples = 0
        self.ram_samples = 0
        self.vram_samples = 0
        self.failures = []
        self.vram_reason = ''
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        try:
            self._thread = threading.Thread(target=self._loop, name='autorepro-peak-sampler',
                                            daemon=True)
            self._thread.start()
        except RuntimeError as exc:  # pragma: no cover - thread creation is host dependent
            self.failures.append(f'采样线程未能启动：{exc}')
            self._thread = None
        return self

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self.sample()

    def sample(self):
        try:
            table = process_table()
            pids = process_tree(self.pid, table)
            memory = {pid: process_memory(pid) for pid in pids}
            resident = sum(values[0] for values in memory.values() if values)
            if resident:
                self.ram_samples += 1
                self.peak_ram_bytes = max(self.peak_ram_bytes or 0, resident)
            if self.vram and self.samples % 5 == 0:
                # nvidia-smi costs tens of milliseconds; every fifth sample keeps
                # the peak resolution at a few seconds without loading the host.
                usage, reason = _nvidia_vram()
                if reason:
                    self.vram_reason = reason
                total = sum(bytes_used for pid, bytes_used in usage.items() if pid in pids)
                if total:
                    self.vram_samples += 1
                    self.peak_vram_bytes = max(self.peak_vram_bytes or 0, total)
            self.samples += 1
        except Exception as exc:  # A sampler must never disturb the measured run.
            if len(self.failures) < 5:
                self.failures.append(f'{type(exc).__name__}: {exc}')

    def stop(self):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        return self.receipt()

    def receipt(self):
        measured = self.ram_samples > 0 or self.vram_samples > 0
        receipt = {'status': 'measured' if measured else 'unavailable',
                   'peak_ram_bytes': self.peak_ram_bytes,
                   'peak_vram_bytes': self.peak_vram_bytes,
                   'samples': self.samples, 'ram_samples': self.ram_samples,
                   'vram_samples': self.vram_samples,
                   'interval_s': self.interval_s,
                   'ram_method': RAM_METHOD,
                   'vram_method': VRAM_METHOD if self.vram_samples else None}
        if not measured:
            receipt['reason'] = ('进程在首次采样前已结束' if not self.samples
                                 else '采样期间未取得进程内存读数')
        if self.vram_samples == 0 and self.vram_reason:
            receipt['vram_reason'] = self.vram_reason
        if self.failures:
            receipt['failures'] = list(self.failures)
        return receipt
