"""Apply the four-core CPU contract before importing numerical libraries."""
import os
import sys

_network_guard=False
_network_attempts=0


def block_network():
    """Deny networking during fitting/prediction, including third-party code."""
    global _network_guard
    if _network_guard:return
    def audit(event,args):
        global _network_attempts
        if event in {'socket.connect','socket.sendto','socket.getaddrinfo','http.client.connect','urllib.Request'}:
            _network_attempts+=1
            raise RuntimeError('Prediction runtime network access is disabled')
    sys.addaudithook(audit)
    _network_guard=True


def network_policy():
    return {'runtime_network_blocked':_network_guard,'blocked_network_attempts':_network_attempts}


def configure():
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['JAX_ENABLE_X64'] = 'true'
    if hasattr(os,'sched_getaffinity'):
        allowed=sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,allowed[:4])
    elif sys.platform=='win32':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        handle=kernel.GetCurrentProcess()
        mask,system=ctypes.c_size_t(),ctypes.c_size_t()
        kernel.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
        kernel.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
        if not kernel.GetProcessAffinityMask(handle,ctypes.byref(mask),ctypes.byref(system)):
            raise OSError(ctypes.get_last_error(),'Cannot read CPU affinity')
        cpus=[i for i in range(64) if mask.value & (1<<i)][:4]
        if not kernel.SetProcessAffinityMask(handle,sum(1<<i for i in cpus)):
            raise OSError(ctypes.get_last_error(),'Cannot enforce four-core limit')


def peak_memory_bytes():
    if sys.platform=='win32':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in
                ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
        kernel=ctypes.WinDLL('kernel32'); psapi=ctypes.WinDLL('psapi')
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        c=Counters(); c.cb=ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb):
            raise OSError('Cannot read peak memory')
        return int(c.PeakWorkingSetSize)
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=='darwin' else value*1024)
