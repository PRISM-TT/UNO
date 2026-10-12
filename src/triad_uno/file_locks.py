"""OS-backed shared/exclusive locks for persistent host admission.

POSIX uses flock unchanged. Windows uses LockFileEx on one common byte range;
closing the file or terminating its process releases the lock on either OS.
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    import ctypes
    import errno
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _lock = _kernel.LockFileEx
    _lock.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _lock.restype = wintypes.BOOL
    _unlock = _kernel.UnlockFileEx
    _unlock.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_Overlapped),
    ]
    _unlock.restype = wintypes.BOOL

    class _WindowsFlock:
        LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8

        @staticmethod
        def flock(file, operation):
            fd = file if isinstance(file, int) else file.fileno()
            handle = msvcrt.get_osfhandle(fd)
            overlapped = _Overlapped()
            # A conversion releases the old lock first, matching HostSlots'
            # explicitly non-atomic conversion and subsequent profile recheck.
            if not _unlock(handle, 0, 1, 0, ctypes.byref(overlapped)):
                code = ctypes.get_last_error()
                if code != 158:  # ERROR_NOT_LOCKED is normal for a new handle.
                    raise ctypes.WinError(code)
            if operation == _WindowsFlock.LOCK_UN:
                return
            if operation & ~(
                _WindowsFlock.LOCK_SH | _WindowsFlock.LOCK_EX | _WindowsFlock.LOCK_NB
            ):
                raise ValueError("unsupported file lock operation")
            mode = operation & (_WindowsFlock.LOCK_SH | _WindowsFlock.LOCK_EX)
            if mode not in (_WindowsFlock.LOCK_SH, _WindowsFlock.LOCK_EX):
                raise ValueError("choose a shared or exclusive file lock")
            flags = 2 if mode == _WindowsFlock.LOCK_EX else 0
            if operation & _WindowsFlock.LOCK_NB:
                flags |= 1  # LOCKFILE_FAIL_IMMEDIATELY
            if not _lock(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
                code = ctypes.get_last_error()
                if code == 33:  # ERROR_LOCK_VIOLATION
                    raise BlockingIOError(errno.EAGAIN, "file lock is held")
                raise ctypes.WinError(code)

    fcntl = _WindowsFlock()
