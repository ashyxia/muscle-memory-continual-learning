"""Conditional Windows PCIe ASPM power guard for CUDA model training.

Temporarily disables PCI Express Link State Power Management (ASPM = 0 / Off)
on AC power only while CUDA training is active, then restores the user's prior
AC ASPM setting automatically via ref-counted context manager + `atexit`.
"""

from __future__ import annotations

import atexit
import contextlib
import re
import subprocess
import sys
import threading
from typing import Iterator

_LOCK = threading.Lock()
_REFCOUNT = 0
_SAVED_AC_ASPM: int | None = None
_ATEXIT_REGISTERED = False


def query_ac_pcie_aspm() -> int | None:
    """Return current AC PCIe ASPM index (0=Off, 1=Moderate, 2=Max), or None if unavailable."""
    if sys.platform != "win32":
        return None
    try:
        proc = subprocess.run(
            ["powercfg", "/query", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "ASPM"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        m = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", proc.stdout)
        return int(m.group(1), 16) if m else None
    except Exception:
        return None


def set_ac_pcie_aspm(value: int) -> bool:
    """Set AC PCIe ASPM index on SCHEME_CURRENT and activate it. Fails safely."""
    if sys.platform != "win32":
        return False
    try:
        r1 = subprocess.run(
            ["powercfg", "/setacvalueindex", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "ASPM", str(int(value))],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r1.returncode != 0:
            return False
        r2 = subprocess.run(
            ["powercfg", "/setactive", "SCHEME_CURRENT"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return r2.returncode == 0
    except Exception:
        return False


def _restore_if_saved() -> None:
    global _SAVED_AC_ASPM
    with _LOCK:
        if _SAVED_AC_ASPM is not None:
            saved = _SAVED_AC_ASPM
            _SAVED_AC_ASPM = None
            set_ac_pcie_aspm(saved)


@contextlib.contextmanager
def temporary_disable_pcie_aspm(enabled: bool = True) -> Iterator[bool]:
    """Re-entrant context manager that disables AC PCIe ASPM while active and restores it on exit.

    Yields True if ASPM was actively switched off (or already guarded by an outer call), False otherwise.
    """
    global _REFCOUNT, _SAVED_AC_ASPM, _ATEXIT_REGISTERED
    if not enabled or sys.platform != "win32":
        yield False
        return

    entered = False
    with _LOCK:
        if _REFCOUNT == 0:
            cur = query_ac_pcie_aspm()
            if cur is not None and cur != 0:
                if set_ac_pcie_aspm(0):
                    _SAVED_AC_ASPM = cur
                    if not _ATEXIT_REGISTERED:
                        atexit.register(_restore_if_saved)
                        _ATEXIT_REGISTERED = True
        _REFCOUNT += 1
        entered = True
        active = _SAVED_AC_ASPM is not None

    try:
        yield active
    finally:
        if entered:
            with _LOCK:
                _REFCOUNT = max(0, _REFCOUNT - 1)
                if _REFCOUNT == 0 and _SAVED_AC_ASPM is not None:
                    saved = _SAVED_AC_ASPM
                    _SAVED_AC_ASPM = None
                    set_ac_pcie_aspm(saved)


def cuda_training_power_guard(device: object) -> contextlib.AbstractContextManager[bool]:
    """Activate temporary AC PCIe ASPM disable only when training on a CUDA device."""
    return temporary_disable_pcie_aspm(enabled=str(device).startswith("cuda"))
