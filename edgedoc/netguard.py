"""In-process network guard.

Once activated, this process can only talk to the loopback interface. Any
attempt to resolve a hostname, connect, send or listen elsewhere raises
AirGapViolation before the system call is made, and is logged.

This is defence in depth, not the whole guarantee: native code could open a
socket without going through Python. The OS-level layer (network adapter off,
or the firewall rule in scripts/firewall_block.ps1) is the authoritative one.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import sys

_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "ANONYMIZED_TELEMETRY": "False",
}

_state: dict = {"active": False, "violations": []}
_originals: dict = {}


class AirGapViolation(PermissionError):
    """Raised when code tries to reach anything other than loopback."""


def _violation(op: str, target) -> None:
    entry = f"{op} -> {target!r}"
    if len(_state["violations"]) < 200:
        _state["violations"].append(entry)
    raise AirGapViolation(f"Air-gap guard blocked a network operation: {entry}")


def _as_text(host) -> str:
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "ignore")
    return str(host).strip().strip("[]").split("%")[0].lower()


def _is_loopback_ip(host) -> bool:
    try:
        return ipaddress.ip_address(_as_text(host)).is_loopback
    except ValueError:
        return False


def _is_ip_literal(host) -> bool:
    try:
        ipaddress.ip_address(_as_text(host))
        return True
    except ValueError:
        return False


def _name_allowed(host) -> bool:
    """Name resolution is allowed only when it cannot produce a DNS packet."""
    if host is None:
        return True
    text = _as_text(host)
    if text in ("", "localhost", "localhost.localdomain"):
        return True
    if _is_ip_literal(text):
        return True
    return text == socket.gethostname().lower()


def _check_address(sock, address, op: str) -> None:
    family = getattr(sock, "family", None)
    if family == getattr(socket, "AF_UNIX", object()):
        return
    if family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and address:
        host = address[0]
        if _as_text(host) == "localhost" or _is_loopback_ip(host):
            return
    _violation(op, address)


def _wrap_socket_method(name: str) -> None:
    original = getattr(socket.socket, name)

    def guarded(self, *args, **kwargs):
        address = args[-1] if name == "sendto" else args[0]
        _check_address(self, address, name)
        return original(self, *args, **kwargs)

    guarded.__name__ = name
    _originals[name] = original
    setattr(socket.socket, name, guarded)


def _wrap_resolver(name: str) -> None:
    original = getattr(socket, name)

    def guarded(host, *args, **kwargs):
        if not _name_allowed(host):
            _violation(name, host)
        return original(host, *args, **kwargs)

    guarded.__name__ = name
    _originals["resolver:" + name] = original
    setattr(socket, name, guarded)


def activate() -> None:
    """Install the guard (idempotent) and force offline mode for common libraries."""
    os.environ.update(_OFFLINE_ENV)
    if _state["active"]:
        return
    for method in ("connect", "connect_ex", "bind", "sendto"):
        _wrap_socket_method(method)
    for resolver in ("getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        _wrap_resolver(resolver)
    if sys.platform == "win32":
        # asyncio's proactor connects through ConnectEx, bypassing socket.connect.
        try:
            from asyncio import windows_events

            original = windows_events.IocpProactor.connect

            def guarded_connect(self, conn, address):
                _check_address(conn, address, "connect")
                return original(self, conn, address)

            _originals["iocp"] = original
            windows_events.IocpProactor.connect = guarded_connect
        except Exception:  # pragma: no cover - asyncio internals differ per version
            pass
    _state["active"] = True


def deactivate() -> None:
    """Remove the guard. Only meant for tests."""
    if not _state["active"]:
        return
    for name, original in _originals.items():
        if name == "iocp":
            from asyncio import windows_events

            windows_events.IocpProactor.connect = original
        elif name.startswith("resolver:"):
            setattr(socket, name.split(":", 1)[1], original)
        else:
            setattr(socket.socket, name, original)
    _originals.clear()
    _state["active"] = False


def is_active() -> bool:
    return _state["active"]


def violations() -> list[str]:
    return list(_state["violations"])


def open_sockets() -> list[str]:
    """Network endpoints this process holds right now, as "kind local -> remote" strings.

    The desktop application needs none: an empty list means no port is open,
    not even on the loopback interface.
    """
    import psutil

    process = psutil.Process(os.getpid())
    listing = getattr(process, "net_connections", None) or process.connections
    found = []
    for conn in listing(kind="inet"):
        local = f"{conn.laddr.ip}:{conn.laddr.port}" if conn.laddr else "-"
        remote = f"{conn.raddr.ip}:{conn.raddr.port}" if conn.raddr else "-"
        kind = "tcp" if conn.type == socket.SOCK_STREAM else "udp"
        found.append(f"{kind} {local} -> {remote} ({conn.status})")
    return found


def self_test() -> bool:
    """True if an outbound connection attempt is blocked. No packet is sent:
    the guard raises before the system call (192.0.2.1 is a reserved test address)."""
    if not _state["active"]:
        return False
    before = len(_state["violations"])
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect(("192.0.2.1", 443))
    except AirGapViolation:
        del _state["violations"][before:]
        return True
    except OSError:
        return False
    finally:
        sock.close()
    return False
