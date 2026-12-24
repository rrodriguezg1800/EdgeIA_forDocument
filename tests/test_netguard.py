"""The air-gap guard: nothing leaves the machine, loopback keeps working."""
import os
import socket

import pytest

from edgedoc import netguard
from edgedoc.netguard import AirGapViolation


@pytest.fixture()
def guard():
    netguard.activate()
    yield
    netguard.deactivate()


def test_outbound_connection_is_blocked(guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(AirGapViolation):
        sock.connect(("192.0.2.1", 443))
    with pytest.raises(AirGapViolation):
        sock.connect_ex(("8.8.8.8", 53))
    sock.close()
    assert any("192.0.2.1" in v for v in netguard.violations())


def test_dns_resolution_is_blocked(guard):
    with pytest.raises(AirGapViolation):
        socket.getaddrinfo("huggingface.co", 443)
    with pytest.raises(AirGapViolation):
        socket.gethostbyname("example.com")
    with pytest.raises(AirGapViolation):
        socket.create_connection(("example.com", 80), timeout=1)


def test_udp_send_is_blocked(guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    with pytest.raises(AirGapViolation):
        sock.sendto(b"x", ("192.0.2.1", 9))
    sock.close()


def test_listening_on_all_interfaces_is_blocked(guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(AirGapViolation):
        sock.bind(("0.0.0.0", 0))
    sock.close()


def test_loopback_still_works(guard):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.create_connection(("127.0.0.1", server.getsockname()[1]), timeout=2)
    connection, _ = server.accept()
    client.sendall(b"ping")
    assert connection.recv(4) == b"ping"
    for s in (client, connection, server):
        s.close()
    assert socket.getaddrinfo("localhost", 80)


def test_offline_environment_and_self_test(guard):
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["DO_NOT_TRACK"] == "1"
    assert netguard.is_active()
    assert netguard.self_test()


def test_deactivate_restores_sockets():
    netguard.activate()
    netguard.deactivate()
    assert not netguard.is_active()
    assert not netguard.self_test()
    assert socket.socket.connect.__name__ == "connect" and "guarded" not in repr(socket.socket.connect)
