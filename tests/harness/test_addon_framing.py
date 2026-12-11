"""The add-on's socket handler (mcp_server/addon.py) run with a stubbed bpy."""

import importlib.util
import json
import os
import socket
import sys
import threading
import types

import pytest

from tests.harness.conftest import REPO_ROOT


class _AnyAttr(types.ModuleType):
    """Module stub: any attribute is a harmless class/callable."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        stub = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, stub)
        return stub


@pytest.fixture
def addon_module(monkeypatch):
    bpy = _AnyAttr("bpy")
    bpy.app = types.SimpleNamespace(timers=types.SimpleNamespace(register=lambda fn, first_interval=0.0: fn()))
    bpy.props = _AnyAttr("bpy.props")
    bpy.types = _AnyAttr("bpy.types")
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, "bpy.props", bpy.props)
    monkeypatch.setitem(sys.modules, "mathutils", _AnyAttr("mathutils"))
    spec = importlib.util.spec_from_file_location("addon_under_test", os.path.join(REPO_ROOT, "mcp_server", "addon.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _serve(addon_module):
    server = addon_module.BlenderMCPServer()
    server.running = True
    server.execute_command = lambda cmd: {"status": "success", "result": {"echo": cmd["params"]}}
    a, b = socket.socketpair()
    t = threading.Thread(target=server._handle_client, args=(a,), daemon=True)
    t.start()
    b.settimeout(5)
    return server, b


def _read_lines(sock, n):
    buf = b""
    while buf.count(b"\n") < n:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf += chunk
    return [json.loads(line) for line in buf.split(b"\n") if line.strip()]


def test_ndjson_requests_pipelined(addon_module):
    server, sock = _serve(addon_module)
    reqs = [{"type": "execute_code", "params": {"code": f"print({i})\n"}} for i in range(3)]
    sock.sendall(b"".join(json.dumps(r).encode() + b"\n" for r in reqs))
    replies = _read_lines(sock, 3)
    assert [r["result"]["echo"]["code"] for r in replies] == [r["params"]["code"] for r in reqs]
    server.running = False
    sock.close()


def test_legacy_unframed_request(addon_module):
    server, sock = _serve(addon_module)
    payload = json.dumps({"type": "execute_code", "params": {"code": "pass"}}).encode()
    sock.sendall(payload[:10])
    sock.sendall(payload[10:])
    assert _read_lines(sock, 1)[0]["result"]["echo"]["code"] == "pass"
    server.running = False
    sock.close()


def test_malformed_line_gets_error_and_connection_survives(addon_module):
    server, sock = _serve(addon_module)
    sock.sendall(b"{oops\n" + json.dumps({"type": "x", "params": {"k": 1}}).encode() + b"\n")
    first, second = _read_lines(sock, 2)
    assert first["status"] == "error" and "Malformed" in first["message"]
    assert second["result"]["echo"] == {"k": 1}
    server.running = False
    sock.close()


def test_harness_client_against_addon_handler(addon_module):
    from harness.blender.client import get_stdout, send_blender_code

    server = addon_module.BlenderMCPServer()
    server.running = True
    server.execute_command = lambda cmd: {"status": "success",
                                          "result": {"executed": True, "result": cmd["params"]["code"].upper()}}
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def accept_one():
        conn, _ = listener.accept()
        server._handle_client(conn)

    threading.Thread(target=accept_one, daemon=True).start()
    res = send_blender_code("print('x')\n", host="127.0.0.1", port=port, timeout=5)
    assert get_stdout(res) == "PRINT('X')\n"
    server.running = False
    listener.close()
