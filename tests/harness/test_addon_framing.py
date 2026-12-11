"""The add-on's socket handler (mcp_server/addon.py) run with a stubbed bpy.

Protocol: 4-byte big-endian length prefix + JSON, with a bare-JSON legacy
fallback, and a session token on every request.
"""

import importlib.util
import json
import os
import socket
import struct
import sys
import threading
import types

import pytest

from tests.harness.conftest import REPO_ROOT, TEST_TOKEN, frame, read_framed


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
    t = threading.Thread(target=server._handle_client, args=(a, "test"), daemon=True)
    t.start()
    b.settimeout(5)
    return server, b


def _req(params, token=TEST_TOKEN):
    msg = {"type": "execute_code", "params": params}
    if token is not None:
        msg["token"] = token
    return msg


def test_server_uses_env_token(addon_module):
    assert addon_module.BlenderMCPServer().session_token == TEST_TOKEN


def test_framed_requests_pipelined(addon_module):
    server, sock = _serve(addon_module)
    reqs = [_req({"code": f"print({i})\n"}) for i in range(3)]
    sock.sendall(b"".join(frame(r) for r in reqs))
    replies = [read_framed(sock) for _ in reqs]
    assert [r["result"]["echo"]["code"] for r in replies] == [r["params"]["code"] for r in reqs]
    server.running = False
    sock.close()


def test_legacy_unframed_request_gets_unframed_reply(addon_module):
    server, sock = _serve(addon_module)
    payload = json.dumps(_req({"code": "pass"})).encode()
    sock.sendall(payload[:10])
    sock.sendall(payload[10:])
    assert json.loads(sock.recv(65536))["result"]["echo"]["code"] == "pass"
    server.running = False
    sock.close()


@pytest.mark.parametrize("token", [None, "wrong-token"])
def test_bad_token_rejected_and_connection_survives(addon_module, token):
    server, sock = _serve(addon_module)
    sock.sendall(frame(_req({"k": 0}, token=token)) + frame(_req({"k": 1})))
    first, second = read_framed(sock), read_framed(sock)
    assert first["status"] == "error" and first["message"].startswith("Authentication failed")
    assert second["result"]["echo"] == {"k": 1}
    server.running = False
    sock.close()


def test_auth_can_be_disabled(addon_module, monkeypatch):
    monkeypatch.setenv("BLENDER_MCP_DISABLE_AUTH", "1")
    server, sock = _serve(addon_module)
    sock.sendall(frame(_req({"k": 2}, token=None)))
    assert read_framed(sock)["result"]["echo"] == {"k": 2}
    server.running = False
    sock.close()


def test_oversized_header_closes_connection(addon_module):
    server, sock = _serve(addon_module)
    sock.sendall(struct.pack(">I", 65 * 1024 * 1024))
    assert sock.recv(10) == b""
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
        server._handle_client(conn, "test")

    threading.Thread(target=accept_one, daemon=True).start()
    res = send_blender_code("print('x')\n", host="127.0.0.1", port=port, timeout=5)
    assert get_stdout(res) == "PRINT('X')\n"
    server.running = False
    listener.close()
