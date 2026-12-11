"""mcp_server.server.BlenderConnection: framing, token and stale-socket retry."""

import pytest

from mcp_server.server import BlenderConnection


def test_send_command_round_trip(fake_blender, isolated_session_token):
    srv = fake_blender("framed", response={"status": "success", "result": {"ok": 1}})
    conn = BlenderConnection("127.0.0.1", srv.port)
    assert conn.send_command("get_scene_info") == {"ok": 1}
    assert srv.requests[0]["token"] == isolated_session_token
    conn.disconnect()


def test_reconnects_once_when_blender_dropped_the_socket(fake_blender):
    # The fake closes every connection after one reply, like the add-on's
    # idle timeout does: the second call finds a dead socket and must retry.
    srv = fake_blender("framed", response={"status": "success", "result": {"ok": 2}})
    conn = BlenderConnection("127.0.0.1", srv.port)
    assert conn.send_command("a") == {"ok": 2}
    assert conn.send_command("b") == {"ok": 2}
    assert [r["type"] for r in srv.requests] == ["a", "b"]
    conn.disconnect()


def test_execution_error_raises_without_retry(fake_blender):
    srv = fake_blender("framed", response={"status": "error", "message": "boom"})
    conn = BlenderConnection("127.0.0.1", srv.port)
    with pytest.raises(Exception, match="boom"):
        conn.send_command("x")
    assert len(srv.requests) == 1
    conn.disconnect()


def test_timeout_raises(fake_blender, monkeypatch):
    monkeypatch.setenv("BLENDER_TIMEOUT", "0.5")
    srv = fake_blender("silent")
    conn = BlenderConnection("127.0.0.1", srv.port)
    with pytest.raises(Exception):
        conn.send_command("x")
    assert conn.sock is None


def test_import_does_not_touch_stdin(monkeypatch):
    """Regression (Windows): importing the server set stdin to binary mode at
    import time, which fails under pytest (stdin is a pseudo-file)."""
    import importlib
    import io
    import sys

    import mcp_server.server as server

    class NoFileno(io.StringIO):
        def fileno(self):
            raise io.UnsupportedOperation("redirected stdin is pseudofile, has no fileno()")

    monkeypatch.setattr(sys, "stdin", NoFileno())
    monkeypatch.setattr(sys, "platform", "win32")
    importlib.reload(server)
    assert server.stdin_bin is None and server.stdout_bin is None
