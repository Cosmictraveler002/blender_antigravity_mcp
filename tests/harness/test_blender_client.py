"""Socket client: framing, error contract and script preamble."""

import json
import os
import time

import pytest

from harness.blender.client import (
    build_script_preamble,
    get_stdout,
    is_error,
    send_blender_code,
    send_blender_script,
)


@pytest.mark.parametrize("mode", ["framed", "legacy", "chunked"])
def test_reads_all_framings(fake_blender, mode):
    srv = fake_blender(mode)
    res = send_blender_code("print('hello')", host="127.0.0.1", port=srv.port, timeout=5)
    assert res["status"] == "success"
    assert get_stdout(res) == "hello\n"


def test_request_is_length_prefixed_with_token(fake_blender, isolated_session_token):
    srv = fake_blender("framed")
    send_blender_code("x = 1\nprint(x)", host="127.0.0.1", port=srv.port, timeout=5)
    assert srv.requests[0] == {"type": "execute_code", "params": {"code": "x = 1\nprint(x)"},
                               "token": isolated_session_token}


def test_token_read_from_file(fake_blender, monkeypatch, tmp_path):
    monkeypatch.delenv("BLENDER_MCP_TOKEN")
    token_dir = tmp_path / "home2" / ".blender_mcp"
    token_dir.mkdir(parents=True)
    (token_dir / "session.token").write_text("from-file\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home2"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home2"))
    srv = fake_blender("framed")
    send_blender_code("pass", host="127.0.0.1", port=srv.port, timeout=5)
    assert srv.requests[0]["token"] == "from-file"


def test_large_response(fake_blender):
    big = "x" * 2_000_000
    srv = fake_blender("framed", response={"status": "success", "result": {"executed": True, "result": big}})
    res = send_blender_code("pass", host="127.0.0.1", port=srv.port, timeout=10)
    assert get_stdout(res) == big


def test_connection_refused_returns_error(unused_port):
    res = send_blender_code("pass", host="127.0.0.1", port=unused_port, timeout=2)
    assert is_error(res)
    assert res["error_type"] == "connection"


def test_timeout_returns_error_quickly(fake_blender):
    srv = fake_blender("silent")
    t0 = time.time()
    res = send_blender_code("pass", host="127.0.0.1", port=srv.port, timeout=0.5)
    assert time.time() - t0 < 3
    assert res["error_type"] == "timeout"
    assert "BLENDER_TIMEOUT" in res["message"]


@pytest.mark.parametrize("mode", ["garbage", "huge"])
def test_malformed_response_is_protocol_error(fake_blender, mode):
    srv = fake_blender(mode)
    res = send_blender_code("pass", host="127.0.0.1", port=srv.port, timeout=2)
    assert res["error_type"] == "protocol"


def test_auth_failure_is_tagged(fake_blender):
    srv = fake_blender("framed", response={"status": "error",
                                           "message": "Authentication failed: invalid or missing session token"})
    res = send_blender_code("pass", host="127.0.0.1", port=srv.port, timeout=2)
    assert res["error_type"] == "auth"


def test_execution_error_is_tagged(fake_blender):
    srv = fake_blender("framed", response={"status": "error", "message": "Code execution error: boom"})
    res = send_blender_code("raise", host="127.0.0.1", port=srv.port, timeout=2)
    assert is_error(res) and res["error_type"] == "execution"
    assert get_stdout(res) == ""


def test_timeout_default_from_env(monkeypatch, fake_blender):
    srv = fake_blender("silent")
    monkeypatch.setenv("BLENDER_TIMEOUT", "0.3")
    t0 = time.time()
    res = send_blender_code("pass", host="127.0.0.1", port=srv.port)
    assert res["error_type"] == "timeout" and time.time() - t0 < 3


# --- Script preamble ---------------------------------------------------------

def _run_with_preamble(code, env, script_path, monkeypatch):
    # The preamble mutates os.environ like it would inside Blender; undo afterwards.
    for k in env:
        monkeypatch.delenv(k, raising=False)
    namespace = {}
    exec(build_script_preamble(env=env, script_path=script_path) + code, namespace)
    return namespace


def test_preamble_sets_env_file_and_main(monkeypatch, tmp_path):
    script = tmp_path / "gen.py"
    env = {
        "HARNESS_SPEC_DIR": str(tmp_path / "specs"),
        "HARNESS_ODD": "quote' \"double\" back\\slash é \U0001F600 newline\nend",
    }
    code = (
        "import os\n"
        "seen_env = dict(os.environ)\n"
        "seen_file = __file__\n"
        "ran_main = False\n"
        "if __name__ == '__main__':\n"
        "    ran_main = True\n"
    )
    ns = _run_with_preamble(code, env, str(script), monkeypatch)
    assert ns["seen_env"]["HARNESS_SPEC_DIR"] == env["HARNESS_SPEC_DIR"]
    assert ns["seen_env"]["HARNESS_ODD"] == env["HARNESS_ODD"]
    assert ns["seen_file"] == str(script)
    assert ns["ran_main"] is True
    assert "_harness_os" not in ns


def test_preamble_without_main(monkeypatch):
    ns = {}
    exec(build_script_preamble(env={}, run_as_main=False) + "flag = globals().get('__name__')", ns)
    assert ns["flag"] != "__main__"


def test_send_blender_script_prepends_context(fake_blender, tmp_path):
    srv = fake_blender("framed")
    script = tmp_path / "generate_demo.py"
    script.write_text("print('built')\n", encoding="utf-8")
    res = send_blender_script(str(script), env={"HARNESS_RENDER_DIR": "/r"},
                              host="127.0.0.1", port=srv.port, timeout=5)
    assert res["status"] == "success"
    sent = srv.requests[0]["params"]["code"]
    assert sent.endswith("print('built')\n")
    assert "HARNESS_RENDER_DIR" in sent and repr(str(script)) in sent


def test_send_blender_script_needs_input():
    with pytest.raises(ValueError):
        send_blender_script()
