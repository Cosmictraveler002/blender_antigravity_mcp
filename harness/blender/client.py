"""
Blender Socket Client
=====================
Sends Python code to the Blender MCP add-on (``mcp_server/addon.py``) over TCP.

Wire protocol (shared with ``mcp_server/addon.py`` and ``mcp_server/server.py``)
-------------------------------------------------------------------------------
* Every message is a 4-byte big-endian length followed by that many bytes of
  UTF-8 JSON. Payloads are capped at 64 MB.
* Older add-ons answer with bare JSON (no length prefix); the client detects
  that from the first byte and still accepts it.
* Requests carry the session token (``BLENDER_MCP_TOKEN`` or
  ``~/.blender_mcp/session.token``, written by the add-on) as ``"token"``.

Error contract
--------------
``send_blender_code`` never raises for transport problems. It always returns a
dict. Failures look like::

    {"status": "error", "error_type": "connection" | "timeout" | "protocol" | "auth",
     "message": "..."}

Errors raised by the executed code come back from the add-on as
``{"status": "error", "message": ...}`` (``error_type`` is set to
``"execution"`` by this client, or ``"auth"`` when the session token is rejected).
"""

import argparse
import json
import os
import socket
import struct
import sys
from typing import Any, Dict, Mapping, Optional

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 9876
DEFAULT_TIMEOUT = 60.0
_CONNECT_TIMEOUT = 10.0
_RECV_CHUNK = 65536
MAX_PAYLOAD_SIZE = 64 * 1024 * 1024
_LEGACY_FIRST_BYTES = (ord("{"), ord(" "), ord("\t"), ord("\r"), ord("\n"))


def _default_host() -> str:
    return os.getenv("BLENDER_HOST", DEFAULT_HOST)


def _default_port() -> int:
    return int(os.getenv("BLENDER_PORT", str(DEFAULT_PORT)))


def _default_timeout() -> float:
    return float(os.getenv("BLENDER_TIMEOUT", str(DEFAULT_TIMEOUT)))


def get_session_token() -> str:
    """Session token written by the add-on (env var wins over the token file)."""
    token = os.environ.get("BLENDER_MCP_TOKEN")
    if not token:
        token_file = os.path.join(os.path.expanduser("~"), ".blender_mcp", "session.token")
        if os.path.isfile(token_file):
            try:
                with open(token_file, "r", encoding="utf-8") as f:
                    token = f.read().strip()
            except OSError:
                pass
    return token or ""


def _error(error_type: str, message: str) -> Dict[str, Any]:
    return {"status": "error", "error_type": error_type, "message": message}


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), _RECV_CHUNK))
        if not chunk:
            raise ConnectionError(f"Connection closed after {len(buf)} of {n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _read_response(sock: socket.socket) -> Dict[str, Any]:
    """Read one response: length-prefixed, or bare JSON from an older add-on."""
    header = _recv_exact(sock, 4)
    if header[0] in _LEGACY_FIRST_BYTES:
        buf = bytearray(header)
        while True:
            # Only attempt a parse when the buffer could be complete.
            if bytes(buf).rstrip().endswith(b"}"):
                try:
                    return json.loads(buf.decode("utf-8"))
                except json.JSONDecodeError:
                    pass
            chunk = sock.recv(_RECV_CHUNK)
            if not chunk:
                raise ConnectionError("Connection closed before a complete response was received")
            buf.extend(chunk)
            if len(buf) > MAX_PAYLOAD_SIZE:
                raise ValueError(f"Response exceeds {MAX_PAYLOAD_SIZE} bytes")
    length = struct.unpack(">I", header)[0]
    if length > MAX_PAYLOAD_SIZE:
        raise ValueError(f"Response length {length} exceeds {MAX_PAYLOAD_SIZE} bytes")
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


def send_command(
    command_type: str,
    params: Optional[Dict[str, Any]] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Send any add-on command and return its response dict (see module docstring)."""
    host = host or _default_host()
    port = port or _default_port()
    timeout = _default_timeout() if timeout is None else float(timeout)

    try:
        sock = socket.create_connection((host, port), timeout=min(_CONNECT_TIMEOUT, timeout))
    except OSError as e:
        return _error(
            "connection",
            f"Could not connect to Blender at {host}:{port}. "
            f"Is Blender running with the MCP add-on server started? Details: {e}",
        )

    try:
        sock.settimeout(timeout)
        command: Dict[str, Any] = {"type": command_type, "params": params or {}}
        token = get_session_token()
        if token:
            command["token"] = token
        payload = json.dumps(command).encode("utf-8")
        sock.sendall(struct.pack(">I", len(payload)) + payload)
        response = _read_response(sock)
    except socket.timeout:
        return _error(
            "timeout",
            f"No response from Blender within {timeout:.0f}s. Blender may still be "
            f"executing the command; raise BLENDER_TIMEOUT or the stage's timeout setting.",
        )
    except (ConnectionError, OSError) as e:
        return _error("protocol", f"Connection to Blender failed: {e}")
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
        return _error("protocol", f"Malformed response from Blender: {e}")
    finally:
        try:
            sock.close()
        except OSError:
            pass

    if not isinstance(response, dict):
        return _error("protocol", f"Unexpected response type from Blender: {type(response).__name__}")
    if response.get("status") == "error":
        message = str(response.get("message", ""))
        response.setdefault("error_type", "auth" if message.startswith("Authentication failed") else "execution")
    return response


def send_blender_code(
    code: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute Python code inside Blender. Returns the add-on response dict."""
    return send_command("execute_code", {"code": code}, host=host, port=port, timeout=timeout)


def is_error(response: Optional[Dict[str, Any]]) -> bool:
    return not response or response.get("status") == "error"


def get_stdout(response: Optional[Dict[str, Any]]) -> str:
    """Captured stdout of an ``execute_code`` call ('' on error)."""
    if is_error(response):
        return ""
    result = response.get("result", {})
    if isinstance(result, dict):
        return str(result.get("result", ""))
    return str(result)


def build_script_preamble(
    env: Optional[Mapping[str, str]] = None,
    script_path: Optional[str] = None,
    run_as_main: bool = True,
) -> str:
    """
    Code prepended to a script sent to Blender so it sees the same contract as a
    script run in a subprocess:

    * ``os.environ`` updated with ``env`` (all values converted to str),
    * ``__file__`` set to the script path and its folder added to ``sys.path``,
    * ``__name__ == "__main__"`` so ``if __name__ == "__main__":`` blocks run.
    """
    env_json = json.dumps({str(k): str(v) for k, v in (env or {}).items()})
    lines = [
        "import os as _harness_os, sys as _harness_sys, json as _harness_json",
        f"_harness_os.environ.update(_harness_json.loads({env_json!r}))",
    ]
    if script_path:
        abs_path = os.path.abspath(script_path)
        lines.append(f"__file__ = {abs_path!r}")
        script_dir = os.path.dirname(abs_path)
        lines.append(
            f"if {script_dir!r} not in _harness_sys.path: _harness_sys.path.insert(0, {script_dir!r})"
        )
    if run_as_main:
        lines.append('__name__ = "__main__"')
    lines.append("del _harness_os, _harness_sys, _harness_json")
    return "\n".join(lines) + "\n"


def send_blender_script(
    script_path: Optional[str] = None,
    code: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    timeout: Optional[float] = None,
    run_as_main: bool = True,
) -> Dict[str, Any]:
    """
    Run a bpy script inside Blender with harness context injected
    (see ``build_script_preamble``). Pass either ``script_path`` or ``code``.
    """
    if code is None:
        if not script_path:
            raise ValueError("send_blender_script needs script_path or code")
        with open(script_path, "r", encoding="utf-8") as f:
            code = f.read()
    preamble = build_script_preamble(env=env, script_path=script_path, run_as_main=run_as_main)
    return send_blender_code(preamble + code, host=host, port=port, timeout=timeout)


def harness_env_from_environ(environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The ``HARNESS_*`` part of an environment (the contract a script was given)."""
    environ = os.environ if environ is None else environ
    return {k: str(v) for k, v in environ.items() if k.startswith("HARNESS_")}


def forward_script_to_blender(script_path: str, timeout: Optional[float] = None) -> int:
    """
    For a generate script started as a host-side process (``socket_client`` mode)
    that runs itself inside Blender: send it with the ``HARNESS_*`` variables it
    was given, ``__file__`` and ``__name__``, print its output and return an
    exit code (0 on success).
    """
    res = send_blender_script(script_path, env=harness_env_from_environ(), timeout=timeout)
    out = get_stdout(res)
    if out.strip():
        print(out.rstrip())
    if is_error(res):
        print(f"[Blender] {res.get('error_type', 'error')}: {res.get('message')}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Execute Python code inside a running Blender instance.")
    parser.add_argument("script_file", nargs="?", help="Path to a Python script to execute in Blender")
    parser.add_argument("-c", "--code", help="Inline Python code to execute")
    parser.add_argument("--host", default=None, help="Blender host (default: $BLENDER_HOST or localhost)")
    parser.add_argument("--port", type=int, default=None, help="Blender port (default: $BLENDER_PORT or 9876)")
    parser.add_argument("--timeout", type=float, default=None, help="Seconds to wait (default: $BLENDER_TIMEOUT or 60)")
    args = parser.parse_args(argv)

    if args.code:
        res = send_blender_code(args.code, host=args.host, port=args.port, timeout=args.timeout)
    elif args.script_file and os.path.exists(args.script_file):
        res = send_blender_script(args.script_file, host=args.host, port=args.port, timeout=args.timeout)
    else:
        print("Usage error: provide a script file path or use -c 'python code'")
        return 1

    print("Response:", json.dumps(res, indent=2))
    return 1 if is_error(res) else 0


if __name__ == "__main__":
    sys.exit(main())
