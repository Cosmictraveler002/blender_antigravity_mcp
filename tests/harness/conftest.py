"""Shared fixtures for harness tests."""

import json
import os
import socket
import struct
import sys
import threading

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ---------------------------------------------------------------------------
# Fake Blender add-on server
# ---------------------------------------------------------------------------

TEST_TOKEN = "test-session-token"


def frame(obj) -> bytes:
    payload = json.dumps(obj).encode("utf-8")
    return struct.pack(">I", len(payload)) + payload


def read_framed(sock):
    """Read one length-prefixed JSON message (None on EOF)."""
    def exact(n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf
    header = exact(4)
    if header is None:
        return None
    return json.loads(exact(struct.unpack(">I", header)[0]))


class FakeBlenderServer:
    """
    Minimal stand-in for the add-on socket server (length-prefixed protocol).

    mode:
      "framed"  - length-prefixed reply (current add-on)
      "legacy"  - bare JSON reply, no prefix (older add-on)
      "chunked" - framed reply sent in 7-byte pieces
      "silent"  - accept the request, never reply (timeout case)
      "garbage" - framed reply that isn't JSON
      "huge"    - header announcing a payload over the 64 MB cap
    """

    def __init__(self, mode="framed", response=None):
        self.mode = mode
        self.response = response or {"status": "success", "result": {"executed": True, "result": "hello\n"}}
        self.requests = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(5)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        conn.settimeout(5)
        try:
            request = read_framed(conn)
            if request is None:
                return
            self.requests.append(request)
            body = json.dumps(self.response).encode("utf-8")
            if self.mode == "framed":
                conn.sendall(frame(self.response))
            elif self.mode == "legacy":
                conn.sendall(body)
                self._stop.wait(1.0)  # legacy add-on keeps the socket open
            elif self.mode == "chunked":
                data = frame(self.response)
                for i in range(0, len(data), 7):
                    conn.sendall(data[i:i + 7])
            elif self.mode == "silent":
                self._stop.wait(10)
            elif self.mode == "garbage":
                conn.sendall(struct.pack(">I", 9) + b"{not json")
            elif self.mode == "huge":
                conn.sendall(struct.pack(">I", 65 * 1024 * 1024))
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self._stop.set()
        self._sock.close()


def _real_session_token():
    """The running add-on's token (env var, else ~/.blender_mcp/session.token), read before isolation."""
    from harness.blender.client import get_session_token
    return get_session_token()


_REAL_TOKEN = _real_session_token()


@pytest.fixture(autouse=True)
def isolated_session_token(request, monkeypatch, tmp_path_factory):
    """
    Never read or write the real ~/.blender_mcp token during tests. Tests
    marked ``blender`` talk to the real add-on, so they get its token (read
    once at start-up, never written).
    """
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    live = request.node.get_closest_marker("blender") is not None
    monkeypatch.setenv("BLENDER_MCP_TOKEN", _REAL_TOKEN if live and _REAL_TOKEN else TEST_TOKEN)
    monkeypatch.delenv("BLENDER_MCP_DISABLE_AUTH", raising=False)
    # Deterministic segmentation whatever is installed (rembg would download
    # weights); the model backend has its own opt-in test.
    monkeypatch.setenv("HARNESS_MATTING_BACKEND", "classical")
    # No network from tests: no Gemini key, empty PBR library catalogue.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("HARNESS_TEXTURE_CACHE", str(home / "texture_cache"))
    from harness.materials import pbr_engine
    monkeypatch.setattr(pbr_engine.PolyHavenClient, "catalogue", lambda self: {})
    return TEST_TOKEN


@pytest.fixture
def fake_blender():
    servers = []

    def factory(mode="framed", response=None):
        srv = FakeBlenderServer(mode=mode, response=response)
        servers.append(srv)
        return srv

    yield factory
    for srv in servers:
        srv.close()


@pytest.fixture
def unused_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------------------------------------------------------------------------
# Real Blender (optional)
# ---------------------------------------------------------------------------

def _blender_reachable():
    host = os.getenv("BLENDER_HOST", "localhost")
    port = int(os.getenv("BLENDER_PORT", "9876"))
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def pytest_collection_modifyitems(config, items):
    if any("blender" in item.keywords for item in items) and not _blender_reachable():
        skip = pytest.mark.skip(reason="Blender MCP add-on not reachable (set BLENDER_HOST/BLENDER_PORT)")
        for item in items:
            if "blender" in item.keywords:
                item.add_marker(skip)


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------

@pytest.fixture
def make_project(tmp_path):
    """Create projects/<name>/ with a manifest and a synthetic reference image."""
    from tests.harness.synthetic import save_silhouette_png

    def factory(name="demo", manifest_extra=""):
        project_dir = tmp_path / "projects" / name
        (project_dir / "reference").mkdir(parents=True)
        save_silhouette_png(str(project_dir / "reference" / "reference.png"))
        (project_dir / "project.yaml").write_text(
            f'name: "Demo {name}"\n'
            'object_type: "vessel"\n'
            'reference_image: "reference/reference.png"\n' + manifest_extra,
            encoding="utf-8",
        )
        return str(tmp_path)

    return factory
