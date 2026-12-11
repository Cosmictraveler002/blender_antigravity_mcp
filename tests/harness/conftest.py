"""Shared fixtures for harness tests."""

import json
import os
import socket
import sys
import threading

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ---------------------------------------------------------------------------
# Fake Blender add-on server
# ---------------------------------------------------------------------------

class FakeBlenderServer:
    """
    Minimal stand-in for the add-on socket server.

    mode:
      "ndjson"  - reply with JSON + newline (current add-on)
      "legacy"  - reply with bare JSON, no newline (older add-on)
      "chunked" - newline reply sent in small pieces
      "silent"  - accept the request, never reply (timeout case)
      "garbage" - reply with invalid JSON + newline
    """

    def __init__(self, mode="ndjson", response=None):
        self.mode = mode
        self.response = response or {"status": "success", "result": {"executed": True, "result": "hello\n"}}
        self.requests = []
        self.raw_requests = []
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
        buf = b""
        conn.settimeout(5)
        try:
            while b"\n" not in buf:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf += chunk
            self.raw_requests.append(buf)
            self.requests.append(json.loads(buf.split(b"\n", 1)[0]))
            body = json.dumps(self.response).encode("utf-8")
            if self.mode == "ndjson":
                conn.sendall(body + b"\n")
            elif self.mode == "legacy":
                conn.sendall(body)
                self._stop.wait(1.0)  # legacy add-on keeps the socket open
            elif self.mode == "chunked":
                data = body + b"\n"
                for i in range(0, len(data), 7):
                    conn.sendall(data[i:i + 7])
            elif self.mode == "silent":
                self._stop.wait(10)
            elif self.mode == "garbage":
                conn.sendall(b"{not json\n")
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self._stop.set()
        self._sock.close()


@pytest.fixture
def fake_blender():
    servers = []

    def factory(mode="ndjson", response=None):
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
