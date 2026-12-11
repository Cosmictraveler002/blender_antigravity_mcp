"""
Live checks against a running Blender with the MCP add-on.

Skipped automatically when the add-on isn't reachable. Run on a machine with
Blender:  pytest -m blender
"""

import pytest

from harness.blender.client import get_stdout, is_error, send_blender_code, send_blender_script
from harness.blender.compat import probe_blender

pytestmark = pytest.mark.blender


def test_execute_roundtrip():
    res = send_blender_code("print('harness-ok')", timeout=30)
    assert not is_error(res), res
    assert "harness-ok" in get_stdout(res)


def test_version_supported():
    info = probe_blender(timeout=30)
    assert info["status"] == "success", info
    assert info["support"]["supported"], info["support"]["message"]
    assert "Standard" in info["view_transforms"]


def test_env_and_file_injected(tmp_path):
    script = tmp_path / "probe_env.py"
    script.write_text(
        "import os\nprint('ENV=' + os.environ.get('HARNESS_SPEC_DIR', ''))\nprint('FILE=' + __file__)\n",
        encoding="utf-8",
    )
    res = send_blender_script(str(script), env={"HARNESS_SPEC_DIR": "/tmp/specs"}, timeout=30)
    out = get_stdout(res)
    assert "ENV=/tmp/specs" in out
    assert f"FILE={script}" in out


def test_execution_error_reported():
    res = send_blender_code("raise ValueError('expected')", timeout=30)
    assert is_error(res) and res["error_type"] == "execution"
    assert "expected" in res["message"]
